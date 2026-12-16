"""Handle counts by object type for one pid, and their change over a pause (read-only; not pytest).

    python research/bench/stability/handle_types.py <pid> [seconds=60]

NtQuerySystemInformation(SystemExtendedHandleInformation) for the handles, NtQueryObject(ObjectTypesInformation) for
the type names. Used in the 8-hour soak of 2026-11-16 to see which handles the app gained after about 5.7 h of uptime
(Event and WaitCompletionPacket, in step: thread-pool waits that are never closed)."""
import ctypes, sys, time, json
from ctypes import wintypes

ntdll = ctypes.WinDLL("ntdll")


class ENTRY(ctypes.Structure):
    _fields_ = [("Object", ctypes.c_void_p), ("UniqueProcessId", ctypes.c_size_t), ("HandleValue", ctypes.c_size_t),
                ("GrantedAccess", wintypes.ULONG), ("CreatorBackTraceIndex", wintypes.USHORT),
                ("ObjectTypeIndex", wintypes.USHORT), ("HandleAttributes", wintypes.ULONG), ("Reserved", wintypes.ULONG)]


def handles(pid):
    size = 1 << 24
    while True:
        buf = ctypes.create_string_buffer(size)
        ret = wintypes.ULONG()
        st = ntdll.NtQuerySystemInformation(64, buf, size, ctypes.byref(ret)) & 0xFFFFFFFF
        if st == 0xC0000004:
            size *= 2
            continue
        if st != 0:
            raise OSError(hex(st))
        break
    n = ctypes.c_size_t.from_buffer(buf, 0).value
    arr = (ENTRY * n).from_buffer(buf, 2 * ctypes.sizeof(ctypes.c_size_t))
    out = {}
    for e in arr:
        if e.UniqueProcessId == pid:
            out[e.ObjectTypeIndex] = out.get(e.ObjectTypeIndex, 0) + 1
    return out


def type_names():
    size = 1 << 20
    buf = ctypes.create_string_buffer(size)
    ret = wintypes.ULONG()
    st = ntdll.NtQueryObject(None, 3, buf, size, ctypes.byref(ret)) & 0xFFFFFFFF
    if st != 0:
        return {}
    count = ctypes.c_ulong.from_buffer(buf, 0).value
    ptr = ctypes.sizeof(ctypes.c_void_p)  # first entry aligned after the count
    names = {}
    base = ctypes.addressof(buf)
    for _ in range(count):
        length = ctypes.c_ushort.from_address(base + ptr).value
        maxlen = ctypes.c_ushort.from_address(base + ptr + 2).value
        sptr = ctypes.c_void_p.from_address(base + ptr + ctypes.sizeof(ctypes.c_void_p)).value
        name = ctypes.wstring_at(sptr, length // 2) if sptr else "?"
        # OBJECT_TYPE_INFORMATION: TypeIndex is a UCHAR at offset 0x5A (x64)
        idx = ctypes.c_ubyte.from_address(base + ptr + 0x5A).value
        names[idx] = name
        entry = 0x68  # sizeof(OBJECT_TYPE_INFORMATION) on x64
        ptr += entry + ((maxlen + 7) & ~7)
    return names


pid = int(sys.argv[1])
names = type_names()
a = handles(pid)
time.sleep(float(sys.argv[2]) if len(sys.argv) > 2 else 60)
b = handles(pid)
rows = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0) - a.get(k, 0)))
print("total", sum(a.values()), "->", sum(b.values()))
for k in rows[:12]:
    print(f"{names.get(k, k)!s:28} {a.get(k, 0):5} -> {b.get(k, 0):5}  ({b.get(k, 0) - a.get(k, 0):+d})")
