"""Media Foundation Source Reader and UVC camera controls through comtypes/ctypes (pure Python, no compiled code).

Promoted from the capture study (research/bench/capture/mf_ct.py and dshow_ct.py; findings in
research/notes/E4_capture.md). Why not OpenCV or QtMultimedia: OpenCV's MSMF backend cannot choose a stream or a native
subtype, OpenCV's DSHOW backend needs a DirectShow class this Windows build no longer provides, and QtMultimedia only
inspects a camera's first video stream. With the Source Reader used directly we choose (stream, native media type)
explicitly and receive samples together with their arrival time.

Synchronous mode: ``IMFSourceReader::ReadSample`` blocks until the next sample (ctypes releases the GIL meanwhile).
"""
from __future__ import annotations
import ctypes
import gc
import threading
import time
from ctypes import POINTER, Structure, Union, byref, c_double, c_int, c_longlong, c_ubyte, c_uint32, c_uint64, \
    c_ushort, c_void_p, c_wchar_p, cast

import comtypes
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

# ---------------------------------------------------------------------------- DLLs / functions
_mfplat = ctypes.WinDLL("mfplat.dll")
_mf = ctypes.WinDLL("mf.dll")
_mfrw = ctypes.WinDLL("mfreadwrite.dll")
_ole32 = ctypes.windll.ole32
_ole32.CoTaskMemFree.argtypes = [c_void_p]
_ole32.CoTaskMemFree.restype = None

MF_VERSION = 0x00020070
MFSTARTUP_LITE = 0x1  # no sockets


class PROPVARIANT(Structure):
    class _U(Union):
        class _CA(Structure):
            _fields_ = [("cElems", c_uint32), ("pElems", c_void_p)]

        _fields_ = [("ulVal", c_uint32), ("uhVal", c_uint64), ("dblVal", c_double), ("ptr", c_void_p), ("ca", _CA)]

    _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort), ("u", _U)]


assert ctypes.sizeof(PROPVARIANT) == 24
_ole32.PropVariantClear.argtypes = [POINTER(PROPVARIANT)]
_ole32.PropVariantClear.restype = ctypes.c_long


def _g(s):
    return GUID(s)


# attribute keys
MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE = _g("{c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3}")
MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID = _g("{8ac3587a-4ae7-42d8-99e0-0a6013eef90f}")
MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME = _g("{60d0e559-52f8-4fa2-bbce-acdb34a8ec01}")
MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK = _g("{58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f}")
MF_MT_MAJOR_TYPE = _g("{48eba18e-f8c9-4687-bf11-0a74c9f96a8f}")
MF_MT_SUBTYPE = _g("{f7e34c9a-42e8-4714-b74b-cb29d72c35e5}")
MF_MT_FRAME_SIZE = _g("{1652c33d-d6b2-4012-b834-72030849a37d}")
MF_MT_FRAME_RATE = _g("{c459a2e8-3d2c-4e44-b132-fee5156c7bb0}")
MF_MT_FRAME_RATE_RANGE_MIN = _g("{d2e7558c-dc1f-403f-9a72-d28bb1eb3b5e}")
MF_MT_FRAME_RATE_RANGE_MAX = _g("{e3371d41-b4cf-4a05-bd4e-20b88bb2c4d6}")
MF_MT_INTERLACE_MODE = _g("{e2724bb8-e676-4806-b4b2-a8d6efb44ccd}")
MF_MT_DEFAULT_STRIDE = _g("{644b4e48-1e02-4516-b0eb-c01ca9d49ac6}")
MF_MT_AVG_BITRATE = _g("{20332624-fb0d-4d9e-bd0d-cbf6786c102e}")
MF_MT_SAMPLE_SIZE = _g("{dad3ab78-1990-408b-bce2-eba673dacc10}")
MF_MT_ALL_SAMPLES_INDEPENDENT = _g("{c9173739-5e56-461c-b713-46fb995cb95f}")
MF_MT_VIDEO_NOMINAL_RANGE = _g("{c21b8ee5-b956-4071-8daf-325edf5cab11}")
MF_MT_YUV_MATRIX = _g("{3e23d450-2c75-4d25-a00e-b91670d12327}")
MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS = _g("{a634a91c-822b-41b9-a494-4de4643612b0}")
MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING = _g("{fb394f3d-ccf1-42ee-bbb3-f9b845d5681d}")
MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING = _g("{0f81da2c-b537-4672-a8b2-a681b17307a3}")
MF_SOURCE_READER_DISABLE_DXVA = _g("{aa456cfd-3943-4a1e-a77d-1838c0ea2e35}")
MF_LOW_LATENCY = _g("{9c27891a-ed7a-40e1-88e8-b22727a024ee}")
MFMediaType_Video = _g("{73646976-0000-0010-8000-00AA00389B71}")

ATTR_NAMES = {str(v).lower(): k for k, v in list(globals().items()) if isinstance(v, GUID)}

MF_SOURCE_READER_ALL_STREAMS = 0xFFFFFFFE
MF_SOURCE_READER_FIRST_VIDEO_STREAM = 0xFFFFFFFC
READERF = {0x1: "ERROR", 0x2: "ENDOFSTREAM", 0x4: "NEWSTREAM", 0x10: "NATIVEMEDIATYPECHANGED",
           0x20: "CURRENTMEDIATYPECHANGED", 0x100: "STREAMTICK", 0x200: "ALLEFFECTSREMOVED"}


def video_format_guid(name: str) -> GUID:
    """'MJPG', 'YUY2', 'NV12', 'H264', ... or 'RGB32'/'RGB24'/'ARGB32' (D3DFORMAT based)."""
    d3d = {"RGB32": 22, "RGB24": 20, "ARGB32": 21}
    if name in d3d:
        return GUID("{%08X-0000-0010-8000-00AA00389B71}" % d3d[name])
    b = name.encode("ascii")
    v = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
    return GUID("{%08X-0000-0010-8000-00AA00389B71}" % v)


def video_format_name(g: GUID) -> str:
    s = str(g).upper()
    if s.endswith("-0000-0010-8000-00AA00389B71}"):
        v = int(s[1:9], 16)
        d3d = {22: "RGB32", 20: "RGB24", 21: "ARGB32"}
        if v in d3d:
            return d3d[v]
        chars = [chr((v >> (8 * i)) & 0xFF) for i in range(4)]
        if all(32 <= ord(c) < 127 for c in chars):
            return "".join(chars)
    return s


# ---------------------------------------------------------------------------- interfaces
def _slot(name):
    return COMMETHOD([], HRESULT, name)


class IMFAttributes(IUnknown):
    _iid_ = GUID("{2cd2d921-c447-44a7-a13c-4adabfc247e3}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetItem", (["in"], POINTER(GUID), "guidKey"), (["in"], POINTER(PROPVARIANT), "pValue")),
        COMMETHOD([], HRESULT, "GetItemType", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(c_int), "pType")),
        _slot("CompareItem"),
        _slot("Compare"),
        COMMETHOD([], HRESULT, "GetUINT32", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(c_uint32), "punValue")),
        COMMETHOD([], HRESULT, "GetUINT64", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(c_uint64), "punValue")),
        COMMETHOD([], HRESULT, "GetDouble", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(c_double), "pfValue")),
        COMMETHOD([], HRESULT, "GetGUID", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(GUID), "pguidValue")),
        COMMETHOD([], HRESULT, "GetStringLength", (["in"], POINTER(GUID), "guidKey"), (["out"], POINTER(c_uint32), "pcch")),
        _slot("GetString"),
        COMMETHOD([], HRESULT, "GetAllocatedString", (["in"], POINTER(GUID), "guidKey"),
                  (["out"], POINTER(c_void_p), "ppwszValue"), (["out"], POINTER(c_uint32), "pcchLength")),
        _slot("GetBlobSize"),
        _slot("GetBlob"),
        _slot("GetAllocatedBlob"),
        _slot("GetUnknown"),
        _slot("SetItem"),
        _slot("DeleteItem"),
        _slot("DeleteAllItems"),
        COMMETHOD([], HRESULT, "SetUINT32", (["in"], POINTER(GUID), "guidKey"), (["in"], c_uint32, "unValue")),
        COMMETHOD([], HRESULT, "SetUINT64", (["in"], POINTER(GUID), "guidKey"), (["in"], c_uint64, "unValue")),
        COMMETHOD([], HRESULT, "SetDouble", (["in"], POINTER(GUID), "guidKey"), (["in"], c_double, "fValue")),
        COMMETHOD([], HRESULT, "SetGUID", (["in"], POINTER(GUID), "guidKey"), (["in"], POINTER(GUID), "guidValue")),
        COMMETHOD([], HRESULT, "SetString", (["in"], POINTER(GUID), "guidKey"), (["in"], c_wchar_p, "wszValue")),
        _slot("SetBlob"),
        COMMETHOD([], HRESULT, "SetUnknown", (["in"], POINTER(GUID), "guidKey"), (["in"], POINTER(IUnknown), "pUnknown")),
        _slot("LockStore"),
        _slot("UnlockStore"),
        COMMETHOD([], HRESULT, "GetCount", (["out"], POINTER(c_uint32), "pcItems")),
        COMMETHOD([], HRESULT, "GetItemByIndex", (["in"], c_uint32, "unIndex"), (["in"], POINTER(GUID), "pguidKey"),
                  (["in"], POINTER(PROPVARIANT), "pValue")),
        _slot("CopyAllItems"),
    ]


assert len(IMFAttributes._methods_) == 30


class IMFMediaType(IMFAttributes):
    _iid_ = GUID("{44ae0fa8-ea31-4109-8d2e-4cae4997c555}")
    _methods_ = [_slot("GetMajorType"), _slot("IsCompressedFormat"), _slot("IsEqual"), _slot("GetRepresentation"),
                 _slot("FreeRepresentation")]


class IMFActivate(IMFAttributes):
    _iid_ = GUID("{7FEE9E9A-4A89-47a6-899C-B6A53A70FB67}")
    _methods_ = [
        COMMETHOD([], HRESULT, "ActivateObject", (["in"], POINTER(GUID), "riid"), (["out"], POINTER(POINTER(IUnknown)), "ppv")),
        COMMETHOD([], HRESULT, "ShutdownObject"),
        COMMETHOD([], HRESULT, "DetachObject"),
    ]


class IMFMediaEventGenerator(IUnknown):
    _iid_ = GUID("{2CD0BD52-BCD5-4B89-B62C-EADC0C031E7D}")
    _methods_ = [_slot("GetEvent"), _slot("BeginGetEvent"), _slot("EndGetEvent"), _slot("QueueEvent")]


class IMFMediaSource(IMFMediaEventGenerator):
    _iid_ = GUID("{279a808d-aec7-40c8-9c6b-a6b492c78a66}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetCharacteristics", (["out"], POINTER(c_uint32), "pdwCharacteristics")),
        _slot("CreatePresentationDescriptor"),
        _slot("Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Pause"),
        COMMETHOD([], HRESULT, "Shutdown"),
    ]


class IMFMediaBuffer(IUnknown):
    _iid_ = GUID("{045FA593-8799-42b8-BC8D-8968C6453507}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Lock", (["out"], POINTER(c_void_p), "ppbBuffer"), (["out"], POINTER(c_uint32), "pcbMaxLength"),
                  (["out"], POINTER(c_uint32), "pcbCurrentLength")),
        COMMETHOD([], HRESULT, "Unlock"),
        COMMETHOD([], HRESULT, "GetCurrentLength", (["out"], POINTER(c_uint32), "pcbCurrentLength")),
        _slot("SetCurrentLength"),
        COMMETHOD([], HRESULT, "GetMaxLength", (["out"], POINTER(c_uint32), "pcbMaxLength")),
    ]


class IMF2DBuffer(IUnknown):
    _iid_ = GUID("{7DC9D5F9-9ED9-44ec-9BBF-0600BB589FBB}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Lock2D", (["out"], POINTER(c_void_p), "ppbScanline0"), (["out"], POINTER(ctypes.c_long), "plPitch")),
        COMMETHOD([], HRESULT, "Unlock2D"),
        _slot("GetScanline0AndPitch"), _slot("IsContiguousFormat"), _slot("GetContiguousLength"),
        _slot("ContiguousCopyTo"), _slot("ContiguousCopyFrom"),
    ]


class IMFSample(IMFAttributes):
    _iid_ = GUID("{c40a00f2-b93a-4d80-ae8c-5a1c634f58e4}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetSampleFlags", (["out"], POINTER(c_uint32), "pdwSampleFlags")),
        _slot("SetSampleFlags"),
        COMMETHOD([], HRESULT, "GetSampleTime", (["out"], POINTER(c_longlong), "phnsSampleTime")),
        _slot("SetSampleTime"),
        COMMETHOD([], HRESULT, "GetSampleDuration", (["out"], POINTER(c_longlong), "phnsSampleDuration")),
        _slot("SetSampleDuration"),
        COMMETHOD([], HRESULT, "GetBufferCount", (["out"], POINTER(c_uint32), "pdwBufferCount")),
        COMMETHOD([], HRESULT, "GetBufferByIndex", (["in"], c_uint32, "dwIndex"), (["out"], POINTER(POINTER(IMFMediaBuffer)), "ppBuffer")),
        COMMETHOD([], HRESULT, "ConvertToContiguousBuffer", (["out"], POINTER(POINTER(IMFMediaBuffer)), "ppBuffer")),
        _slot("AddBuffer"), _slot("RemoveBufferByIndex"), _slot("RemoveAllBuffers"),
        COMMETHOD([], HRESULT, "GetTotalLength", (["out"], POINTER(c_uint32), "pcbTotalLength")),
        _slot("CopyToBuffer"),
    ]


class IMFSourceReader(IUnknown):
    _iid_ = GUID("{70ae66f2-c809-4e4f-8915-bdcb406b7993}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetStreamSelection", (["in"], c_uint32, "dwStreamIndex"), (["out"], POINTER(c_int), "pfSelected")),
        COMMETHOD([], HRESULT, "SetStreamSelection", (["in"], c_uint32, "dwStreamIndex"), (["in"], c_int, "fSelected")),
        COMMETHOD([], HRESULT, "GetNativeMediaType", (["in"], c_uint32, "dwStreamIndex"), (["in"], c_uint32, "dwMediaTypeIndex"),
                  (["out"], POINTER(POINTER(IMFMediaType)), "ppMediaType")),
        COMMETHOD([], HRESULT, "GetCurrentMediaType", (["in"], c_uint32, "dwStreamIndex"),
                  (["out"], POINTER(POINTER(IMFMediaType)), "ppMediaType")),
        COMMETHOD([], HRESULT, "SetCurrentMediaType", (["in"], c_uint32, "dwStreamIndex"), (["in"], c_void_p, "pdwReserved"),
                  (["in"], POINTER(IMFMediaType), "pMediaType")),
        _slot("SetCurrentPosition"),
        COMMETHOD([], HRESULT, "ReadSample", (["in"], c_uint32, "dwStreamIndex"), (["in"], c_uint32, "dwControlFlags"),
                  (["out"], POINTER(c_uint32), "pdwActualStreamIndex"), (["out"], POINTER(c_uint32), "pdwStreamFlags"),
                  (["out"], POINTER(c_longlong), "pllTimestamp"), (["out"], POINTER(POINTER(IMFSample)), "ppSample")),
        COMMETHOD([], HRESULT, "Flush", (["in"], c_uint32, "dwStreamIndex")),
        _slot("GetServiceForStream"),
        _slot("GetPresentationAttribute"),
    ]


_mfplat.MFStartup.argtypes = [c_uint32, c_uint32]
_mfplat.MFStartup.restype = ctypes.c_long
_mfplat.MFShutdown.argtypes = []
_mfplat.MFShutdown.restype = ctypes.c_long
_mfplat.MFCreateAttributes.argtypes = [POINTER(POINTER(IMFAttributes)), c_uint32]
_mfplat.MFCreateAttributes.restype = ctypes.c_long
_mfplat.MFCreateMediaType.argtypes = [POINTER(POINTER(IMFMediaType))]
_mfplat.MFCreateMediaType.restype = ctypes.c_long
_mfplat.MFGetSystemTime.argtypes = []
_mfplat.MFGetSystemTime.restype = c_longlong
_mf.MFEnumDeviceSources.argtypes = [POINTER(IMFAttributes), POINTER(c_void_p), POINTER(c_uint32)]
_mf.MFEnumDeviceSources.restype = ctypes.c_long
_mfrw.MFCreateSourceReaderFromMediaSource.argtypes = [POINTER(IMFMediaSource), POINTER(IMFAttributes),
                                                      POINTER(POINTER(IMFSourceReader))]
_mfrw.MFCreateSourceReaderFromMediaSource.restype = ctypes.c_long


def _check(hr, what):
    if hr < 0:
        raise OSError(f"{what} failed: HRESULT 0x{hr & 0xFFFFFFFF:08X}")


_started = 0
_start_lock = threading.Lock()


def startup():
    global _started
    with _start_lock:
        if _started == 0:
            _check(_mfplat.MFStartup(MF_VERSION, MFSTARTUP_LITE), "MFStartup")
        _started += 1


def shutdown():
    global _started
    with _start_lock:
        _started -= 1
        if _started == 0:
            _mfplat.MFShutdown()


def mf_system_time_100ns() -> int:
    return int(_mfplat.MFGetSystemTime())


def create_attributes(n=4):
    p = POINTER(IMFAttributes)()
    _check(_mfplat.MFCreateAttributes(byref(p), n), "MFCreateAttributes")
    return p


def get_string(attrs, key) -> str | None:
    try:
        p, n = attrs.GetAllocatedString(byref(key))
    except Exception:
        return None
    try:
        return ctypes.wstring_at(p, n) if p else None
    finally:
        if p:
            _ole32.CoTaskMemFree(p)


def all_attributes(attrs) -> dict:
    """Dump every attribute of an IMFAttributes-derived object as {name-or-guid: value}."""
    out = {}
    try:
        n = attrs.GetCount()
    except Exception as e:
        return {"error": repr(e)}
    for i in range(n):
        key = GUID()
        pv = PROPVARIANT()
        try:
            attrs.GetItemByIndex(i, byref(key), byref(pv))
        except Exception as e:
            out[f"#{i}"] = repr(e)
            continue
        name = ATTR_NAMES.get(str(key).lower(), str(key))
        vt = pv.vt
        if vt == 19:
            val = int(pv.u.ulVal)
        elif vt == 21:
            v = int(pv.u.uhVal)
            val = {"uint64": v, "hi": v >> 32, "lo": v & 0xFFFFFFFF}
        elif vt == 5:
            val = float(pv.u.dblVal)
        elif vt == 72:
            g = cast(pv.u.ptr, POINTER(GUID)).contents
            val = video_format_name(g) if name in ("MF_MT_SUBTYPE",) else str(g)
        elif vt == 31:
            val = ctypes.wstring_at(pv.u.ptr)
        elif vt == 0x1011:
            val = f"blob[{pv.u.ca.cElems}]"
        elif vt == 13:
            val = "IUnknown"
        else:
            val = f"vt={vt}"
        out[name] = val
        _ole32.PropVariantClear(byref(pv))
    return out


def describe_media_type(mt) -> dict:
    d = {}
    try:
        d["subtype"] = video_format_name(mt.GetGUID(byref(MF_MT_SUBTYPE)))
    except Exception:
        d["subtype"] = None
    try:
        v = mt.GetUINT64(byref(MF_MT_FRAME_SIZE))
        d["width"], d["height"] = int(v >> 32), int(v & 0xFFFFFFFF)
    except Exception:
        d["width"] = d["height"] = None
    for key, name in ((MF_MT_FRAME_RATE, "fps"), (MF_MT_FRAME_RATE_RANGE_MIN, "fps_min"), (MF_MT_FRAME_RATE_RANGE_MAX, "fps_max")):
        try:
            v = mt.GetUINT64(byref(key))
            num, den = int(v >> 32), int(v & 0xFFFFFFFF)
            d[name] = round(num / den, 5) if den else None
            d[name + "_ratio"] = [num, den]
        except Exception:
            d[name] = None
    for key, name in ((MF_MT_AVG_BITRATE, "avg_bitrate"), (MF_MT_SAMPLE_SIZE, "sample_size"), (MF_MT_DEFAULT_STRIDE, "stride"),
                      (MF_MT_INTERLACE_MODE, "interlace"), (MF_MT_VIDEO_NOMINAL_RANGE, "nominal_range"),
                      (MF_MT_YUV_MATRIX, "yuv_matrix"), (MF_MT_ALL_SAMPLES_INDEPENDENT, "all_samples_independent")):
        try:
            v = int(mt.GetUINT32(byref(key)))
            if name == "stride" and v >= 0x80000000:
                v -= 1 << 32
            d[name] = v
        except Exception:
            pass
    return d


def enum_video_devices() -> list[dict]:
    """[{index, name, symbolic_link, activate}] in MFEnumDeviceSources order (same order as OpenCV's MSMF index)."""
    startup()
    attrs = create_attributes(1)
    attrs.SetGUID(byref(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE), byref(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID))
    arr = c_void_p()
    count = c_uint32()
    _check(_mf.MFEnumDeviceSources(attrs, byref(arr), byref(count)), "MFEnumDeviceSources")
    out = []
    try:
        addrs = cast(arr, POINTER(c_void_p * count.value)).contents if count.value else []
        for i in range(count.value):
            act = cast(c_void_p(addrs[i]), POINTER(IMFActivate))  # owns the reference handed to us
            out.append({"index": i, "name": get_string(act, MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME),
                        "symbolic_link": get_string(act, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK),
                        "activate": act})
    finally:
        if arr:
            _ole32.CoTaskMemFree(arr)
    return out


def native_types(reader) -> list[dict]:
    """Every native media type of every stream: [{stream, index, subtype, width, height, fps, ...}]"""
    out = []
    stream = 0
    while True:
        idx = 0
        any_type = False
        while True:
            try:
                mt = reader.GetNativeMediaType(stream, idx)
            except OSError:
                break
            except comtypes.COMError:
                break
            d = describe_media_type(mt)
            d["stream"], d["index"] = stream, idx
            try:
                major = mt.GetGUID(byref(MF_MT_MAJOR_TYPE))
                d["major"] = "Video" if major == MFMediaType_Video else str(major)
            except Exception:
                d["major"] = None
            out.append(d)
            any_type = True
            idx += 1
        if not any_type:
            break
        stream += 1
    return out


# ------------------------------------------------------------------------------------- UVC camera controls
def _ctl_methods():
    return [
        COMMETHOD([], HRESULT, "GetRange", (["in"], ctypes.c_long, "Property"), (["out"], POINTER(ctypes.c_long), "pMin"),
                  (["out"], POINTER(ctypes.c_long), "pMax"), (["out"], POINTER(ctypes.c_long), "pSteppingDelta"),
                  (["out"], POINTER(ctypes.c_long), "pDefault"), (["out"], POINTER(ctypes.c_long), "pCapsFlags")),
        COMMETHOD([], HRESULT, "Set", (["in"], ctypes.c_long, "Property"), (["in"], ctypes.c_long, "lValue"),
                  (["in"], ctypes.c_long, "Flags")),
        COMMETHOD([], HRESULT, "Get", (["in"], ctypes.c_long, "Property"), (["out"], POINTER(ctypes.c_long), "lValue"),
                  (["out"], POINTER(ctypes.c_long), "Flags")),
    ]


class IAMCameraControl(IUnknown):
    _iid_ = GUID("{C6E13370-30AC-11d0-A18C-00A0C9118956}")
    _methods_ = _ctl_methods()


class IAMVideoProcAmp(IUnknown):
    _iid_ = GUID("{C6E13360-30AC-11d0-A18C-00A0C9118956}")
    _methods_ = _ctl_methods()


CAMERA_CONTROL = {"Pan": 0, "Tilt": 1, "Roll": 2, "Zoom": 3, "Exposure": 4, "Iris": 5, "Focus": 6}
VIDEO_PROC_AMP = {"Brightness": 0, "Contrast": 1, "Hue": 2, "Saturation": 3, "Sharpness": 4, "Gamma": 5,
                  "ColorEnable": 6, "WhiteBalance": 7, "BacklightCompensation": 8, "Gain": 9, "PowerlineFrequency": 13}
FLAG_AUTO, FLAG_MANUAL = 0x1, 0x2


class Controls:
    """Read/write wrapper around IAMCameraControl / IAMVideoProcAmp obtained from an MF media source.

    WARNING (measured on the dev camera, E4 section 4.3): writing Brightness, Contrast or Sharpness while no stream is
    running crashes the camera firmware (USB re-enumeration, ~5.5 s outage, all controls reset). Only write controls
    while frames are flowing; ``CameraSource`` enforces this by queueing writes to its capture thread.
    """

    def __init__(self, source: object) -> None:
        self.cam = None
        self.amp = None
        try:
            self.cam = source.QueryInterface(IAMCameraControl)
        except Exception:  # noqa: BLE001 - camera without IAMCameraControl
            pass
        try:
            self.amp = source.QueryInterface(IAMVideoProcAmp)
        except Exception:  # noqa: BLE001
            pass

    def _resolve(self, name: str):
        if name in CAMERA_CONTROL and self.cam is not None:
            return self.cam, CAMERA_CONTROL[name]
        if name in VIDEO_PROC_AMP and self.amp is not None:
            return self.amp, VIDEO_PROC_AMP[name]
        raise KeyError(name)

    def get(self, name: str) -> tuple[int, int]:
        ctl, pid = self._resolve(name)
        return tuple(ctl.Get(pid))  # (value, flags)

    def get_range(self, name: str) -> tuple[int, int, int, int, int]:
        ctl, pid = self._resolve(name)
        return tuple(ctl.GetRange(pid))  # (min, max, step, default, caps)

    def set(self, name: str, value: int, flags: int = FLAG_MANUAL) -> None:
        ctl, pid = self._resolve(name)
        ctl.Set(pid, int(value), int(flags))

    def table(self) -> dict[str, dict]:
        """Every supported control with range, default, capabilities and current value."""
        out: dict[str, dict] = {}
        for name in list(CAMERA_CONTROL) + list(VIDEO_PROC_AMP):
            try:
                mn, mx, step, default, caps = self.get_range(name)
            except Exception:  # noqa: BLE001 - unsupported control
                continue
            rec = {"min": mn, "max": mx, "step": step, "default": default, "caps": caps}
            try:
                rec["value"], rec["flags"] = self.get(name)
            except Exception:  # noqa: BLE001
                pass
            out[name] = rec
        return out
