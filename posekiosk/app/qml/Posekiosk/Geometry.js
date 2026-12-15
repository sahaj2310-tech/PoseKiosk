// Small geometry helpers shared by the components (pure functions, no state).
.pragma library

/**
 * Points along the outline of a rounded rectangle, starting at the top centre and running clockwise, up to the
 * fraction `progress` (0..1) of the perimeter. Used to draw borders that "fill" with dwell progress.
 * x0, y0, w, h: the rectangle (the stroke centre line); r: corner radius; step: max degrees per arc sample.
 */
function roundedRectPoints(x0, y0, w, h, r, progress, step) {
    progress = Math.max(0, Math.min(1, progress))
    r = Math.max(0, Math.min(r, w / 2, h / 2))
    step = step || 6
    const sh = Math.max(0, w - 2 * r), sv = Math.max(0, h - 2 * r), q = Math.PI * r / 2
    // segments: [kind, length, params]
    const segs = [
        ["l", sh / 2, x0 + w / 2, y0, x0 + w - r, y0],
        ["a", q, x0 + w - r, y0 + r, -90],
        ["l", sv, x0 + w, y0 + r, x0 + w, y0 + h - r],
        ["a", q, x0 + w - r, y0 + h - r, 0],
        ["l", sh, x0 + w - r, y0 + h, x0 + r, y0 + h],
        ["a", q, x0 + r, y0 + h - r, 90],
        ["l", sv, x0, y0 + h - r, x0, y0 + r],
        ["a", q, x0 + r, y0 + r, 180],
        ["l", sh / 2, x0 + r, y0, x0 + w / 2, y0]
    ]
    let total = 0
    for (let i = 0; i < segs.length; i++) total += segs[i][1]
    let remaining = total * progress
    const pts = [Qt.point(x0 + w / 2, y0)]
    for (let i = 0; i < segs.length && remaining > 1e-6; i++) {
        const s = segs[i]
        const len = s[1]
        const f = len > 0 ? Math.min(1, remaining / len) : 1
        if (s[0] === "l") {
            pts.push(Qt.point(s[2] + (s[4] - s[2]) * f, s[3] + (s[5] - s[3]) * f))
        } else if (r > 0) {
            const n = Math.max(1, Math.ceil(90 * f / step))
            for (let k = 1; k <= n; k++) {
                const a = (s[4] + 90 * f * k / n) * Math.PI / 180
                pts.push(Qt.point(s[2] + r * Math.cos(a), s[3] + r * Math.sin(a)))
            }
        }
        remaining -= len
    }
    return pts
}

/** SVG path data of a closed rounded rectangle (clockwise), for PathSvg. */
function roundedRectSvg(x, y, w, h, r) {
    r = Math.max(0, Math.min(r, w / 2, h / 2))
    if (r <= 0)
        return "M" + x + " " + y + "H" + (x + w) + "V" + (y + h) + "H" + x + "Z"
    return "M" + (x + r) + " " + y
        + "H" + (x + w - r) + "A" + r + " " + r + " 0 0 1 " + (x + w) + " " + (y + r)
        + "V" + (y + h - r) + "A" + r + " " + r + " 0 0 1 " + (x + w - r) + " " + (y + h)
        + "H" + (x + r) + "A" + r + " " + r + " 0 0 1 " + x + " " + (y + h - r)
        + "V" + (y + r) + "A" + r + " " + r + " 0 0 1 " + (x + r) + " " + y + "Z"
}

/** Point on a circle of radius r around (cx, cy) at `deg` degrees (0 = east, clockwise positive, screen y down). */
function polar(cx, cy, r, deg) {
    const a = deg * Math.PI / 180
    return Qt.point(cx + r * Math.cos(a), cy + r * Math.sin(a))
}

/** Wrap an angle in degrees to (-180, 180]. */
function wrapDeg(a) {
    a = a % 360
    if (a > 180) a -= 360
    if (a <= -180) a += 360
    return a
}

/** Clamp a value. */
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)) }

/**
 * The two cells of a split mirror inside `rect`: "columns" = left and right halves, "rows" = top and bottom halves,
 * `gap` canvas units apart. Any other mode returns the whole rectangle twice (no split).
 */
function splitCells(rect, mode, gap) {
    gap = Math.max(0, Number(gap) || 0)
    if (mode === "columns") {
        const w = Math.max(0, (rect.width - gap) / 2)
        return [Qt.rect(rect.x, rect.y, w, rect.height), Qt.rect(rect.x + w + gap, rect.y, w, rect.height)]
    }
    if (mode === "rows") {
        const h = Math.max(0, (rect.height - gap) / 2)
        return [Qt.rect(rect.x, rect.y, rect.width, h), Qt.rect(rect.x, rect.y + h + gap, rect.width, h)]
    }
    return [Qt.rect(rect.x, rect.y, rect.width, rect.height), Qt.rect(rect.x, rect.y, rect.width, rect.height)]
}

/** Union of two rectangles; an empty one (width or height < 1) is ignored. */
function unionRect(a, b) {
    const ea = !a || a.width < 1 || a.height < 1, eb = !b || b.width < 1 || b.height < 1
    if (ea && eb)
        return Qt.rect(0, 0, 0, 0)
    if (ea)
        return Qt.rect(b.x, b.y, b.width, b.height)
    if (eb)
        return Qt.rect(a.x, a.y, a.width, a.height)
    const x0 = Math.min(a.x, b.x), y0 = Math.min(a.y, b.y)
    return Qt.rect(x0, y0, Math.max(a.x + a.width, b.x + b.width) - x0, Math.max(a.y + a.height, b.y + b.height) - y0)
}

/** `r` grown upward by `headroom` x its height (the free space kept above a head). */
function withHeadroom(r, headroom) {
    if (!r || r.width < 1 || r.height < 1)
        return Qt.rect(0, 0, 0, 0)
    const up = Math.max(0, Number(headroom) || 0) * r.height
    return Qt.rect(r.x, r.y - up, r.width, r.height + up)
}
