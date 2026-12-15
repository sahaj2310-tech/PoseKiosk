// hud.js - placing visitor HUD elements next to a body in the mirror without covering it (the HUD rule of
// docs/UI_DESIGN.md 4): every rectangle is in canvas units; obstacles come from MirrorMap (headRect, ghostRect and the
// arm region of bodyRect). Pure functions, no Qt objects kept.
.pragma library

/** True when the rectangle has an area (width and height of at least one unit). */
function valid(r) {
    return !!r && r.width >= 1 && r.height >= 1
}

/** Area shared by two rectangles (0 when either is empty or they do not touch). */
function overlapArea(a, b) {
    if (!valid(a) || !valid(b))
        return 0
    const w = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)
    const h = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y)
    return w > 0 && h > 0 ? w * h : 0
}

/** True when two rectangles overlap by more than `slack` units in both directions. */
function overlaps(a, b, slack) {
    if (!valid(a) || !valid(b))
        return false
    const s = slack || 0
    return Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x) > s
        && Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y) > s
}

/** `r` grown by `m` units on every side. */
function grow(r, m) {
    return valid(r) ? Qt.rect(r.x - m, r.y - m, r.width + 2 * m, r.height + 2 * m) : Qt.rect(0, 0, 0, 0)
}

/** The arm region of a body box: its upper 55 % (shoulders to the raised hands), the part a HUD must not cover. */
function armRegion(body) {
    return valid(body) ? Qt.rect(body.x, body.y, body.width, body.height * 0.55) : Qt.rect(0, 0, 0, 0)
}

/** Sum of the areas a rectangle shares with a list of obstacles. */
function cost(r, obstacles) {
    let c = 0
    for (let i = 0; i < obstacles.length; i++)
        c += overlapArea(r, obstacles[i])
    return c
}

/** The candidate (rect) with the least overlap with the obstacles; the first one wins ties (list the preferred place
    first). */
function leastCovering(candidates, obstacles) {
    let best = null, bestCost = Infinity
    for (let i = 0; i < candidates.length; i++) {
        const c = cost(candidates[i], obstacles)
        if (c < bestCost - 0.5) {
            best = candidates[i]
            bestCost = c
        }
    }
    return best
}

/** Index of the candidate with the least overlap (first wins ties); -1 for an empty list. */
function leastCoveringIndex(candidates, obstacles) {
    let best = -1, bestCost = Infinity
    for (let i = 0; i < candidates.length; i++) {
        const c = cost(candidates[i], obstacles)
        if (c < bestCost - 0.5) {
            best = i
            bestCost = c
        }
    }
    return best
}

/** Clamp a value. */
function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v))
}

/** Wrap an angle in radians to (-pi, pi]. */
function wrapRad(a) {
    let x = a
    while (x > Math.PI) x -= 2 * Math.PI
    while (x <= -Math.PI) x += 2 * Math.PI
    return x
}

/** 0.5 + 0.5 * clamp((a - b) / 0.5, -1, 1): the duel's tug split, driven by the difference of the two scores (a small
    gap tilts the rope a little; a tie keeps the knot in the middle). */
function tugSplit(a, b) {
    const d = (Number(a) || 0) - (Number(b) || 0)
    return 0.5 + 0.5 * clamp(d / 0.5, -1, 1)
}
