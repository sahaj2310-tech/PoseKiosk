// MirrorView - the hero: the camera image, horizontally mirrored, inside a rounded glass panel with a vignette, cropped
// by an auto-framing window that eases toward `targetRect` (the player's body box, image pixels).
//
// Framing rules (docs/UI_DESIGN.md section 4): 12 % margin around the target (`margin`; `topMargin` = the headroom
// above the head, a fraction of the target height, when it differs), the panel's aspect is kept, the crop never moves
// or zooms faster than 0.6 panel widths per second, and when the camera cannot provide enough image the view falls
// back to letterboxing (bars that fade into the panel colour) rather than cutting the body. With no target the whole
// frame is shown as a centred cover crop. A target that appears after the view was empty for 0.5 s is framed at once
// (no easing: a visitor walking in is not left outside the picture).
//
// Overlays that must stay registered with the image (SkeletonItem, ghost, head ring) are children of MirrorView:
// they are placed in an item covering exactly the displayed crop, ABOVE the vignette and the legibility bands (a
// ghost must not be darkened at the panel's edge), so give them
//     anchors.fill: parent; sourceRect: mirror.sourceRect; mirrored: mirror.mirrored
// mapFromSource() / mapRectFromSource() convert image pixels to MirrorView coordinates for anything else.
//
// The video arrives through `feed` (a VideoFeed: its videoSink is bound to the internal VideoOutput). Without frames
// the optional `placeholder` component is drawn in the same mirrored, cropped image plane (development / gallery).
import QtQuick
import QtQuick.Shapes
import QtMultimedia
import "Geometry.js" as Geometry

Item {
    id: root

    /** VideoFeed (Posekiosk.Native) or any object with a writable `videoSink` property; null = no video. */
    property QtObject feed: null
    /** Body box to keep in view, image pixels (unmirrored camera coordinates). Empty = whole frame. */
    property rect targetRect: Qt.rect(0, 0, 0, 0)
    property bool mirrored: true
    /** Dim everything outside the target box to 35 % (bystanders). */
    property bool dimOutside: false
    property bool autoFrame: true
    /** Margin around the target, fraction of the target size on each side. */
    property real margin: 0.12
    /** Space kept above the target (headroom), fraction of the target height; < 0 = the same as `margin`. */
    property real topMargin: -1
    /** Speed limit of the framing, panel widths per second. */
    property real maxSpeed: 0.6
    /** Smoothing time constant of the framing, seconds. */
    property real smoothing: 0.35
    /** Smallest crop height as a fraction of the image height (limits magnification of a distant person). */
    property real minCropFraction: 0.4
    property real radius: Theme.radius
    property real vignette: 0.6
    /** Colour outside the rounded panel (masks the corners) - match what is behind the MirrorView, or keep `bezel`. */
    property color backgroundColor: Theme.ink
    /** Width of a bezel in `backgroundColor` drawn around the panel (canvas units, outside the item's box): on a
        backdrop that is not one flat colour (the Aurora sky) it frames the picture and hides the corner mask, which
        it covers from 0.42 x radius on. 0 = none (the backdrop must then be `backgroundColor`). */
    property real bezel: Math.ceil(radius * 0.46)
    /** Colour of letterbox bars inside the panel. */
    property color letterboxColor: Theme.panel
    /** Image size used until the first video frame arrives. */
    property size fallbackSourceSize: Qt.size(1920, 1080)
    /** Drawn instead of the video while no frame has arrived; sized to the full image plane (unmirrored). */
    property Component placeholder: null

    default property alias overlays: overlayLayer.data
    readonly property alias videoOutput: output

    readonly property bool hasVideo: output.sourceRect.width > 0 && output.sourceRect.height > 0
    readonly property real sourceWidth: hasVideo ? output.sourceRect.width : fallbackSourceSize.width
    readonly property real sourceHeight: hasVideo ? output.sourceRect.height : fallbackSourceSize.height

    /** The part of the camera image currently shown (image pixels, unmirrored). */
    readonly property rect sourceRect: Qt.rect(_cx - _w / 2, _cy - _h / 2, _w, _h)
    /** Where that part is drawn inside this item (differs from the full item only when letterboxed). */
    readonly property rect contentRect: Qt.rect(_ox, _oy, _w * _s, _h * _s)
    /** Canvas units per image pixel. */
    readonly property real pixelScale: _s

    /** Image pixel -> MirrorView coordinates. */
    function mapFromSource(px, py) {
        const x = mirrored ? (_cx + _w / 2 - px) * _s : (px - (_cx - _w / 2)) * _s
        return Qt.point(_ox + x, _oy + (py - (_cy - _h / 2)) * _s)
    }
    /** Image-pixel rectangle -> MirrorView rectangle. */
    function mapRectFromSource(r) {
        const a = mapFromSource(r.x, r.y), b = mapFromSource(r.x + r.width, r.y + r.height)
        return Qt.rect(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(b.x - a.x), Math.abs(b.y - a.y))
    }
    /** Jump the framing to its goal at once (scene cuts). */
    function snap() {
        const d = desiredCrop()
        _cx = d.cx; _cy = d.cy; _w = d.w; _h = d.h
        _tb = targetRect
        _cover = _isCover(d.w, d.h)
        _settled = true
    }
    /** Take over another MirrorView's current crop (a split cell starts exactly as the shared picture looked), then
        ease from there toward this view's own target. */
    function adoptCrop(other) {
        if (!other)
            return
        _cx = other._cx; _cy = other._cy; _w = other._w; _h = other._h
        _tb = other._tb
        _cover = _isCover(_w, _h)
        _primed = true
        _settled = false
    }
    /** True when a crop of w x h image pixels has the panel's own aspect (fills the panel, no bars). */
    function _isCover(w, h) {
        const A = width > 0 && height > 0 ? width / height : 0
        return A > 0 && h > 0 && Math.abs(w / h - A) <= 0.002 * A
    }

    /** The crop the framing is easing toward: {cx, cy, w, h} in image pixels. */
    function desiredCrop() {
        const W = Math.max(1, sourceWidth), H = Math.max(1, sourceHeight)
        const A = width > 0 && height > 0 ? width / height : W / H
        const t = targetRect
        let w, h
        if (!autoFrame || t.width < 2 || t.height < 2) {
            w = W; h = W / A
            if (h > H) { h = H; w = H * A }
            return { cx: W / 2, cy: H / 2, w: w, h: h }
        }
        const top = topMargin >= 0 ? topMargin : margin
        let needW = t.width * (1 + 2 * margin)
        let needH = t.height * (1 + margin + top)
        // centre of the padded target (headroom above, margin below)
        const tcx = t.x + t.width / 2
        const tcy = t.y - top * t.height + needH / 2
        const minH = H * minCropFraction
        if (needH < minH) { needW *= minH / needH; needH = minH }
        // Smallest crop with the panel's aspect that holds the target and its margin...
        w = Math.max(needW, needH * A)
        h = w / A
        // ...limited to what the camera has. When one dimension hits the image edge the other is re-fitted, so the
        // view letterboxes only when the target cannot be shown at the panel's aspect at all.
        if (h > H) { h = H; w = Math.min(W, Math.max(needW, H * A)) }
        if (w > W) { w = W; h = Math.min(H, Math.max(needH, W / A)) }
        const cx = Math.max(w / 2, Math.min(W - w / 2, tcx))
        const cy = Math.max(h / 2, Math.min(H - h / 2, tcy))
        return { cx: cx, cy: cy, w: w, h: h }
    }

    implicitWidth: 1217
    implicitHeight: 2040

    // Current crop (image px) and its display transform.
    property real _cx: fallbackSourceSize.width / 2
    property real _cy: fallbackSourceSize.height / 2
    property real _w: fallbackSourceSize.width
    property real _h: fallbackSourceSize.height
    property rect _tb: Qt.rect(0, 0, 0, 0)
    property bool _settled: false
    property bool _primed: false
    /** The current crop fills the panel (has its aspect); while true the height is derived from the width. */
    property bool _cover: false
    readonly property real _s: _w > 0 && _h > 0 ? Math.min(width / _w, height / _h) : 1
    readonly property real _ox: (width - _w * _s) / 2
    readonly property real _oy: (height - _h * _s) / 2

    /** Frame a target at once (no easing) when it appears after the view was empty for at least 0.5 s. */
    property bool snapOnAppear: true
    property double _emptySince: Date.now()
    onTargetRectChanged: {
        const empty = targetRect.width < 2 || targetRect.height < 2
        if (empty) {
            if (_emptySince === 0)
                _emptySince = Date.now()
        } else {
            const appeared = _emptySince > 0 && Date.now() - _emptySince >= 500
            _emptySince = 0
            if (appeared && snapOnAppear && _primed) {
                snap()
                return
            }
        }
        _settled = false
    }
    onWidthChanged: _prime()
    onHeightChanged: _prime()
    onSourceWidthChanged: _prime()
    onSourceHeightChanged: _prime()
    onAutoFrameChanged: _settled = false
    Component.onCompleted: {
        _prime()
        _syncExtra()
    }

    function _prime() {
        _settled = false
        if (!_primed && width > 0 && height > 0) {
            _primed = true
            snap()
        }
    }

    function _step(dt) {
        dt = Math.max(0, Math.min(0.05, dt))
        const d = desiredCrop()
        const W = Math.max(1, sourceWidth), H = Math.max(1, sourceHeight)
        const A = width > 0 && height > 0 ? width / height : W / H
        const k = 1 - Math.exp(-dt / Math.max(0.01, smoothing))
        const vmax = maxSpeed * _w * dt
        function lim(cur, goal, cap) {
            const v = (goal - cur) * k
            return cur + Math.max(-cap, Math.min(cap, v))
        }
        // The width eases toward the goal. While both the current and the goal crop fill the panel, the height is
        // derived from the width, so the picture keeps filling the panel through every transition - also while the
        // panel itself changes shape (screens move the mirror). Only a goal the camera cannot supply at the panel's
        // aspect (letterbox) eases the height on its own.
        const goalCover = _isCover(d.w, d.h)
        let nw = lim(_w, d.w, vmax), nh
        if (goalCover && _cover) {
            nw = Math.min(nw, W, H * A)
            nh = nw / A
        } else {
            nh = lim(_h, goalCover ? Math.min(nw, W, H * A) / A : d.h, vmax * (_h / Math.max(1, _w)))
            nw = Math.min(nw, W)
            nh = Math.min(nh, H)
        }
        // The moving crop never leaves the image (no empty margins mid-transition).
        const ncx = Math.max(nw / 2, Math.min(W - nw / 2, lim(_cx, d.cx, vmax)))
        const ncy = Math.max(nh / 2, Math.min(H - nh / 2, lim(_cy, d.cy, vmax)))
        // Smoothed target box for the bystander dimming.
        const kb = 1 - Math.exp(-dt / 0.12)
        const t = targetRect
        const tb = _tb.width > 0 ? Qt.rect(_tb.x + (t.x - _tb.x) * kb, _tb.y + (t.y - _tb.y) * kb,
                                           _tb.width + (t.width - _tb.width) * kb, _tb.height + (t.height - _tb.height) * kb) : t
        const still = Math.abs(ncx - d.cx) < 0.3 && Math.abs(ncy - d.cy) < 0.3 && Math.abs(nw - d.w) < 0.3
                   && Math.abs(nh - d.h) < 0.3 && Math.abs(tb.x - t.x) < 0.3 && Math.abs(tb.width - t.width) < 0.3
        _cx = ncx; _cy = ncy; _w = nw; _h = nh; _tb = tb
        _cover = goalCover && _isCover(nw, nh)
        if (still)
            _settled = true
    }

    // The speed limit is a promise about what the visitor sees, so it is applied over wall-clock time (the animation
    // driver's frameTime can run ahead of real time on timer-driven render loops).
    FrameAnimation {
        property double lastMs: 0
        running: root.visible && root._primed && !root._settled
        onRunningChanged: lastMs = 0
        onTriggered: {
            const now = Date.now()
            const dt = lastMs > 0 ? (now - lastMs) / 1000 : Math.min(frameTime, 1 / 60)
            lastMs = now
            root._step(dt)
        }
    }

    /** The feed's main sink (default) or an extra one: a second picture of the same video (a split cell) gets the
        same frames without a second copy (VideoFeed.addSink). */
    property bool extraSink: false
    /** Extra sinks receive frames only while this is true (a hidden cell uploads nothing). */
    property bool sinkActive: true
    Binding {
        when: root.feed !== null && !root.extraSink
        target: root.feed
        property: "videoSink"
        value: output.videoSink
    }
    readonly property bool _extraOn: extraSink && sinkActive && feed !== null
    property QtObject _extraFeed: null
    on_ExtraOnChanged: _syncExtra()
    onFeedChanged: _syncExtra()
    function _syncExtra() {
        if (_extraFeed && (_extraFeed !== feed || !_extraOn) && _extraFeed.removeSink) {
            _extraFeed.removeSink(output.videoSink)
            _extraFeed = null
        }
        if (_extraOn && feed && feed.addSink && _extraFeed !== feed) {
            feed.addSink(output.videoSink)
            _extraFeed = feed
        }
    }
    Component.onDestruction: if (_extraFeed && _extraFeed.removeSink) _extraFeed.removeSink(output.videoSink)

    // ------------------------------------------------------------------------------------------------- picture
    // Letterbox: the bars fade from the picture's dark edge into the panel colour (no hard band).
    Rectangle {
        anchors.fill: parent
        radius: root.radius
        color: root.letterboxColor
    }
    Rectangle {  // above the picture
        visible: root._oy > 1
        x: 0; y: 0
        width: root.width
        height: root._oy + 1
        gradient: Gradient {
            GradientStop { position: 0.0; color: root.letterboxColor }
            GradientStop { position: 1.0; color: Theme.ink }
        }
    }
    Rectangle {  // below the picture
        visible: root._oy > 1
        x: 0
        y: root._oy + root._h * root._s - 1
        width: root.width
        height: root.height - y
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.ink }
            GradientStop { position: 1.0; color: root.letterboxColor }
        }
    }
    Rectangle {  // left of the picture (a very wide target)
        visible: root._ox > 1
        x: 0; y: 0
        width: root._ox + 1
        height: root.height
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: root.letterboxColor }
            GradientStop { position: 1.0; color: Theme.ink }
        }
    }
    Rectangle {  // right of the picture
        visible: root._ox > 1
        x: root._ox + root._w * root._s - 1
        y: 0
        width: root.width - x
        height: root.height
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: Theme.ink }
            GradientStop { position: 1.0; color: root.letterboxColor }
        }
    }

    Item {
        id: content
        x: root._ox
        y: root._oy
        width: root._w * root._s
        height: root._h * root._s
        clip: true

        Item {
            id: plane
            width: root.sourceWidth * root._s
            height: root.sourceHeight * root._s
            x: root.mirrored ? -(root.sourceWidth - (root._cx + root._w / 2)) * root._s : -(root._cx - root._w / 2) * root._s
            y: -(root._cy - root._h / 2) * root._s

            VideoOutput {
                id: output
                anchors.fill: parent
                fillMode: VideoOutput.Stretch
                mirrored: root.mirrored
            }
            Loader {
                anchors.fill: parent
                active: !root.hasVideo && root.placeholder !== null
                sourceComponent: root.placeholder
                transform: Scale { origin.x: plane.width / 2; xScale: root.mirrored ? -1 : 1 }
            }
        }

        // Bystander dimming: everything outside the (smoothed) target box at 35 % brightness, with a feathered edge
        // (60 units). Built from items whose geometry never changes shape - four solid rectangles tiling the outside,
        // four gradient strips along the box's sides and four radial-gradient corner squares of a fixed size - so
        // moving the box only moves them: no path is re-tessellated per frame (as a PathSvg was), and no huge rounded
        // border has to be stroked (the software renderer stalls on one). (Stacked square rings of falling darkness
        // read as a stepped picture frame around the visitor on a real camera image.)
        Item {
            id: dim
            objectName: "mirrorDim"
            anchors.fill: parent
            opacity: root.dimOutside && root._tb.width > 2 ? 1 : 0
            visible: opacity > 0.001
            Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
            readonly property real feather: 60
            readonly property color shade: Qt.rgba(0, 0, 0, 0.65)
            readonly property rect box: {
                const r = root.mapRectFromSource(Qt.rect(root._tb.x - root._tb.width * root.margin * 0.5,
                                                         root._tb.y - root._tb.height * root.margin * 0.5,
                                                         root._tb.width * (1 + root.margin), root._tb.height * (1 + root.margin)))
                // whole units: the rectangles snap to pixels and the corner shapes do not, so a fractional edge left a
                // one-pixel overlap (a dark seam) between a corner square and the solid shade beside it
                const x = Math.round(r.x - root._ox), y = Math.round(r.y - root._oy)
                return Qt.rect(x, y, Math.round(r.x - root._ox + r.width) - x, Math.round(r.y - root._oy + r.height) - y)
            }
            readonly property real x0: Math.max(0, Math.min(width, box.x - feather))
            readonly property real x1: Math.max(0, Math.min(width, box.x + box.width + feather))
            readonly property real y0: Math.max(0, Math.min(height, box.y - feather))
            readonly property real y1: Math.max(0, Math.min(height, box.y + box.height + feather))
            Rectangle { x: 0; y: 0; width: dim.width; height: dim.y0; color: dim.shade }                       // above
            Rectangle { x: 0; y: dim.y1; width: dim.width; height: dim.height - dim.y1; color: dim.shade }     // below
            Rectangle { x: 0; y: dim.y0; width: dim.x0; height: dim.y1 - dim.y0; color: dim.shade }            // left
            Rectangle { x: dim.x1; y: dim.y0; width: dim.width - dim.x1; height: dim.y1 - dim.y0; color: dim.shade }
            // the feather: the shade falls off linearly over `feather` units toward the box
            readonly property color clear: Qt.rgba(0, 0, 0, 0)
            Rectangle {  // above the box
                x: dim.box.x; y: dim.box.y - dim.feather
                width: Math.max(0, dim.box.width); height: dim.feather
                gradient: Gradient {
                    GradientStop { position: 0.0; color: dim.shade }
                    GradientStop { position: 1.0; color: dim.clear }
                }
            }
            Rectangle {  // below the box
                x: dim.box.x; y: dim.box.y + dim.box.height
                width: Math.max(0, dim.box.width); height: dim.feather
                gradient: Gradient {
                    GradientStop { position: 0.0; color: dim.clear }
                    GradientStop { position: 1.0; color: dim.shade }
                }
            }
            Rectangle {  // left of the box
                x: dim.box.x - dim.feather; y: dim.box.y
                width: dim.feather; height: Math.max(0, dim.box.height)
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: dim.shade }
                    GradientStop { position: 1.0; color: dim.clear }
                }
            }
            Rectangle {  // right of the box
                x: dim.box.x + dim.box.width; y: dim.box.y
                width: dim.feather; height: Math.max(0, dim.box.height)
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: dim.clear }
                    GradientStop { position: 1.0; color: dim.shade }
                }
            }
            // corners: the falloff around the box's corner point (a fixed f x f square; only its position changes)
            Repeater {
                model: [Qt.point(0, 0), Qt.point(1, 0), Qt.point(0, 1), Qt.point(1, 1)]
                Shape {
                    required property point modelData
                    x: modelData.x > 0 ? dim.box.x + dim.box.width : dim.box.x - dim.feather
                    y: modelData.y > 0 ? dim.box.y + dim.box.height : dim.box.y - dim.feather
                    width: dim.feather
                    height: dim.feather
                    // hard edges: an antialiased fringe overlapped the solid rectangles beside it (a dark seam)
                    preferredRendererType: Shape.GeometryRenderer
                    antialiasing: false
                    ShapePath {
                        strokeColor: "transparent"
                        fillGradient: RadialGradient {
                            centerX: modelData.x > 0 ? 0 : dim.feather
                            centerY: modelData.y > 0 ? 0 : dim.feather
                            focalX: centerX
                            focalY: centerY
                            centerRadius: dim.feather
                            GradientStop { position: 0.0; color: dim.clear }
                            GradientStop { position: 1.0; color: dim.shade }
                        }
                        PathRectangle { x: 0; y: 0; width: dim.feather; height: dim.feather }
                    }
                }
            }
        }
    }

    // No signal yet: a quiet camera glyph.
    Icon {
        anchors.centerIn: parent
        visible: !root.hasVideo && root.placeholder === null
        size: 160
        name: "camera"
        color: Theme.alpha(Theme.muted, 0.6)
    }

    // Vignette (elliptical: a radial gradient in a unit square stretched to the panel).
    Shape {
        id: vig
        width: 1000
        height: 1000
        preferredRendererType: Shape.CurveRenderer
        transform: Scale { xScale: root.width / 1000; yScale: root.height / 1000 }
        visible: root.vignette > 0
        ShapePath {
            strokeColor: "transparent"
            fillGradient: RadialGradient {
                centerX: 500; centerY: 470; centerRadius: 730; focalX: 500; focalY: 470
                GradientStop { position: 0.0; color: "transparent" }
                GradientStop { position: 0.55; color: "transparent" }
                GradientStop { position: 0.80; color: Theme.alpha(Theme.ink, root.vignette * 0.45) }
                GradientStop { position: 1.0; color: Theme.alpha(Theme.ink, root.vignette) }
            }
            PathRectangle { x: 0; y: 0; width: 1000; height: 1000 }
        }
    }
    // Legibility bands for the chrome drawn over the top and bottom of the mirror.
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: parent.height * 0.16
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.alpha(Theme.ink, 0.45 * root.vignette / 0.6) }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: parent.height * 0.22
        gradient: Gradient {
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 1.0; color: Theme.alpha(Theme.ink, 0.6 * root.vignette / 0.6) }
        }
    }

    // Overlays registered with the image, above the vignette and the bands (a ghost near the panel's edge keeps its
    // full colour) and below everything a screen draws on top of the mirror (the HUD).
    Item {
        id: overlayClip
        x: root._ox
        y: root._oy
        width: root._w * root._s
        height: root._h * root._s
        clip: true
        Item {
            id: overlayLayer
            anchors.fill: parent
        }
    }

    // Rounded corners. With a bezel: the dark glass the picture is set in - a ring whose inner edge is exactly the
    // panel's rounded outline (a border's inner radius is radius - border.width), so it also covers the picture's square
    // corners; its outer rim catches a little light. Plain rectangles: nothing to re-tessellate while the panel glides.
    Rectangle {
        visible: root.bezel > 0
        anchors.fill: parent
        anchors.margins: -root.bezel
        radius: root.radius + root.bezel
        color: "transparent"
        border.width: root.bezel
        border.color: root.backgroundColor
    }
    Rectangle {
        visible: root.bezel > 0
        anchors.fill: parent
        anchors.margins: -root.bezel
        radius: root.radius + root.bezel
        color: "transparent"
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.edge, 0.45)
    }
    // Without a bezel: mask outside the panel shape with the background colour.
    Shape {
        visible: root.bezel <= 0
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: "transparent"
            fillColor: root.backgroundColor
            fillRule: ShapePath.OddEvenFill
            PathSvg {
                path: "M-2 -2H" + (root.width + 2) + "V" + (root.height + 2) + "H-2Z "
                      + Geometry.roundedRectSvg(0, 0, root.width, root.height, root.radius)
            }
        }
    }
    // Glass edge.
    Rectangle {
        anchors.fill: parent
        radius: root.radius
        color: "transparent"
        border.width: Theme.hairline + 1
        border.color: Theme.glassEdge
    }
}
