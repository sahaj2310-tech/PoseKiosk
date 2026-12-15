// MirrorStage - the one live mirror of the app. It stays alive across screens and glides (position, size, opacity)
// to wherever the current screen asks for it, so the visitor's image never blinks between screens.
//
// Pictures (docs/UI_DESIGN.md 4; docs/APP_CONTRACT.md 8):
//   * the shared picture: everyone, framed to the joined players (or the people in the zone, or the whole image);
//   * with ScreenBase.mirrorSplit "columns" / "rows": one cell per player (Geometry.splitCells, ScreenBase.cellGap),
//     each framed to its own player - PlayerState.bbox united with RunnerState.ghostBox while the ghost is shown
//     (ScreenBase.ghostFraming), with ScreenBase.headroom above the head. The slot order is fixed when the split
//     starts (columns: as the players stand in the mirror, left to right; rows: P1 on top) and published as
//     ScreenBase.cellSlots and MirrorMap.cells. Changing the split glides from the shared picture to the cells and
//     back in 560 ms: the cells start exactly as the shared picture looked (same crop), so nothing blinks.
//
// Video: one VideoFeed registered with Kiosk; a cell's VideoOutput is an extra sink of the same feed (the same
// QVideoFrame, shared by reference: one pixel copy per engine frame, one texture upload per visible picture).
// Overlays per picture, registered with the image: the wall slab and tunnel (Pose Wall), the screen's mirrorOverlay
// (with cellSlot / cellFocus), the ghost (goal pose: active limbs on a faint context body, at least 20 units wide,
// breathing) and the live skeleton, both above the vignette; in the shared picture also the join ring.
// Skeletons are registered with Kiosk only while their picture is shown, so they receive the landmarks of exactly
// the frame the video shows (lock-step) and cost nothing otherwise.
import QtQuick
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native
import "../Posekiosk/Geometry.js" as Geometry

Item {
    id: stage

    property Item screen: null

    readonly property rect want: screen ? screen.mirrorRect : Qt.rect(0, 0, 0, 0)
    readonly property bool shown: want.width > 1 && want.height > 1

    // Keep the last useful geometry while fading out, so the panel does not collapse to a point. (Test `want` itself:
    // inside this handler the `shown` binding may not have caught up with the new `want` yet.)
    property rect _geo: Qt.rect(Theme.margin, Theme.zoneA, Theme.canvasWidth - 2 * Theme.margin, Theme.zoneB - Theme.zoneA)
    onWantChanged: if (want.width > 1 && want.height > 1) _geo = want
    Component.onCompleted: {
        if (want.width > 1 && want.height > 1)
            _geo = want
        MirrorMap.stage = stage
        _publish()
    }
    Component.onDestruction: if (MirrorMap.stage === stage) MirrorMap.stage = null

    x: _geo.x
    y: _geo.y
    width: _geo.width
    height: _geo.height
    opacity: shown && screen ? screen.mirrorOpacity : 0
    visible: opacity > 0.005

    Behavior on x { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
    Behavior on y { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
    Behavior on width { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
    Behavior on height { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
    Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

    readonly property string focusMode: screen ? screen.mirrorFocus : "players"
    readonly property real headroom: screen ? screen.headroom : 0.12
    readonly property bool ghostShown: screen ? screen.showGhost : false
    readonly property bool ghostFraming: screen ? screen.ghostFraming : true
    readonly property real ghostStroke: Math.max(20, screen ? screen.ghostStroke : 20)
    readonly property real ghostContext: screen ? screen.ghostContext : 0.15
    readonly property real cellGap: screen ? screen.cellGap : Theme.s3

    // ------------------------------------------------------------------------------------------------ framing
    function player(slot) { return slot === 0 ? Kiosk.player0 : (slot === 1 ? Kiosk.player1 : null) }
    function runner(slot) { return slot === 0 ? Kiosk.runner0 : (slot === 1 ? Kiosk.runner1 : null) }

    /** Image box that frames player `slot`: the body, united with the goal pose while the ghost is shown. */
    function slotBox(slot) {
        const p = player(slot)
        let b = p && p.present ? p.bbox : Qt.rect(0, 0, 0, 0)
        const r = runner(slot)
        if (stage.ghostShown && stage.ghostFraming && r && r.active)
            b = Geometry.unionRect(b, r.ghostBox)
        return b
    }

    /** Image box the shared picture keeps in view: the joined players (and their ghosts), else people in the zone
        (join), else the whole frame. */
    readonly property rect target: {
        if (focusMode === "all")
            return Qt.rect(0, 0, 0, 0)
        let box = Geometry.unionRect(slotBox(0), slotBox(1))
        if (box.width < 1 && focusMode === "zone") {
            const pp = Kiosk.people
            for (let j = 0; j < pp.length; j++) {
                const q = pp[j]
                if (q.inZone && q.bw > 1)
                    box = Geometry.unionRect(box, Qt.rect(q.bx, q.by, q.bw, q.bh))
            }
        }
        return box
    }
    // A screen that frames the zone (join) starts on the people standing there at once, without easing.
    onFocusModeChanged: if (focusMode === "zone") Qt.callLater(shared.snap)

    /** Centre of the framed players in the shared picture's overlay coordinates (the Pose Wall scales the ghost and
        the wall about it). */
    readonly property point focusPoint: shared.focusPt
    /** Scale of the approaching wall (also the ghost's), from the screen's wall progress. */
    readonly property real wallScale: screen && screen.wall >= 0 ? 0.24 + 0.76 * Math.pow(Math.min(1, screen.wall), 1.6) : 1

    // ------------------------------------------------------------------------------------------------- cells
    readonly property string split: screen && (screen.mirrorSplit === "columns" || screen.mirrorSplit === "rows") ? screen.mirrorSplit : ""
    /** The last split mode (the cells glide back in its geometry when the split ends). */
    property string _mode: "columns"
    /** Player slot of each cell, fixed while the split lasts. */
    property var _slots: [0, 1]
    /** 0 = shared picture, 1 = cells; glides in 560 ms. */
    property real blend: split !== "" ? 1 : 0
    Behavior on blend { NumberAnimation { id: blendAnim; duration: 560; easing.type: Easing.InOutCubic } }
    readonly property real _cellsOpacity: Math.min(1, blend * 4)
    /** Framing eases faster than the visitor-paced 0.6 widths/s while the pictures change shape. */
    property bool _boost: false
    Timer { id: boostTimer; interval: 900; onTriggered: stage._boost = false }

    readonly property var cellRects: Geometry.splitCells(Qt.rect(0, 0, width, height), _mode, cellGap)

    onSplitChanged: {
        if (split !== "") {
            _mode = split
            _slots = _orderSlots(split)
            if (blend < 0.02) {  // from the shared picture: the cells start as it looked
                for (let i = 0; i < 2; i++) {
                    const c = cells.itemAt(i)
                    if (c)
                        c.view.adoptCrop(shared.view)
                }
            }
        }
        _boost = true
        boostTimer.restart()
        _publish()
    }
    onScreenChanged: Qt.callLater(_publish)
    onCellRectsChanged: _publish()
    onXChanged: _publishSoon()
    onYChanged: _publishSoon()

    /** Columns: the player further left in the mirror (larger image x, the image is mirrored) takes the left cell.
        Rows: P1 on top. A single player takes the first cell. */
    function _orderSlots(mode) {
        const p0 = player(0), p1 = player(1)
        const in0 = p0 && p0.present, in1 = p1 && p1.present
        if (in0 && !in1) return [0, 1]
        if (in1 && !in0) return [1, 0]
        if (mode === "columns" && in0 && in1) {
            const c0 = p0.bbox.x + p0.bbox.width / 2, c1 = p1.bbox.x + p1.bbox.width / 2
            return c0 >= c1 ? [0, 1] : [1, 0]
        }
        return [0, 1]
    }

    function _publishSoon() { publishTimer.restart() }
    Timer { id: publishTimer; interval: 0; onTriggered: stage._publish() }
    function _publish() {
        MirrorMap.pictureRect = Qt.rect(stage.x, stage.y, stage.width, stage.height)
        if (split === "") {
            if (MirrorMap.cells.length > 0)
                MirrorMap.cells = []
            return
        }
        const rects = cellRects
        const out = []
        for (let i = 0; i < 2; i++) {
            const r = rects[i]
            out.push({ "slot": _slots[i], "rect": Qt.rect(stage.x + r.x, stage.y + r.y, r.width, r.height) })
        }
        MirrorMap.cells = out
        if (screen && screen.cellSlots !== undefined)
            screen.cellSlots = _slots.slice()
    }

    // ------------------------------------------------------------------------------------------ MirrorMap API
    function _pictureFor(slot) {
        if (split !== "" && blend > 0.5) {
            const i = _slots.indexOf(slot)
            if (i >= 0 && cells.itemAt(i))
                return cells.itemAt(i)
        }
        return shared
    }
    function mapImagePoint(px, py, slot) {
        const pic = _pictureFor(slot)
        const p = pic.view.mapFromSource(px, py)
        return Qt.point(stage.x + pic.x + p.x, stage.y + pic.y + p.y)
    }
    function mapImageRect(r, slot) {
        if (!r || r.width <= 0 || r.height <= 0)
            return Qt.rect(0, 0, 0, 0)
        const pic = _pictureFor(slot)
        const m = pic.view.mapRectFromSource(r)
        return Qt.rect(stage.x + pic.x + m.x, stage.y + pic.y + m.y, m.width, m.height)
    }
    function bodyRectOf(slot) {
        const p = player(slot)
        return p && p.present ? mapImageRect(p.bbox, slot) : Qt.rect(0, 0, 0, 0)
    }
    function ghostRectOf(slot) {
        const r = runner(slot)
        return r && r.active ? mapImageRect(r.ghostBox, slot) : Qt.rect(0, 0, 0, 0)
    }
    function headRectOf(slot) {
        const pp = Kiosk.people
        for (let i = 0; i < pp.length; i++) {
            const q = pp[i]
            if (q.slot === slot && q.engaged && q.hr > 0)
                return mapImageRect(Qt.rect(q.hx - q.hr, q.hy - q.hr, 2 * q.hr, 2 * q.hr), slot)
        }
        return Qt.rect(0, 0, 0, 0)
    }

    VideoFeed {
        id: videoFeed
        // No copies or uploads while the mirror is hidden.
        active: stage.opacity > 0.02
        Component.onCompleted: Kiosk.registerVideoFeed(videoFeed)
        Component.onDestruction: Kiosk.unregisterVideoFeed(videoFeed)
    }

    // ------------------------------------------------------------------------------------------- the pictures
    Picture {
        id: shared
        objectName: "sharedPicture"
        width: stage.width
        height: stage.height
        slots: [0, 1]
        cellSlot: -1
        target: stage.target
        extraSink: false
        joinRing: stage.screen ? stage.screen.joinRing : false
        opacity: 1 - stage._cellsOpacity
    }

    Repeater {
        id: cells
        model: 2
        Picture {
            required property int index
            readonly property rect goal: stage.cellRects[index]
            objectName: "cellPicture" + index
            x: goal.x * stage.blend
            y: goal.y * stage.blend
            width: stage.width + (goal.width - stage.width) * stage.blend
            height: stage.height + (goal.height - stage.height) * stage.blend
            slots: [stage._slots[index]]
            cellSlot: stage._slots[index]
            target: stage.blend > 0.001 && stage.split !== "" ? (box.width > 1 && box.height > 1 ? box : lastBox) : stage.target
            extraSink: true
            joinRing: false
            opacity: stage._cellsOpacity
            // keep framing the last box when the player steps out for a moment
            property rect lastBox: Qt.rect(0, 0, 0, 0)
            readonly property rect box: stage.slotBox(stage._slots[index])
            onBoxChanged: if (box.width > 1 && box.height > 1) lastBox = box
        }
    }

    // A picture: MirrorView plus the overlays of `slots`.
    component Picture: Item {
        id: pic

        property var slots: [0, 1]
        property int cellSlot: -1
        property rect target: Qt.rect(0, 0, 0, 0)
        property bool extraSink: false
        property bool joinRing: false
        readonly property alias view: view
        /** Shown at all (skeletons are registered with Kiosk only then). */
        readonly property bool live: opacity > 0.01 && stage.visible
        /** Centre of this picture's framed players, overlay coordinates. */
        readonly property point focusPt: {
            const t = view.targetRect
            const c = t.width > 1 ? view.mapFromSource(t.x + t.width / 2, t.y + t.height / 2)
                                  : Qt.point(view.contentRect.x + view.contentRect.width / 2, view.contentRect.y + view.contentRect.height / 2)
            return Qt.point(c.x - view.contentRect.x, c.y - view.contentRect.y)
        }
        function snap() { view.snap() }

        visible: opacity > 0.005

        MirrorView {
            id: view
            objectName: pic.objectName + "View"
            anchors.fill: parent
            feed: videoFeed
            extraSink: pic.extraSink
            sinkActive: pic.visible
            targetRect: pic.target
            topMargin: stage.headroom
            mirrored: true
            maxSpeed: stage._boost ? 3.0 : 0.6
            smoothing: stage._boost ? 0.12 : 0.35
            dimOutside: stage.screen && pic.cellSlot < 0 ? stage.screen.dimOutside && Kiosk.people.length > 1 : false
            fallbackSourceSize: Qt.size(Kiosk.sourceWidth > 0 ? Kiosk.sourceWidth : 1920,
                                        Kiosk.sourceHeight > 0 ? Kiosk.sourceHeight : 1080)

            // Pose Wall: a glass slab approaching in perspective, scaled about the players' centre, with tunnel lines
            // from the panel's corners. Under the ghost, which is the opening in the wall.
            Item {
                id: wallLayer
                anchors.fill: parent
                readonly property real p: stage.screen ? stage.screen.wall : -1
                readonly property real s: stage.wallScale
                readonly property point f: pic.focusPt
                readonly property color tint: stage.screen ? stage.screen.wallTint : Theme.violet
                readonly property real x0: f.x - f.x * s
                readonly property real y0: f.y - f.y * s
                readonly property real x1: f.x + (width - f.x) * s
                readonly property real y1: f.y + (height - f.y) * s
                opacity: p >= 0 ? 1 : 0
                visible: opacity > 0.01
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }

                Shape {
                    anchors.fill: parent
                    preferredRendererType: Shape.CurveRenderer
                    ShapePath {
                        strokeColor: Theme.alpha(wallLayer.tint, 0.20 + 0.25 * wallLayer.p)
                        strokeWidth: 3
                        fillColor: "transparent"
                        startX: 0; startY: 0
                        PathLine { x: wallLayer.x0; y: wallLayer.y0 }
                        PathMove { x: wallLayer.width; y: 0 }
                        PathLine { x: wallLayer.x1; y: wallLayer.y0 }
                        PathMove { x: 0; y: wallLayer.height }
                        PathLine { x: wallLayer.x0; y: wallLayer.y1 }
                        PathMove { x: wallLayer.width; y: wallLayer.height }
                        PathLine { x: wallLayer.x1; y: wallLayer.y1 }
                    }
                }
                Rectangle {
                    x: wallLayer.x0
                    y: wallLayer.y0
                    width: wallLayer.x1 - wallLayer.x0
                    height: wallLayer.y1 - wallLayer.y0
                    radius: Theme.radius * wallLayer.s
                    color: Theme.alpha(wallLayer.tint, 0.08 + 0.20 * Math.max(0, wallLayer.p))
                    border.width: Math.max(4, 22 * wallLayer.s)
                    border.color: Theme.alpha(wallLayer.tint, 0.35 + 0.6 * Math.max(0, wallLayer.p))
                    // brick courses across the slab: reads as a wall, not a frame
                    Repeater {
                        model: 6
                        Rectangle {
                            required property int index
                            x: parent.border.width
                            width: parent.width - 2 * parent.border.width
                            y: parent.height * (index + 1) / 7
                            height: Math.max(1, 3 * wallLayer.s)
                            color: Theme.alpha(wallLayer.tint, 0.16 + 0.14 * Math.max(0, wallLayer.p))
                        }
                    }
                }
            }

            // The screen's own layer registered with the image (ScreenBase.mirrorOverlay; the Pose Wall's openings,
            // the duel's badges): one instance per picture, told which player it belongs to.
            Loader {
                id: screenOverlay
                readonly property Item mirrorView: view
                readonly property Item mirrorStage: stage
                readonly property int cellSlot: pic.cellSlot
                readonly property point cellFocus: pic.focusPt
                anchors.fill: parent
                active: pic.live && stage.screen && stage.screen.mirrorOverlay ? true : false
                sourceComponent: active ? stage.screen.mirrorOverlay : null
            }

            // Ghosts first (under the live skeletons), breathing so they are never mistaken for the visitor: the
            // active limbs solid, the rest of the goal body faint (ScreenBase.ghostContext) so they hang on a body.
            Repeater {
                model: 2
                SkeletonItem {
                    id: ghost
                    required property int index
                    readonly property int slot: index < pic.slots.length ? pic.slots[index] : -1
                    readonly property bool wanted: pic.live && slot >= 0 && (stage.screen ? stage.screen.showGhost : false)
                    anchors.fill: parent
                    style: "ghost"
                    mirrored: view.mirrored
                    sourceRect: view.sourceRect
                    sourceWidth: Kiosk.sourceWidth
                    sourceHeight: Kiosk.sourceHeight
                    strokeWidth: stage.ghostStroke
                    contextOpacity: stage.ghostContext
                    baseColor: Theme.violet
                    transform: Scale {
                        origin.x: pic.focusPt.x
                        origin.y: pic.focusPt.y
                        xScale: stage.screen ? stage.screen.ghostScale : 1
                        yScale: xScale
                    }
                    visible: wanted
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite
                        running: ghost.visible
                        NumberAnimation { from: 0.6; to: 0.85; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 0.85; to: 0.6; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                    }
                    function sync() {
                        if (wanted) {
                            Kiosk.registerSkeleton(ghost, slot, "ghost")
                        } else {
                            Kiosk.unregisterSkeleton(ghost)
                            ghost.release()
                        }
                    }
                    onWantedChanged: sync()
                    onSlotChanged: sync()
                    Component.onCompleted: sync()
                    Component.onDestruction: Kiosk.unregisterSkeleton(ghost)
                }
            }
            Repeater {
                model: 2
                SkeletonItem {
                    id: live
                    required property int index
                    readonly property int slot: index < pic.slots.length ? pic.slots[index] : -1
                    readonly property bool wanted: pic.live && slot >= 0 && (stage.screen ? stage.screen.showSkeleton : false)
                    anchors.fill: parent
                    style: "live"
                    mirrored: view.mirrored
                    sourceRect: view.sourceRect
                    sourceWidth: Kiosk.sourceWidth
                    sourceHeight: Kiosk.sourceHeight
                    strokeWidth: Theme.highContrast ? 12 : 8
                    baseColor: Theme.alpha(Theme.text, Theme.highContrast ? 0.95 : 0.75)
                    goodColor: Theme.aqua
                    warnColor: Theme.amber
                    visible: wanted
                    function sync() {
                        if (wanted) {
                            Kiosk.registerSkeleton(live, slot, "live")
                        } else {
                            Kiosk.unregisterSkeleton(live)
                            live.release()
                        }
                    }
                    onWantedChanged: sync()
                    onSlotChanged: sync()
                    Component.onCompleted: sync()
                    Component.onDestruction: Kiosk.unregisterSkeleton(live)
                }
            }

            // Join ring: fills around the head while someone in the zone holds a hand up (UI_DESIGN 5). The picture
            // clips its overlays, so a head near its edge (someone walking in while the framing catches up, or
            // standing at the edge of the camera's view) would lose part of the ring: the ring then shrinks a little,
            // and if that is not enough it moves inward, so it is always whole. A fixed set of delegates (the most
            // people the zone holds) reads Kiosk.people by index: no delegate is created or destroyed per frame.
            Repeater {
                model: pic.joinRing ? 6 : 0
                Item {
                    id: ring
                    required property int index
                    readonly property var person: index < Kiosk.people.length ? Kiosk.people[index] : null
                    readonly property point c: person ? view.mapFromSource(person.hx, person.hy) : Qt.point(0, 0)
                    readonly property real cx: c.x - view.contentRect.x
                    readonly property real cy: c.y - view.contentRect.y
                    readonly property real cw: view.contentRect.width
                    readonly property real ch: view.contentRect.height
                    readonly property real margin: 12
                    readonly property real wanted: person ? Math.max(60, person.hr * view.pixelScale * 1.25) : 60
                    readonly property real room: Math.min(cx, cw - cx, cy, ch - cy) - margin
                    readonly property real r: Math.max(48, Math.min(wanted, Math.max(room, 0.6 * wanted),
                                                                     cw / 2 - margin, ch / 2 - margin))
                    visible: person !== null && person.inZone && !person.engaged && person.hr > 0
                    x: Math.max(margin, Math.min(cw - margin - 2 * r, cx - r))
                    y: Math.max(margin, Math.min(ch - margin - 2 * r, cy - r))
                    width: 2 * r
                    height: 2 * r
                    RingArc {
                        anchors.fill: parent
                        progress: ring.person ? ring.person.joinProgress : 0
                        thickness: 14
                        color: Theme.aqua
                        trackColor: Theme.alpha(Theme.text, 0.22)
                        glowStrength: 1.2
                    }
                }
            }
        }
    }
}
