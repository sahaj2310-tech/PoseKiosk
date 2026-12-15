// WallView - the Pose Wall inside the mirror (ScreenBase.mirrorOverlay): a violet glass wall with the body-shaped
// opening of the goal pose (the engine's ghost in the player's own proportions) flies toward the player in
// perspective. Parts (PoseWallItem): slab, rim (the outline, coloured by the player's live fit), glow (the pass
// flash) and cracks (the crash).
//
// With two players the mirror is split into one picture per player (ScreenBase.mirrorSplit) and the stage creates one
// WallView per cell: `parent.cellSlot` names that cell's player (-1 on a shared picture: every opening) and
// `parent.cellFocus` the point the wall is scaled about - the player's own centre - so each opening grows in place
// over its player and never slides across the picture.
//
// The geometry is built in the mapping of the wall's arrival frame: the picture's sourceRect is latched when a wall
// starts and only re-latched when the framing has drifted noticeably (3 % of the crop) - not on every frame the
// auto-framing moves - so a wall builds once per opening plus the odd re-latch; the approach, the pass and the crash
// are scale / opacity / translation animations here.
import QtQuick
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native

Item {
    id: root
    objectName: "wallView"

    readonly property Item view: parent && parent.mirrorView ? parent.mirrorView : null
    readonly property Item mstage: parent && parent.mirrorStage ? parent.mirrorStage : null
    /** Player of this cell (-1 = every player: a shared picture). */
    readonly property int cellSlot: parent && parent.cellSlot !== undefined ? parent.cellSlot : -1
    readonly property QtObject w: Games.wall
    readonly property string phase: w.phase
    readonly property var last: w.last
    readonly property bool passed: phase === "result" && last.kind === "pass"
    readonly property bool crashed: phase === "result" && last.kind === "crash"
    readonly property point focusPt: parent && parent.cellFocus !== undefined && root.cellSlot >= 0 ? parent.cellFocus
                                     : (mstage ? mstage.focusPoint : Qt.point(width / 2, height * 0.45))
    /** Perspective scale of the wall: far (but already a readable shape) and small, then rushing in (ease-in) until it
        reaches the player. */
    readonly property real approach: phase === "approach" ? 0.3 + 0.7 * Math.pow(w.progress, 1.75)
                                   : (phase === "result" ? 1.0 : 0.3)
    /** Index of this cell's player in Games.wall.slots (its fit and verdict), 0 on a shared picture. */
    readonly property int slotIndex: cellSlot >= 0 ? Math.max(0, w.slots.indexOf(cellSlot)) : 0

    // The mapping the wall is built in: latched when a wall starts, re-latched only when the framing drifted.
    property rect mapRect: Qt.rect(0, 0, 0, 0)
    readonly property rect liveRect: view ? view.sourceRect : Qt.rect(0, 0, 0, 0)
    function latch() { mapRect = liveRect }
    onLiveRectChanged: {
        const a = mapRect, b = liveRect
        if (a.width < 1 || b.width < 1) {
            latch()
            return
        }
        const tol = 0.03 * a.width
        if (Math.abs(a.x - b.x) > tol || Math.abs(a.y - b.y) > tol || Math.abs(a.width - b.width) > tol
                || Math.abs(a.height - b.height) > tol)
            latch()
    }
    Connections {
        target: root.w
        function onIndexChanged() { root.latch() }
    }
    Component.onCompleted: latch()
    property real flyBy: 0  // the wall keeps going past the player after a pass
    property real shake: 0  // crash
    property real recoil: 0  // the wall bounces back after a crash
    readonly property real s: approach * (1 + 0.55 * flyBy - 0.10 * recoil)

    anchors.fill: parent
    visible: w.active && (phase === "approach" || phase === "result")
    opacity: phase === "approach" ? 0.45 + 0.55 * Math.min(1, w.progress * 1.6) : 1

    // Outline of player i's opening (i = position in Games.wall.slots): lights toward aqua as the player fits; after
    // the verdict aqua for who got through and coral for who bumped. The fit is taken in steps of 0.07, so the outline
    // (a vertex colour: a new colour is a rebuild) changes a handful of times per wall, not with every frame's score.
    function rimColor(i) {
        const raw = w.fits.length > i ? Number(w.fits[i]) : 0
        const f = Math.round(raw / 0.07) * 0.07
        const base = Qt.rgba(0.933, 0.922, 1.0, 1)  // lavender white (#EEEBFF)
        if (passed)
            return Theme.aqua
        if (crashed) {
            const slot = w.slots.length > i ? w.slots[i] : i
            return last.fits && last.fits[String(slot)] === true ? Theme.aqua : Theme.coral
        }
        return f < 0.25 ? base : Theme.mix(base, Theme.scoreColor(f), Theme.smoothstep(0.25, 0.6, f))
    }

    onPhaseChanged: {
        if (phase === "result" && last.kind === "pass")
            passAnim.restart()
        else if (phase === "result" && last.kind === "crash")
            crashAnim.restart()
        else {
            passAnim.stop(); crashAnim.stop()
            flyBy = 0; shake = 0; recoil = 0; glow.opacity = 0; cracks.opacity = 0; flash.opacity = 0
        }
    }

    // Tunnel lines from the panel's corners to the wall's: depth without a 3D engine.
    Shape {
        id: tunnel
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        opacity: root.phase === "approach" ? 0.9 : 0.4
        readonly property real x0: root.focusPt.x - root.focusPt.x * root.s
        readonly property real y0: root.focusPt.y - root.focusPt.y * root.s
        readonly property real x1: root.focusPt.x + (root.width - root.focusPt.x) * root.s
        readonly property real y1: root.focusPt.y + (root.height - root.focusPt.y) * root.s
        ShapePath {
            strokeColor: Theme.alpha(Theme.violet, 0.35)
            strokeWidth: 3
            fillColor: "transparent"
            startX: 0; startY: 0
            PathLine { x: tunnel.x0; y: tunnel.y0 }
            PathMove { x: root.width; y: 0 }
            PathLine { x: tunnel.x1; y: tunnel.y0 }
            PathMove { x: 0; y: root.height }
            PathLine { x: tunnel.x0; y: tunnel.y1 }
            PathMove { x: root.width; y: root.height }
            PathLine { x: tunnel.x1; y: tunnel.y1 }
        }
    }

    // The wall itself, in its arrival frame, scaled about the player (each cell: its own player).
    Item {
        id: wallBody
        anchors.fill: parent
        transform: [
            Scale { origin.x: root.focusPt.x; origin.y: root.focusPt.y; xScale: root.s; yScale: root.s },
            Translate { x: root.shake }
        ]
        opacity: Math.max(0, 1 - 0.85 * root.flyBy - 0.75 * root.recoil)
        // A wall that has flown past (or faded after a crash) builds nothing until the next one.
        visible: opacity > 0.005

        PoseWallItem {
            id: slab
            anchors.fill: parent
            part: "slab"
            slot: root.cellSlot
            sourceRect: root.mapRect
            mirrored: root.view ? root.view.mirrored : true
            sourceWidth: Kiosk.sourceWidth
            sourceHeight: Kiosk.sourceHeight
            tint: Theme.grape
        }
        // The frame of the slab: a luminous edge so the wall reads as a panel coming at you.
        Rectangle {
            anchors.fill: parent
            radius: Theme.radius
            color: "transparent"
            border.width: 10
            border.color: Theme.alpha(Theme.mix(Theme.violet, Theme.text, 0.35), 0.85)
        }
        // A short amber flash on the slab when the wall hits.
        Rectangle {
            id: flash
            anchors.fill: parent
            radius: Theme.radius
            color: Theme.alpha(Theme.amber, 0.30)
            opacity: 0
        }
        PoseWallItem {
            id: cracks
            anchors.fill: parent
            part: "cracks"
            slot: root.cellSlot
            sourceRect: slab.sourceRect
            mirrored: slab.mirrored
            sourceWidth: Kiosk.sourceWidth
            sourceHeight: Kiosk.sourceHeight
            crackSeed: root.w.crackSeed
            crackColor: Theme.coral
            opacity: 0
            visible: opacity > 0.01
        }
        PoseWallItem {
            id: rim
            anchors.fill: parent
            part: "rim"
            slot: root.cellSlot
            sourceRect: slab.sourceRect
            mirrored: slab.mirrored
            sourceWidth: Kiosk.sourceWidth
            sourceHeight: Kiosk.sourceHeight
            // A cell's wall has one opening (its player's); the shared picture draws them in slot order.
            rimColor0: root.rimColor(root.slotIndex)
            rimColor1: root.rimColor(root.cellSlot >= 0 ? root.slotIndex : 1)
        }
        PoseWallItem {
            id: glow
            anchors.fill: parent
            part: "glow"
            slot: root.cellSlot
            sourceRect: slab.sourceRect
            mirrored: slab.mirrored
            sourceWidth: Kiosk.sourceWidth
            sourceHeight: Kiosk.sourceHeight
            glowColor: Theme.aqua
            opacity: 0
            visible: opacity > 0.01
        }
    }

    // Pass: the opening flashes aqua, then the wall flies on past the player and fades (a single expanding glow,
    // no confetti).
    SequentialAnimation {
        id: passAnim
        ParallelAnimation {
            NumberAnimation { target: glow; property: "opacity"; from: 0; to: 1; duration: 140; easing.type: Easing.OutQuad }
            NumberAnimation { target: glow; property: "scale"; from: 1; to: 1; duration: 140 }
        }
        ParallelAnimation {
            NumberAnimation { target: glow; property: "opacity"; to: 0; duration: 900; easing.type: Easing.OutCubic }
            NumberAnimation { target: root; property: "flyBy"; from: 0; to: 1; duration: 1000; easing.type: Easing.InCubic }
        }
    }
    // Crash: the wall stops, shudders three times (well under 3 Hz of flashing), cracks spread, then it fades.
    SequentialAnimation {
        id: crashAnim
        ParallelAnimation {
            NumberAnimation { target: cracks; property: "opacity"; from: 0; to: 1; duration: 160 }
            SequentialAnimation {
                NumberAnimation { target: flash; property: "opacity"; from: 0; to: 1; duration: 90 }
                NumberAnimation { target: flash; property: "opacity"; to: 0; duration: 520; easing.type: Easing.OutQuad }
            }
            SequentialAnimation {
                NumberAnimation { target: root; property: "shake"; to: 22; duration: 60 }
                NumberAnimation { target: root; property: "shake"; to: -16; duration: 110 }
                NumberAnimation { target: root; property: "shake"; to: 9; duration: 110 }
                NumberAnimation { target: root; property: "shake"; to: 0; duration: 140; easing.type: Easing.OutQuad }
            }
        }
        PauseAnimation { duration: 360 }
        NumberAnimation { target: root; property: "recoil"; from: 0; to: 1; duration: 480; easing.type: Easing.InQuad }
    }
}
