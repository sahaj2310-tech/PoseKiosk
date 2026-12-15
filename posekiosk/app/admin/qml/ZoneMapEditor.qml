// ZoneMapEditor - top-down map of the floor in front of the kiosk with the play zone to drag (edges, corners or the
// whole rectangle; snapped to 5 cm by Admin.zone) and everyone in view as a dot. Mirrored like the visitor mirror:
// the visitor's left (+x) is on the left of the screen, the kiosk at the top. Arrow keys move the zone (Shift: edges).
import QtQuick
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native

FocusScope {
    id: root

    property var draft: ({ "xMin": -1, "xMax": 1, "dMin": 1.5, "dMax": 3.5 })
    property var saved: draft
    property var people: []
    property real hfovDeg: 75
    property real extentX: 2.5
    /** Farthest distance shown: a metre beyond the zone in force (fixed while dragging, so the map does not zoom). */
    property real depthMax: Math.max(5, Math.ceil(saved.dMax + 1))
    property bool mirrored: true

    readonly property real pad: 70
    readonly property real mapTop: 150
    readonly property real s: Math.max(1, Math.min((width - 2 * pad) / (2 * extentX), (height - mapTop - pad) / depthMax))
    readonly property real cx: width / 2
    function mapX(x) { return cx + (mirrored ? -x : x) * s }
    function mapD(d) { return mapTop + d * s }

    readonly property real zx0: Math.min(mapX(draft.xMin), mapX(draft.xMax))
    readonly property real zx1: Math.max(mapX(draft.xMin), mapX(draft.xMax))
    readonly property real zy0: mapD(draft.dMin)
    readonly property real zy1: mapD(draft.dMax)

    activeFocusOnTab: true
    Keys.onPressed: (e) => {
        const step = 0.05
        let handle = "body", dx = 0, dd = 0
        if (e.key === Qt.Key_Left) dx = mirrored ? step : -step
        else if (e.key === Qt.Key_Right) dx = mirrored ? -step : step
        else if (e.key === Qt.Key_Up) dd = -step
        else if (e.key === Qt.Key_Down) dd = step
        else return
        if (e.modifiers & Qt.ShiftModifier)
            handle = dd !== 0 ? (dd < 0 ? "near" : "far") : ((dx > 0) ? "left" : "right")
        Admin.zone.drag(handle, dx, dd, draft.xMin, draft.xMax, draft.dMin, draft.dMax)
        Admin.touch()
        e.accepted = true
    }

    Rectangle {
        anchors.fill: parent
        radius: Adm.radius
        color: Adm.well
        border.width: root.activeFocus ? 3 : Adm.hairline
        border.color: root.activeFocus ? Theme.alpha(Theme.aqua, 0.7) : Theme.edge
    }

    Item {
        anchors.fill: parent
        clip: true

        // camera field of view
        Shape {
            id: fovShape
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            readonly property real reach: root.depthMax * root.s * 1.05
            readonly property real spread: Math.tan(root.hfovDeg / 2 * Math.PI / 180) * reach
            ShapePath {
                strokeColor: Theme.alpha(Theme.text, 0.30)
                strokeWidth: 3
                fillGradient: LinearGradient {
                    x1: root.cx; y1: root.mapTop; x2: root.cx; y2: root.mapTop + root.depthMax * root.s
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.text, 0.13) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.text, 0.03) }
                }
                startX: root.cx; startY: root.mapTop
                PathLine { x: root.cx - fovShape.spread; y: root.mapTop + fovShape.reach }
                PathLine { x: root.cx + fovShape.spread; y: root.mapTop + fovShape.reach }
                PathLine { x: root.cx; y: root.mapTop }
            }
        }
        // half-metre grid with metre labels
        Repeater {
            model: Math.floor(root.depthMax * 2)
            Rectangle {
                required property int index
                readonly property bool major: (index + 1) % 2 === 0
                x: root.pad * 0.5
                width: root.width - root.pad
                y: root.mapD((index + 1) / 2)
                height: 2
                color: Theme.alpha(Theme.muted, major ? 0.16 : 0.07)
                AdmText {
                    visible: parent.major
                    x: 6
                    y: -height - 4
                    role: "caption"
                    tabular: true
                    text: ((parent.index + 1) / 2) + " m"
                    color: Adm.faint
                }
            }
        }
        Repeater {
            model: Math.floor(root.extentX * 2) * 2 + 1
            Rectangle {
                required property int index
                readonly property real m: (index - Math.floor(root.extentX * 2)) / 2
                x: root.mapX(m) - 1
                width: 2
                y: root.mapTop
                height: root.height - root.mapTop - root.pad * 0.5
                color: Theme.alpha(Theme.muted, m === 0 ? 0.18 : (Math.abs(m % 1) < 0.01 ? 0.10 : 0.05))
            }
        }

        // the saved zone, faint, while the draft differs
        Rectangle {
            visible: root.saved.xMin !== root.draft.xMin || root.saved.xMax !== root.draft.xMax
                     || root.saved.dMin !== root.draft.dMin || root.saved.dMax !== root.draft.dMax
            x: Math.min(root.mapX(root.saved.xMin), root.mapX(root.saved.xMax))
            y: root.mapD(root.saved.dMin)
            width: Math.abs(root.mapX(root.saved.xMax) - root.mapX(root.saved.xMin))
            height: (root.saved.dMax - root.saved.dMin) * root.s
            radius: 16
            color: "transparent"
            border.width: 3
            border.color: Theme.alpha(Theme.text, 0.25)
        }

        // the draft zone
        Rectangle {
            id: zoneRect
            x: root.zx0
            y: root.zy0
            width: root.zx1 - root.zx0
            height: root.zy1 - root.zy0
            radius: 16
            color: Theme.alpha(Theme.aqua, bodyDrag.active ? 0.16 : 0.10)
            border.width: 5
            border.color: Theme.alpha(Theme.aqua, 0.9)
            // size, just under the rectangle so it never sits under a person's dot
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                y: parent.height + 22
                width: sizeText.implicitWidth + 36
                height: sizeText.implicitHeight + 12
                radius: height / 2
                color: Theme.alpha(Theme.ink, 0.8)
                border.width: Adm.hairline
                border.color: Theme.alpha(Theme.aqua, 0.5)
                AdmText {
                    id: sizeText
                    anchors.centerIn: parent
                    role: "caption"
                    tabular: true
                    text: Adm.num(root.draft.width, 2) + " × " + Adm.num(root.draft.depth, 2) + " m"
                    color: Theme.text
                }
            }
            // The body is grabbed only inside the handles' reach (inset by half a handle), so a press anywhere on a
            // drawn handle resizes and never moves the whole zone; the handles also sit above it (z) and may take
            // over a gesture the body started (grabPermissions below).
            Item {
                id: bodyArea
                anchors.fill: parent
                anchors.margins: 42
                DragHandler {
                    id: bodyDrag
                    target: null
                    grabPermissions: PointerHandler.CanTakeOverFromItems | PointerHandler.ApprovesTakeOverByAnything
                    property var start: null
                    onActiveChanged: start = active ? Object.assign({}, root.draft) : null
                    onTranslationChanged: if (active && start) {
                        Admin.zone.drag("body", (root.mirrored ? -1 : 1) * translation.x / root.s, translation.y / root.s,
                                        start.xMin, start.xMax, start.dMin, start.dMax)
                        Admin.touch()
                    }
                }
                HoverHandler { cursorShape: bodyDrag.active ? Qt.ClosedHandCursor : Qt.OpenHandCursor }
            }
        }

        // edge and corner handles
        Repeater {
            model: [
                { "h": "left", "ax": 0, "ay": 0.5 }, { "h": "right", "ax": 1, "ay": 0.5 },
                { "h": "near", "ax": 0.5, "ay": 0 }, { "h": "far", "ax": 0.5, "ay": 1 },
                { "h": "near_left", "ax": 0, "ay": 0 }, { "h": "near_right", "ax": 1, "ay": 0 },
                { "h": "far_left", "ax": 0, "ay": 1 }, { "h": "far_right", "ax": 1, "ay": 1 }
            ]
            Item {
                id: handle
                required property var modelData
                readonly property bool corner: modelData.h.indexOf("_") > 0
                // on the mirrored map the visitor's left edge is the left one on screen
                readonly property string name: root.mirrored ? modelData.h
                                             : modelData.h.replace("left", "@").replace("right", "left").replace("@", "right")
                objectName: "zoneHandle_" + modelData.h
                z: 2
                width: 84
                height: 84
                x: root.zx0 + (root.zx1 - root.zx0) * modelData.ax - width / 2
                y: root.zy0 + (root.zy1 - root.zy0) * modelData.ay - height / 2
                Rectangle {
                    anchors.centerIn: parent
                    width: handle.corner ? 40 : (handle.modelData.ay === 0.5 ? 22 : 64)
                    height: handle.corner ? 40 : (handle.modelData.ay === 0.5 ? 64 : 22)
                    radius: Math.min(width, height) / 2
                    color: drag.active || hover.hovered ? Theme.aqua : Theme.text
                    border.width: 4
                    border.color: Theme.ink
                    scale: drag.active ? 1.2 : 1
                    Behavior on scale { NumberAnimation { duration: Theme.fast } }
                }
                HoverHandler {
                    id: hover
                    cursorShape: handle.corner ? (handle.modelData.ax === handle.modelData.ay ? Qt.SizeFDiagCursor : Qt.SizeBDiagCursor)
                               : (handle.modelData.ay === 0.5 ? Qt.SizeHorCursor : Qt.SizeVerCursor)
                }
                DragHandler {
                    id: drag
                    target: null
                    // a handle wins over the zone's body and over the page's scrolling (a resize is never lost)
                    grabPermissions: PointerHandler.CanTakeOverFromAnything
                    property var start: null
                    onActiveChanged: start = active ? Object.assign({}, root.draft) : null
                    onTranslationChanged: if (active && start) {
                        Admin.zone.drag(handle.name, (root.mirrored ? -1 : 1) * translation.x / root.s, translation.y / root.s,
                                        start.xMin, start.xMax, start.dMin, start.dMax)
                        Admin.touch()
                    }
                }
            }
        }

        // people in view
        Repeater {
            model: root.people
            Item {
                id: dot
                required property var modelData
                readonly property bool player: modelData.engaged && modelData.slot >= 0
                readonly property color tint: player ? Theme.playerColor(modelData.slot) : Theme.muted
                x: root.mapX(modelData.x)
                y: root.mapD(modelData.d)
                Behavior on x { SmoothedAnimation { velocity: 2400 } }
                Behavior on y { SmoothedAnimation { velocity: 2400 } }
                Halo { visible: dot.player; anchors.centerIn: parent; width: 76; height: 76; radius: 38; color: dot.tint; spread: 30 }
                Rectangle {
                    anchors.centerIn: parent
                    width: dot.player ? 76 : 56
                    height: width
                    radius: width / 2
                    color: dot.player ? dot.tint : "transparent"
                    border.width: dot.player ? 0 : 6
                    border.color: dot.tint
                }
                Rectangle {
                    visible: dot.modelData.inDraft
                    anchors.centerIn: parent
                    width: 104; height: 104; radius: 52
                    color: "transparent"
                    border.width: 3
                    border.color: Theme.alpha(Theme.aqua, 0.65)
                }
                AdmText {
                    visible: dot.player
                    anchors.centerIn: parent
                    role: "label"
                    text: String(dot.modelData.slot + 1)
                    color: Theme.ink
                    font.weight: Theme.black
                }
            }
        }
    }

    // the kiosk at the top edge
    Rectangle {
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.mapTop - 40
        width: 300
        height: 18
        radius: 9
        color: Theme.text
        Halo { anchors.fill: parent; radius: parent.radius; color: Theme.text; strength: 0.45; spread: 22 }
    }
    AdmText {
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.mapTop - 110
        role: "caption"
        key: "admin.zone.kiosk"
    }
    Row {
        x: Adm.pad
        y: Adm.gap
        spacing: 12
        AdmIcon { anchors.verticalCenter: parent.verticalCenter; name: "swap"; size: 40; color: Theme.muted }
        AdmText { anchors.verticalCenter: parent.verticalCenter; role: "caption"; key: "admin.zone.mirrored_note" }
    }
}
