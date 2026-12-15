// MarkerDiagram - a side-on sketch for the calibration: the kiosk with its camera on the left, the floor, the near
// and far markers, and a figure at the marker of the current step (step: 0 near, 1 far, 2 sides, -1 all markers).
import QtQuick
import QtQuick.Shapes
import Posekiosk

Item {
    id: root

    property int step: -1
    property real nearM: 1.6
    property real farM: 3.4
    readonly property real floorY: height - 70
    readonly property real kioskX: 70
    // everything scales with the height so that nothing leaves the box
    readonly property real kioskH: Math.max(90, Math.min(210, floorY - 90))
    readonly property real camY: floorY - kioskH - 62
    readonly property real figure: Math.max(100, Math.min(180, floorY - 30))
    readonly property real span: Math.max(4.2, farM + 0.8)
    readonly property real metre: (width - kioskX - 160) / span
    function mx(m) { return kioskX + 60 + m * metre }

    Rectangle {
        anchors.fill: parent
        radius: Adm.radiusSm
        color: Adm.well
    }
    // floor
    Rectangle { x: 30; y: root.floorY; width: root.width - 60; height: 3; color: Theme.alpha(Theme.text, 0.25) }
    Repeater {
        model: Math.floor(root.span) + 1
        AdmText {
            required property int index
            x: root.mx(index) - width / 2
            y: root.floorY + 14
            role: "caption"
            tabular: true
            text: index + " m"
            color: Adm.faint
        }
    }
    // kiosk + camera
    Rectangle {
        x: root.kioskX
        y: root.floorY - root.kioskH
        width: 22
        height: root.kioskH
        radius: 6
        color: Theme.alpha(Theme.text, 0.55)
    }
    AdmIcon { x: root.kioskX - 4; y: root.camY; name: "camera"; size: 52; color: Theme.textSoft }
    // view cone
    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: "transparent"
            fillColor: Theme.alpha(Theme.aqua, 0.06)
            startX: root.kioskX + 30; startY: root.camY + 26
            PathLine { x: root.width - 40; y: Math.max(12, root.camY - 34) }
            PathLine { x: root.width - 40; y: root.floorY }
            PathLine { x: root.mx(0.6); y: root.floorY }
            PathLine { x: root.kioskX + 30; y: root.camY + 26 }
        }
    }
    // markers
    Repeater {
        model: [{ "m": root.nearM, "s": 0 }, { "m": root.farM, "s": 1 }]
        Item {
            id: marker
            required property var modelData
            readonly property bool active: root.step === modelData.s || root.step < 0
            readonly property bool done: root.step > modelData.s
            x: root.mx(modelData.m)
            y: root.floorY
            Rectangle {
                x: -60
                y: -9
                width: 120
                height: 18
                radius: 9
                color: marker.done ? Theme.alpha(Theme.aqua, 0.55) : (marker.active ? Theme.amber : Theme.alpha(Theme.text, 0.25))
                SequentialAnimation on opacity {
                    running: marker.active && root.step >= 0 && root.visible
                    loops: Animation.Infinite
                    NumberAnimation { from: 1; to: 0.45; duration: 900; easing.type: Easing.InOutSine }
                    NumberAnimation { from: 0.45; to: 1; duration: 900; easing.type: Easing.InOutSine }
                }
            }
            AdmText {
                // beside the figure while someone stands on this marker, centred above it otherwise
                x: root.step === marker.modelData.s ? root.figure * 0.2 + 8 : -width / 2
                y: -70
                role: "caption"
                tabular: true
                text: marker.modelData.m.toFixed(1) + " m"
                color: marker.active ? Theme.amber : Theme.muted
                font.weight: Theme.semibold
            }
        }
    }
    // the person at the current marker
    AdmIcon {
        visible: root.step >= 0
        readonly property real at: root.step === 0 ? root.nearM : (root.step === 1 ? root.farM : (root.nearM + root.farM) / 2)
        x: root.mx(at) - width / 2
        y: root.step === 2 ? root.floorY - root.figure * 0.75 : root.floorY - root.figure * 0.95  // feet on the floor
        size: root.step === 2 ? root.figure * 0.6 : root.figure
        weight: 2.2
        name: root.step === 2 ? "swap" : "standing"
        color: Theme.aqua
        Behavior on x { NumberAnimation { duration: 700; easing.type: Easing.InOutCubic } }
    }
}
