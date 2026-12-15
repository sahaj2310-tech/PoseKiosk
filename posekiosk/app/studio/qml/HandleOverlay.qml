// HandleOverlay - what the studio draws over the mannequin's handles: the selected handle's breathing ring, pins on
// held hands and feet, a soft amber arc where a joint limit (or the reach of a limb) stopped a drag, and the
// expanding ring of "show me". Positions come from MannequinItem.handlePositions (item coordinates of `figure`).
import QtQuick
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property Item figure: null
    readonly property var pos: figure ? figure.handlePositions : ({})
    readonly property real hr: figure ? Math.max(18, figure.handleRadius) : 30
    readonly property var limbEnds: ({ "l_arm": "l_wrist", "r_arm": "r_wrist", "l_leg": "l_ankle", "r_leg": "r_ankle" })

    function at(name) { return pos && pos[name] !== undefined ? pos[name] : null }

    // ------------------------------------------------------------------ selected handle: breathing ring
    Item {
        id: sel
        readonly property var p: root.at(Studio.selectedHandle)
        visible: p !== null && Studio.selectedHandle.length > 0 && !Studio.playing
        x: p ? p.x : 0
        y: p ? p.y : 0
        Rectangle {
            id: ring
            readonly property real r: root.hr * 1.65
            x: -r
            y: -r
            width: 2 * r
            height: 2 * r
            radius: r
            color: "transparent"
            border.width: 5
            border.color: Theme.alpha(Theme.aqua, 0.85)
            SequentialAnimation on opacity {
                running: sel.visible
                loops: Animation.Infinite
                NumberAnimation { from: 0.45; to: 1.0; duration: 900; easing.type: Easing.InOutSine }
                NumberAnimation { from: 1.0; to: 0.45; duration: 900; easing.type: Easing.InOutSine }
            }
        }
        Halo {
            x: ring.x
            y: ring.y
            width: ring.width
            height: ring.height
            radius: ring.radius
            color: Theme.aqua
            strength: 0.6
            spread: 22
        }
    }

    // ------------------------------------------------------------------ pins (held hands and feet)
    Repeater {
        model: ["l_arm", "r_arm", "l_leg", "r_leg"]
        Item {
            id: pin
            required property string modelData
            readonly property string handle: root.limbEnds[modelData]
            readonly property var p: root.at(handle)
            readonly property bool pinned: Studio.pins.indexOf(modelData) >= 0
            readonly property bool planted: Studio.planted.indexOf(modelData) >= 0
            visible: p !== null && pinned && !Studio.playing
            x: p ? p.x : 0
            y: p ? p.y : 0
            // A small badge up and to the side of the handle: violet pin for a held hand, a floor lock for a foot.
            Rectangle {
                id: badge
                readonly property real s: Math.max(44, root.hr * 1.15)
                x: root.hr * 0.55
                y: -root.hr * 0.55 - s
                width: s
                height: s
                radius: s / 2
                color: Theme.mix(Theme.ink, Theme.violet, 0.28)
                border.width: 3
                border.color: Theme.violet
                SIcon {
                    anchors.centerIn: parent
                    name: pin.planted && pin.modelData.indexOf("leg") >= 0 ? "floor" : "pin"
                    size: parent.width * 0.72
                    color: Theme.text
                    weight: 3.4
                }
            }
        }
    }

    // ------------------------------------------------------------------ limit arc
    Item {
        id: limit
        readonly property var info: Studio.limit
        readonly property var p: info && info.handle ? root.at(info.handle) : null
        readonly property real r: root.hr * 2.1
        opacity: p !== null && Studio.dragging ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.fast } }
        x: p ? p.x : 0
        y: p ? p.y : 0
        Shape {
            id: arcShape
            x: -limit.r - 40
            y: -limit.r - 40
            width: 2 * limit.r + 80
            height: 2 * limit.r + 80
            preferredRendererType: Shape.CurveRenderer
            readonly property real c: width / 2
            readonly property real a: limit.info && limit.info.angle !== undefined ? limit.info.angle : 0
            ShapePath {
                strokeColor: Theme.alpha(Theme.amber, 0.16)
                strokeWidth: 44
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                PathAngleArc { centerX: arcShape.c; centerY: arcShape.c; radiusX: limit.r; radiusY: limit.r; startAngle: arcShape.a - 42; sweepAngle: 84 }
            }
            ShapePath {
                strokeColor: Theme.amber
                strokeWidth: 9
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                PathAngleArc { centerX: arcShape.c; centerY: arcShape.c; radiusX: limit.r; radiusY: limit.r; startAngle: arcShape.a - 34; sweepAngle: 68 }
            }
        }
        Rectangle {
            readonly property real a: (limit.info && limit.info.angle !== undefined ? limit.info.angle : 0) * Math.PI / 180
            x: Math.cos(a) * (limit.r + 70) - width / 2
            y: Math.sin(a) * (limit.r + 70) - height / 2
            width: limitText.implicitWidth + 40
            height: 72
            radius: 36
            color: Theme.alpha(Theme.ink, 0.82)
            border.width: Theme.hairline
            border.color: Theme.alpha(Theme.amber, 0.7)
            Text {
                id: limitText
                anchors.centerIn: parent
                text: (I18n.revision, I18n.t("studio.select.limit"))
                color: Theme.amber
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
            }
        }
    }

    // ------------------------------------------------------------------ "show me": an expanding ring
    Item {
        id: focusRing
        property string handle: ""
        readonly property var p: handle ? root.at(handle) : null
        visible: p !== null
        x: p ? p.x : 0
        y: p ? p.y : 0
        Rectangle {
            id: wave
            x: -width / 2
            y: -height / 2
            width: root.hr * 2
            height: width
            radius: width / 2
            color: "transparent"
            border.width: 6
            border.color: Theme.amber
            opacity: 0
        }
        ParallelAnimation {
            id: waveAnim
            NumberAnimation { target: wave; property: "width"; from: root.hr * 2; to: root.hr * 9; duration: 1100; easing.type: Easing.OutCubic }
            NumberAnimation { target: wave; property: "opacity"; from: 0.95; to: 0; duration: 1100; easing.type: Easing.OutQuad }
        }
        Connections {
            target: Studio
            function onFocus(handle) {
                focusRing.handle = handle
                waveAnim.restart()
            }
        }
    }
}
