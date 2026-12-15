// SelectionBar - tools for the selected handle, docked at the bottom of the stage: its name, pin (hands and feet),
// the depth control (drag the knob toward / away, or tap - / +: the non-drag alternative), snap (hands) and reset.
// Reports its natural width as implicitWidth; the stage centres it.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property var popover: null
    /** Little room (the numbers drawer is open): only name, pin and reset. */
    property bool compact: false
    readonly property string handle: Studio.selectedHandle
    readonly property string limb: Studio.selectedLimb
    readonly property bool isEnd: handle === "l_wrist" || handle === "r_wrist" || handle === "l_ankle" || handle === "r_ankle"
    readonly property bool isHand: handle === "l_wrist" || handle === "r_wrist" || handle === "l_elbow" || handle === "r_elbow"
    readonly property bool pinned: limb.length > 0 && Studio.pins.indexOf(limb) >= 0
    readonly property bool planted: limb.length > 0 && Studio.planted.indexOf(limb) >= 0

    implicitHeight: 124
    implicitWidth: row.implicitWidth + 2 * 30
    opacity: handle.length > 0 && !Studio.playing ? 1 : 0
    visible: opacity > 0.01
    Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.alpha(Theme.ink, 0.88)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.aqua, 0.45)
    }
    Row {
        id: row
        anchors.verticalCenter: parent.verticalCenter
        x: 30
        spacing: 12
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: 20
            height: 20
            radius: 10
            color: Theme.aqua
        }
        Text {
            anchors.verticalCenter: parent.verticalCenter
            text: root.handle ? root.t("studio.handle." + root.handle) : ""
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.label
            font.weight: Theme.black
            rightPadding: 10
        }
        ToolButton {
            anchors.verticalCenter: parent.verticalCenter
            visible: root.isEnd
            height: 96
            icon: root.planted && root.pinned ? "floor" : "pin"
            checked: root.pinned
            accent: Theme.violet
            textSize: 36
            text: root.t(root.pinned ? (root.planted ? "studio.select.planted" : "studio.select.pinned") : "studio.select.pin")
            onClicked: Studio.togglePinSelected()
        }
        // Depth: farther | knob | closer.
        Rectangle {
            id: depth
            visible: !root.compact
            anchors.verticalCenter: parent.verticalCenter
            width: 404
            height: 96
            radius: 48
            color: Theme.alpha(Theme.panel, 0.9)
            border.width: Theme.hairline
            border.color: Theme.glassEdge
            ToolButton {
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                width: 96
                height: 96
                kind: "ghost"
                icon: "minus"
                iconSize: 36
                tooltip: root.t("studio.a11y.farther")
                autoRepeat: true
                onClicked: Studio.nudgeDepth(-1)
            }
            Item {
                id: knobArea
                anchors.centerIn: parent
                width: 200
                height: 84
                Rectangle {
                    id: knob
                    readonly property real rest: (knobArea.width - width) / 2
                    x: rest
                    width: 160
                    height: 76
                    y: 4
                    radius: 38
                    color: drag.active ? Theme.alpha(Theme.aqua, 0.30) : Theme.alpha(Theme.aqua, 0.14)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.aqua, 0.8)
                    Row {
                        anchors.centerIn: parent
                        spacing: 4
                        SIcon { anchors.verticalCenter: parent.verticalCenter; name: "depth"; size: 36; color: Theme.aqua; angle: 90 }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: root.t("studio.select.depth")
                            color: Theme.text
                            textFormat: Text.PlainText
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.caption
                            font.weight: Theme.semibold
                        }
                    }
                    DragHandler {
                        id: drag
                        xAxis.enabled: true
                        yAxis.enabled: false
                        xAxis.minimum: -70
                        xAxis.maximum: knob.rest * 2 + 70
                        onActiveChanged: {
                            if (active)
                                Studio.depthBegin()
                            else {
                                Studio.depthEnd()
                                knob.x = Qt.binding(() => knob.rest)  // back to rest, and following it again
                            }
                        }
                    }
                    onXChanged: if (drag.active) Studio.depthDrag((x - rest) / 260 * 0.25)
                }
            }
            ToolButton {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: 96
                height: 96
                kind: "ghost"
                icon: "plus"
                iconSize: 36
                tooltip: root.t("studio.a11y.closer")
                autoRepeat: true
                onClicked: Studio.nudgeDepth(1)
            }
        }
        ToolButton {
            id: snapBtn
            anchors.verticalCenter: parent.verticalCenter
            visible: root.isHand && !root.compact
            height: 96
            icon: "snap"
            tooltip: root.t("studio.tool.snap")
            onClicked: if (root.popover) root.popover.openAt(snapBtn, root.t("studio.snap.title"),
                                                             Studio.snapTargets.map(k => ({ "key": k, "text": root.t("studio.snap." + k), "icon": "snap_" + k })),
                                                             (k) => Studio.snapHand(k))
        }
        ToolButton {
            anchors.verticalCenter: parent.verticalCenter
            height: 96
            icon: "reset"
            kind: "ghost"
            tooltip: root.t("studio.a11y.reset_part")
            onClicked: Studio.resetSelected()
        }
    }
}
