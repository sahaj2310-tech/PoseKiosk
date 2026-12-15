// Toast - a short, non-blocking notice pill (icon + one line) that slides in, stays `duration` ms and leaves.
// show(text, kind) - kind: "info" (violet), "success" (aqua), "warning" (amber), "danger" (red, safety only).
// Anchor it where it should appear; it sizes itself to its text up to the available width. A message longer than
// that width (a narrow tower column) takes a second line and the pill grows taller, rather than being cut short.
import QtQuick

Item {
    id: root

    property string text: ""
    property string kind: "info"
    property string icon: ""
    property int duration: 2800
    readonly property bool open: _open

    readonly property color tint: kind === "success" ? Theme.aqua : kind === "warning" ? Theme.amber
                                : kind === "danger" ? Theme.danger : Theme.violet
    readonly property string glyph: icon.length > 0 ? icon
                                  : kind === "success" ? "check" : kind === "warning" || kind === "danger" ? "eye_off" : "hand_raised"

    implicitWidth: 1100
    implicitHeight: Theme.pillHeight + Theme.s2

    property bool _open: false

    function show(message, messageKind) {
        if (message !== undefined)
            text = message
        if (messageKind !== undefined)
            kind = messageKind
        _open = true
        hideTimer.restart()
    }
    function hide() {
        hideTimer.stop()
        _open = false
    }

    Timer { id: hideTimer; interval: root.duration; onTriggered: root._open = false }

    Item {
        id: pill
        anchors.horizontalCenter: parent.horizontalCenter
        width: Math.min(root.width, row.implicitWidth + 2 * Theme.s5)
        height: Math.max(root.height, label.height + 2 * Theme.s3)
        property real reveal: root._open ? 1 : 0
        Behavior on reveal { NumberAnimation { duration: root._open ? Theme.slow : Theme.normal; easing.type: root._open ? Theme.easing : Theme.easingIn } }
        y: -(1 - reveal) * 50
        opacity: reveal
        visible: reveal > 0.001

        Halo {
            anchors.fill: parent
            radius: root.height / 2
            color: root.tint
            strength: 0.6
            spread: 30
        }
        Rectangle {
            anchors.fill: parent
            radius: root.height / 2
            color: Theme.mix(Theme.glass, Theme.alpha(root.tint, 0.9), 0.10)
            border.width: Theme.hairline
            border.color: Theme.alpha(root.tint, 0.6)
        }
        Row {
            id: row
            anchors.centerIn: parent
            spacing: Theme.s3
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: root.height - 40
                height: width
                radius: width / 2
                color: Theme.alpha(root.tint, 0.18)
                Icon {
                    anchors.centerIn: parent
                    size: parent.width * 0.64
                    name: root.glyph
                    color: root.tint
                    weight: 3
                }
            }
            Text {
                id: label
                objectName: "toastText"
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, root.width - root.height - 2 * Theme.s5)
                text: root.text
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.semibold
                font.pixelSize: Theme.textSm
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                lineHeight: 1.05
                elide: Text.ElideRight
            }
        }
    }
}
