// AdmBadge - a small status pill: a dot or icon plus a word, tinted by `tone` (ok | warn | bad | info | neutral).
import QtQuick
import Posekiosk

Item {
    id: root

    property string text: ""
    property string key: ""
    property var args: undefined
    property string tone: "neutral"
    property string icon: ""
    property bool dot: icon.length === 0
    property bool pulse: false
    readonly property color tint: Adm.tone(tone)

    implicitHeight: 64
    implicitWidth: row.implicitWidth + 2 * Adm.gapSm + 8

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.alpha(root.tint, 0.13)
        border.width: Adm.hairline
        border.color: Theme.alpha(root.tint, 0.45)
    }
    Row {
        id: row
        anchors.centerIn: parent
        spacing: 12
        Rectangle {
            visible: root.dot
            anchors.verticalCenter: parent.verticalCenter
            width: 16
            height: 16
            radius: 8
            color: root.tint
            SequentialAnimation on opacity {
                running: root.pulse && root.visible
                loops: Animation.Infinite
                NumberAnimation { from: 1; to: 0.25; duration: 700; easing.type: Easing.InOutSine }
                NumberAnimation { from: 0.25; to: 1; duration: 700; easing.type: Easing.InOutSine }
            }
        }
        AdmIcon {
            visible: root.icon.length > 0
            anchors.verticalCenter: parent.verticalCenter
            name: root.icon
            size: 40
            weight: 3
            color: root.tint
        }
        AdmText {
            anchors.verticalCenter: parent.verticalCenter
            role: "caption"
            text: root.text.length > 0 ? root.text : Adm.t(root.key, root.args)
            color: Theme.mix(Theme.text, root.tint, 0.35)
            font.weight: Theme.semibold
            tabular: true
        }
    }
}
