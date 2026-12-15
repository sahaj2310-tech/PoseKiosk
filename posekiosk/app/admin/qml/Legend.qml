// Legend - one legend entry of a map: a dot (filled, hollow or ringed) and its meaning.
import QtQuick
import Posekiosk

Row {
    id: root

    property color tint: Theme.aqua
    property bool filled: true
    property bool ring: false
    property string key: ""

    spacing: 12

    Item {
        width: 44
        height: 44
        anchors.verticalCenter: parent.verticalCenter
        Rectangle {
            anchors.centerIn: parent
            width: root.ring ? 40 : 30
            height: width
            radius: width / 2
            color: root.filled && !root.ring ? root.tint : "transparent"
            border.width: root.filled && !root.ring ? 0 : (root.ring ? 3 : 5)
            border.color: root.tint
        }
    }
    AdmText { anchors.verticalCenter: parent.verticalCenter; role: "caption"; key: root.key }
}
