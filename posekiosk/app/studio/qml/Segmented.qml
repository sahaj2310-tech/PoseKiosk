// Segmented - a row of mutually exclusive choices with a gliding highlight (views, sides, categories).
// `options`: [{key, text}]; `current`: the selected key; chosen(key) when a segment is tapped.
import QtQuick
import Posekiosk

Item {
    id: root

    property var options: []
    property string current: ""
    property color accent: Theme.aqua
    property real textSize: 40
    property real minSegment: 120

    signal chosen(string key)

    readonly property int count: options ? options.length : 0
    readonly property int currentIndex: {
        for (let i = 0; i < count; i++)
            if (options[i].key === current)
                return i
        return -1
    }
    readonly property real segW: count > 0 ? (width - 8) / count : width

    implicitHeight: 104
    implicitWidth: Math.max(count * minSegment, 200)

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.alpha(Theme.panel, 0.85)
        border.width: Theme.hairline
        border.color: Theme.glassEdge
    }
    Rectangle {
        id: knob
        visible: root.currentIndex >= 0
        x: 4 + root.currentIndex * root.segW
        y: 4
        width: root.segW
        height: root.height - 8
        radius: height / 2
        color: Theme.alpha(root.accent, 0.20)
        border.width: Theme.hairline
        border.color: Theme.alpha(root.accent, 0.85)
        Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Halo { anchors.fill: parent; radius: parent.radius; color: root.accent; strength: 0.45; spread: 16 }
    }
    Row {
        x: 4
        y: 4
        Repeater {
            model: root.options
            Item {
                id: seg
                required property var modelData
                required property int index
                width: root.segW
                height: root.height - 8
                readonly property bool on: index === root.currentIndex
                Text {
                    anchors.centerIn: parent
                    width: parent.width - 20
                    horizontalAlignment: Text.AlignHCenter
                    text: seg.modelData.text
                    color: seg.on ? root.accent : (area.containsMouse ? Theme.text : Theme.textSoft)
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                    font.family: Theme.fontFamily
                    font.pixelSize: root.textSize
                    font.weight: seg.on ? Theme.black : Theme.semibold
                    Behavior on color { ColorAnimation { duration: Theme.fast } }
                }
                MouseArea {
                    id: area
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.chosen(seg.modelData.key)
                }
            }
        }
    }
}
