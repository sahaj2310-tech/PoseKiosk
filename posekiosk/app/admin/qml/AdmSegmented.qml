// AdmSegmented - a row of mutually exclusive options. options: [{value, text}] (or {value, key} for catalogue
// text); `value` is the selected one. Emits picked(value). Left / Right keys move the selection.
import QtQuick
import Posekiosk

Item {
    id: root

    property var options: []
    property var value
    property bool compact: false
    property color accent: Theme.aqua
    property real minSegment: 140

    signal picked(var value)

    readonly property int index: {
        for (let i = 0; i < options.length; i++)
            if (options[i].value === value)
                return i
        return -1
    }

    implicitHeight: compact ? Adm.controlSm : Adm.control
    implicitWidth: segRow.implicitWidth + 12
    opacity: enabled ? 1 : 0.38
    activeFocusOnTab: enabled

    Keys.onLeftPressed: if (index > 0) picked(options[index - 1].value)
    Keys.onRightPressed: if (index < options.length - 1) picked(options[index + 1].value)

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Adm.well
        border.width: Adm.hairline
        border.color: root.activeFocus ? Theme.alpha(Theme.aqua, 0.8) : Theme.edge
    }

    // sliding selection pill
    Rectangle {
        id: pill
        visible: root.index >= 0
        readonly property Item target: root.index >= 0 && root.index < rep.count ? rep.itemAt(root.index) : null
        x: target ? segRow.x + target.x : 6
        y: 6
        width: target ? target.width : 0
        height: root.height - 12
        radius: height / 2
        color: Theme.alpha(root.accent, 0.20)
        border.width: Adm.hairline
        border.color: Theme.alpha(root.accent, 0.75)
        Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
    }

    Row {
        id: segRow
        x: 6
        height: parent.height
        Repeater {
            id: rep
            model: root.options
            Item {
                id: seg
                required property var modelData
                required property int index
                readonly property bool selected: index === root.index
                width: Math.max(root.minSegment, label.implicitWidth + 2 * Adm.pad * (root.compact ? 0.6 : 0.8))
                height: segRow.height
                AdmText {
                    id: label
                    anchors.centerIn: parent
                    role: root.compact ? "caption" : "body"
                    text: seg.modelData.text !== undefined ? seg.modelData.text : Adm.t(seg.modelData.key)
                    color: seg.selected ? Theme.text : (hover.hovered ? Theme.textSoft : Theme.muted)
                    font.weight: seg.selected ? Theme.semibold : Theme.regular
                    tabular: true
                }
                HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor; enabled: root.enabled }
                TapHandler {
                    enabled: root.enabled
                    onTapped: if (!seg.selected) { Theme.tone("select"); root.picked(seg.modelData.value) }
                }
            }
        }
    }
}
