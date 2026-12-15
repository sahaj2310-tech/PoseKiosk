// Stepper - [-] value [+] for seconds and counts. Holding a button repeats; `step` per press; `finished()` when a
// press-and-hold gesture ends (one undo step per gesture). The value text uses tabular figures.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property string label: ""
    property real value: 0
    property real step: 1
    property real from: 0
    property real to: 100
    property int decimals: 0
    property string unit: ""
    property color accent: Theme.aqua
    property bool showLabel: true

    signal changed(real value)
    signal finished()

    implicitHeight: 104
    implicitWidth: (showLabel ? labelText.implicitWidth + 24 : 0) + 104 * 2 + valueBox.width + 16

    function _set(v) {
        const c = Math.max(from, Math.min(to, Math.round(v / step) * step))
        if (Math.abs(c - value) > 1e-9)
            root.changed(c)
    }

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.alpha(Theme.panel, 0.85)
        border.width: Theme.hairline
        border.color: Theme.glassEdge
    }
    Row {
        anchors.verticalCenter: parent.verticalCenter
        x: root.showLabel ? 32 : 0
        spacing: 8
        Text {
            id: labelText
            visible: root.showLabel
            anchors.verticalCenter: parent.verticalCenter
            text: root.label
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
            font.weight: Theme.semibold
            rightPadding: 8
        }
        ToolButton {
            anchors.verticalCenter: parent.verticalCenter
            width: 96
            height: 96
            icon: "minus"
            kind: "ghost"
            tooltip: (I18n.revision, I18n.t("studio.a11y.less", { "what": root.label }))
            autoRepeat: true
            enabled: root.value > root.from + 1e-9
            iconSize: 40
            onClicked: root._set(root.value - root.step)
            onReleased: root.finished()
        }
        Item {
            id: valueBox
            anchors.verticalCenter: parent.verticalCenter
            width: Math.max(150, valueText.implicitWidth + 24)
            height: 96
            Text {
                id: valueText
                anchors.centerIn: parent
                text: root.value.toFixed(root.decimals) + root.unit
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: 48
                font.weight: Theme.black
                font.features: Theme.tabular
            }
        }
        ToolButton {
            anchors.verticalCenter: parent.verticalCenter
            width: 96
            height: 96
            icon: "plus"
            kind: "ghost"
            tooltip: (I18n.revision, I18n.t("studio.a11y.more", { "what": root.label }))
            autoRepeat: true
            iconSize: 40
            enabled: root.value < root.to - 1e-9
            onClicked: root._set(root.value + root.step)
            onReleased: root.finished()
        }
    }
}
