// AdmToggle - an on/off switch (track + sliding knob) with the state written next to it, for mouse, touch and
// keyboard (Space / Enter). Emits toggled(on) with the requested state; the owner decides and sets `checked`.
import QtQuick
import Posekiosk

Item {
    id: root

    property bool checked: false
    property bool showState: true
    property color accent: Theme.aqua

    signal toggled(bool on)

    implicitWidth: track.width + (showState ? stateText.implicitWidth + Adm.gapSm : 0)
    implicitHeight: 64
    opacity: enabled ? 1 : 0.38
    activeFocusOnTab: enabled
    Accessible.role: Accessible.CheckBox
    Accessible.checked: checked

    Keys.onSpacePressed: root.toggled(!root.checked)
    Keys.onReturnPressed: root.toggled(!root.checked)

    Rectangle {
        id: track
        anchors.verticalCenter: parent.verticalCenter
        width: 124
        height: 64
        radius: height / 2
        color: root.checked ? Theme.alpha(root.accent, 0.85) : Theme.alpha(Theme.text, 0.10)
        border.width: Adm.hairline
        border.color: root.checked ? Theme.alpha(root.accent, 0.9) : Theme.edge
        Behavior on color { ColorAnimation { duration: Theme.normal } }

        Rectangle {
            id: knob
            width: 48
            height: 48
            radius: 24
            y: 8
            x: root.checked ? track.width - width - 8 : 8
            color: root.checked ? Theme.ink : Theme.text
            Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        }
        Rectangle {
            anchors.fill: parent
            anchors.margins: -7
            radius: height / 2
            color: "transparent"
            border.width: 3
            border.color: Theme.alpha(Theme.aqua, 0.8)
            visible: root.activeFocus
        }
    }
    AdmText {
        id: stateText
        visible: root.showState
        anchors.left: track.right
        anchors.leftMargin: Adm.gapSm
        anchors.verticalCenter: parent.verticalCenter
        role: "caption"
        color: root.checked ? Theme.text : Theme.muted
        key: root.checked ? "admin.common.on" : "admin.common.off"
    }

    HoverHandler { cursorShape: Qt.PointingHandCursor; enabled: root.enabled }
    TapHandler {
        enabled: root.enabled
        onTapped: {
            Theme.tone("select")
            root.toggled(!root.checked)
        }
    }
}
