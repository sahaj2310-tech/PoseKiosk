// AdmField - a single-line text input (numbers, dates, names) with a placeholder, an optional unit and an error
// state. `text` is the current input; edited() is emitted as the user types, accepted() on Enter.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property alias text: input.text
    property string placeholder: ""
    property string unit: ""
    property bool error: false
    property bool numeric: false
    property int maximumLength: 64
    readonly property alias input: input

    signal edited()
    signal accepted()

    implicitHeight: Adm.control
    implicitWidth: 360
    opacity: enabled ? 1 : 0.38

    Rectangle {
        anchors.fill: parent
        radius: Adm.radiusSm
        color: Adm.well
        border.width: input.activeFocus ? 3 : Adm.hairline
        border.color: root.error ? Adm.bad : input.activeFocus ? Theme.aqua : Theme.edge
        Behavior on border.color { ColorAnimation { duration: Theme.fast } }
    }
    TextInput {
        id: input
        anchors.left: parent.left
        anchors.right: unitText.visible ? unitText.left : parent.right
        anchors.leftMargin: Adm.gap
        anchors.rightMargin: Adm.gapSm
        anchors.verticalCenter: parent.verticalCenter
        color: Theme.text
        selectionColor: Theme.alpha(Theme.aqua, 0.45)
        selectedTextColor: Theme.text
        font.family: Theme.fontFamily
        font.pixelSize: Adm.body
        font.features: root.numeric ? Theme.tabular : ({})
        maximumLength: root.maximumLength
        clip: true
        selectByMouse: true
        activeFocusOnTab: true
        inputMethodHints: root.numeric ? Qt.ImhFormattedNumbersOnly : Qt.ImhNone
        onTextEdited: { root.edited(); if (typeof Admin !== "undefined") Admin.touch() }
        onAccepted: root.accepted()
    }
    AdmText {
        anchors.left: input.left
        anchors.verticalCenter: parent.verticalCenter
        visible: input.text.length === 0 && !input.inputMethodComposing
        role: "body"
        text: root.placeholder
        color: Adm.faint
    }
    AdmText {
        id: unitText
        visible: root.unit.length > 0
        anchors.right: parent.right
        anchors.rightMargin: Adm.gap
        anchors.verticalCenter: parent.verticalCenter
        role: "caption"
        text: root.unit
    }
    HoverHandler { cursorShape: Qt.IBeamCursor }
}
