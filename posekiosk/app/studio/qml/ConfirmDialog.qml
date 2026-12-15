// ConfirmDialog - "you have unsaved changes": ask(action) runs `action` only after the author agrees to discard them.
// ask(action, message, confirmText, body) asks something else the same way (restore an older version, ...).
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property bool open: false
    property var _action: null
    property string _message: ""
    property string _confirm: ""
    property string _body: ""

    function ask(action, message, confirmText, body) {
        _action = action
        _message = message || ""
        _confirm = confirmText || ""
        _body = body || ""
        open = true
    }

    visible: opacity > 0.01
    opacity: open ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: Theme.fast } }

    Rectangle {
        anchors.fill: parent
        color: Theme.scrim
        MouseArea { anchors.fill: parent; onClicked: root.open = false }
    }
    Panel {
        width: Math.min(1100, root.width - 120)
        height: col.implicitHeight + 2 * padding
        anchors.centerIn: parent
        padding: 56
        accent: Theme.amber
        accentStrength: 0.5
        MouseArea { anchors.fill: parent; anchors.margins: -56 }
        Column {
            id: col
            width: parent.width
            spacing: 44
            Row {
                spacing: 24
                SIcon { name: "warning"; size: 72; color: Theme.amber }
                Column {
                    width: col.width - 100
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 16
                    Text {
                        width: parent.width
                        text: root._message.length > 0 ? root._message : (I18n.revision, I18n.t("studio.confirm.discard"))
                        color: Theme.text
                        wrapMode: Text.WordWrap
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: 50
                        font.weight: Theme.semibold
                    }
                    Text {
                        width: parent.width
                        visible: root._body.length > 0
                        text: root._body
                        color: Theme.textSoft
                        wrapMode: Text.WordWrap
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: 38
                    }
                }
            }
            Row {
                anchors.right: parent.right
                spacing: 20
                ToolButton {
                    kind: "ghost"
                    textSize: 42
                    text: (I18n.revision, I18n.t("studio.confirm.cancel"))
                    onClicked: root.open = false
                }
                ToolButton {
                    kind: "solid"
                    accent: Theme.amber
                    textSize: 42
                    text: root._confirm.length > 0 ? root._confirm : (I18n.revision, I18n.t("studio.confirm.discard_yes"))
                    onClicked: {
                        const a = root._action
                        root.open = false
                        root._action = null
                        if (a)
                            a()
                    }
                }
            }
        }
    }
}
