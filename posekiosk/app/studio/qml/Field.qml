// Field - a labelled text input for the admin (single line, or several lines with `multiline`). The text is loaded
// with load() and every edit is reported through edited(text) (the document merges keystrokes into one undo step).
import QtQuick
import Posekiosk
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property string label: ""
    property string placeholder: ""
    property bool multiline: false
    /** Height of the text box when `multiline` (canvas units). */
    property real boxHeight: 210
    property bool invalid: false
    readonly property string text: multiline ? area.text : line.text

    signal edited(string text)

    // The inputs own their text (no binding to break): load() replaces it explicitly, edits go out through edited().
    function load(value) {
        if (multiline) {
            area.text = value
            area.cursorPosition = 0
        } else {
            line.text = value
            line.cursorPosition = 0  // show the beginning of a long text, not its end
        }
    }

    /** A multi-line box grows with its text up to twice `boxHeight`. */
    readonly property real _boxH: multiline ? Math.min(2 * boxHeight, Math.max(boxHeight, area.implicitHeight + 52)) : 116
    implicitHeight: labelText.height + 12 + _boxH

    Text {
        id: labelText
        text: root.label
        color: root.invalid ? Theme.amber : Theme.muted
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.pixelSize: A.Adm.caption
        font.weight: Theme.semibold
    }
    Rectangle {
        y: labelText.height + 12
        width: parent.width
        height: root._boxH
        radius: 30
        color: Theme.alpha(Theme.ink, 0.8)
        border.width: (line.activeFocus || area.activeFocus) ? 4 : Theme.hairline
        border.color: root.invalid ? Theme.amber : ((line.activeFocus || area.activeFocus) ? Theme.aqua : Theme.glassEdge)
        TextInput {
            id: line
            visible: !root.multiline
            anchors.fill: parent
            anchors.leftMargin: 34
            anchors.rightMargin: 34
            verticalAlignment: TextInput.AlignVCenter
            color: Theme.text
            selectionColor: Theme.alpha(Theme.aqua, 0.45)
            font.family: Theme.fontFamily
            font.pixelSize: 46
            clip: true
            selectByMouse: true
            onTextEdited: root.edited(text)
            Text {
                anchors.verticalCenter: parent.verticalCenter
                visible: line.text.length === 0 && !line.activeFocus
                text: root.placeholder
                color: Theme.alpha(Theme.muted, 0.6)
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.label
            }
        }
        Flickable {
            visible: root.multiline
            anchors.fill: parent
            anchors.margins: 26
            contentHeight: area.implicitHeight
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            TextEdit {
                id: area
                width: parent.width
                color: Theme.text
                selectionColor: Theme.alpha(Theme.aqua, 0.45)
                wrapMode: TextEdit.Wrap
                textFormat: TextEdit.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.body
                selectByMouse: true
                onTextChanged: if (activeFocus) root.edited(text)
            }
        }
    }
}
