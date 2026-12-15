// ControlRow - a labelled control line: the label (and an optional description) on the left, the control on the
// right; when the room beside the control is too narrow for the label, the control wraps under the text.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property string labelKey: ""
    property string label: ""
    property string descKey: ""
    property string desc: ""
    default property alias control: slot.data
    /** Room for the text beside the control. */
    readonly property real room: width - slot.childrenRect.width - Adm.gap
    // decided from the label's one-line width only (never from the wrapped text), so there is no binding loop
    readonly property bool stacked: room < Math.max(360, Math.min(labelText.implicitWidth, width * 0.5))

    Layout.fillWidth: true
    implicitHeight: stacked ? textCol.implicitHeight + Adm.gapSm + slot.childrenRect.height
                            : Math.max(textCol.implicitHeight, slot.childrenRect.height)

    ColumnLayout {
        id: textCol
        width: root.stacked ? root.width : Math.max(0, root.room)
        y: root.stacked ? 0 : (root.height - height) / 2
        spacing: 4
        AdmText {
            id: labelText
            role: "label"
            text: root.label.length > 0 ? root.label : Adm.t(root.labelKey)
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        AdmText {
            visible: text.length > 0
            role: "caption"
            text: root.desc.length > 0 ? root.desc : Adm.t(root.descKey)
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
    }
    Item {
        id: slot
        x: root.stacked ? 0 : root.width - childrenRect.width
        y: root.stacked ? textCol.height + Adm.gapSm : (root.height - childrenRect.height) / 2
        width: childrenRect.width
        height: childrenRect.height
    }
}
