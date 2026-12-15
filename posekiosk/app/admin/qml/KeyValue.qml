// KeyValue - one "label: value" line of a status card (label muted on the left, value right-aligned). A value too
// long for the line (a camera mode list, a path) wraps onto more lines instead of being cut short.
import QtQuick
import QtQuick.Layouts
import Posekiosk

RowLayout {
    id: root

    property string labelKey: ""
    property string label: ""
    property string value: ""
    property string tone: "neutral"

    spacing: Adm.gap
    Layout.fillWidth: true

    AdmText {
        role: "caption"
        text: root.label.length > 0 ? root.label : Adm.t(root.labelKey)
        Layout.preferredWidth: implicitWidth
        Layout.alignment: Qt.AlignTop
    }
    AdmText {
        role: "body"
        text: root.value
        color: root.tone === "neutral" ? Theme.text : Adm.tone(root.tone)
        horizontalAlignment: Text.AlignRight
        tabular: true
        wrapMode: Text.Wrap
        elide: Text.ElideNone
        Layout.fillWidth: true
    }
}
