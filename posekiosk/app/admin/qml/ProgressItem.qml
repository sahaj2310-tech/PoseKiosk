// ProgressItem - one progress figure of the calibration: label, value text, a bar, and a check once it is enough.
import QtQuick
import QtQuick.Layouts
import Posekiosk

ColumnLayout {
    id: root

    property string labelKey: ""
    property string valueText: ""
    property real fraction: 0
    property bool done: false

    spacing: 10

    RowLayout {
        spacing: 12
        Layout.fillWidth: true
        AdmText { role: "caption"; key: root.labelKey; Layout.fillWidth: true }
        AdmIcon { visible: root.done; name: "check"; size: 40; weight: 3.4; color: Adm.ok }
    }
    AdmText { role: "label"; tabular: true; text: root.valueText; color: root.done ? Adm.ok : Theme.text }
    AdmMeter {
        Layout.fillWidth: true
        fraction: root.fraction
        targetAt: 1.0
        tone: root.done ? "ok" : "info"
    }
}
