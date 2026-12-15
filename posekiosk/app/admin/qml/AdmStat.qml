// AdmStat - one number that matters: a label, the value large in tabular figures with its unit, and a sub-line.
// `tone` tints the value (ok | warn | bad | neutral) - colour is never the only signal: the sub-line says why.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property string labelKey: ""
    property string label: ""
    property string value: "-"
    property string unit: ""
    property string sub: ""
    property string subKey: ""
    property var subArgs: undefined
    property string tone: "neutral"
    property string icon: ""
    property bool big: false
    /** Smaller figures for long values (ranges such as 1.50–3.50). */
    property bool compact: false
    /** No measurement yet ("-" or ""): a quiet dash instead of a number, without the unit. */
    readonly property bool empty: value === "-" || value === "" || value === "—"

    implicitHeight: col.implicitHeight
    implicitWidth: Math.max(260, col.implicitWidth)

    ColumnLayout {
        id: col
        width: root.width
        spacing: 6
        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            AdmIcon {
                visible: root.icon.length > 0
                name: root.icon
                size: 40
                color: Theme.muted
            }
            AdmText {
                role: "caption"
                text: root.label.length > 0 ? root.label : Adm.t(root.labelKey)
                Layout.fillWidth: true
            }
        }
        Row {
            spacing: 10
            AdmText {
                id: valueText
                role: root.big ? "hero" : (root.compact ? "heading" : "stat")
                tabular: true
                text: root.empty ? "—" : root.value
                color: root.empty ? Theme.alpha(Theme.muted, 0.6)
                                  : (root.tone === "neutral" ? Theme.text : Adm.tone(root.tone))
                Behavior on color { ColorAnimation { duration: Theme.normal } }
            }
            AdmText {
                anchors.baseline: valueText.baseline
                visible: root.unit.length > 0 && !root.empty
                role: "label"
                text: root.unit
                color: Theme.muted
            }
        }
        AdmText {
            visible: text.length > 0
            role: "caption"
            text: root.sub.length > 0 ? root.sub : Adm.t(root.subKey, root.subArgs)
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
    }
}
