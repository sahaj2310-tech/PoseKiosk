// SurveyBars - distribution of the 1..5 satisfaction answers as five horizontal bars with counts.
import QtQuick
import QtQuick.Layouts
import Posekiosk

ColumnLayout {
    id: root

    property var distribution: ({})
    readonly property int most: {
        let m = 1
        for (let s = 1; s <= 5; s++)
            m = Math.max(m, Number(distribution[String(s)] || 0))
        return m
    }

    spacing: 8

    AdmText { role: "caption"; key: "admin.data.survey_bars" }
    Repeater {
        model: [5, 4, 3, 2, 1]
        RowLayout {
            required property int modelData
            readonly property int n: Number(root.distribution[String(modelData)] || 0)
            spacing: Adm.gapSm
            Layout.fillWidth: true
            AdmText { role: "caption"; tabular: true; text: String(modelData); Layout.preferredWidth: 30 }
            Item {
                Layout.fillWidth: true
                Layout.preferredHeight: 26
                Rectangle { anchors.fill: parent; radius: 13; color: Theme.alpha(Theme.text, 0.06) }
                Rectangle {
                    width: Math.max(n > 0 ? 26 : 0, parent.width * n / root.most)
                    height: parent.height
                    radius: 13
                    color: Theme.alpha(modelData >= 4 ? Theme.aqua : (modelData === 3 ? Theme.amber : Theme.coral), 0.8)
                }
            }
            AdmText { role: "caption"; tabular: true; text: String(n); Layout.preferredWidth: 70; horizontalAlignment: Text.AlignRight }
        }
    }
}
