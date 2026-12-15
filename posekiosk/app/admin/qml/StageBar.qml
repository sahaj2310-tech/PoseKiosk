// StageBar - where one frame's time goes: a stacked bar of the engine's per-stage median milliseconds with a
// legend (stage name and ms). Stages come from the status message (`ms`), in pipeline order.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property var stages: []
    readonly property real total: {
        let s = 0
        for (let i = 0; i < stages.length; i++)
            s += Math.max(0, Number(stages[i].ms) || 0)
        return s
    }
    readonly property var colors: Adm.stageColors

    implicitHeight: col.implicitHeight

    ColumnLayout {
        id: col
        width: root.width
        spacing: Adm.gapSm
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            Rectangle { anchors.fill: parent; radius: 20; color: Theme.alpha(Theme.text, 0.06) }
            Row {
                anchors.fill: parent
                Repeater {
                    model: root.stages
                    Rectangle {
                        required property var modelData
                        required property int index
                        width: root.total > 0 ? root.width * Math.max(0, modelData.ms) / root.total : 0
                        height: 40
                        color: root.colors[index % root.colors.length]
                        opacity: 0.85
                        radius: index === 0 || index === root.stages.length - 1 ? 20 : 0
                        Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
                    }
                }
            }
        }
        Flow {
            Layout.fillWidth: true
            spacing: Adm.gap
            Repeater {
                model: root.stages
                Row {
                    required property var modelData
                    required property int index
                    spacing: 10
                    Rectangle {
                        anchors.verticalCenter: parent.verticalCenter
                        width: 22; height: 22; radius: 6
                        color: root.colors[index % root.colors.length]
                    }
                    AdmText {
                        anchors.verticalCenter: parent.verticalCenter
                        role: "caption"
                        tabular: true
                        text: (I18n.has("admin.stage." + modelData.name) ? Adm.t("admin.stage." + modelData.name) : modelData.name)
                              + "  " + Adm.num(modelData.ms, 1) + " ms"
                        color: Theme.textSoft
                    }
                }
            }
        }
    }
}
