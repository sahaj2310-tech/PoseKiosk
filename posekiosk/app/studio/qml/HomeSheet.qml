// HomeSheet - start here: a new exercise from a template, or open one from the library (built-in exercises open as a
// draft of the user's own version; duplicate makes an unsaved copy under a new id).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Sheet {
    id: root

    signal picked(var action)
    /** The earlier versions of a library exercise (the versions sheet). */
    signal historyRequested(string exerciseId)

    title: (I18n.revision, I18n.t("studio.home.title"))
    frame: tall ? band() : Qt.rect(40, 180, width - 80, height - 240)
    // Nothing open yet: closing the start sheet means leaving the studio, so it says so (and always can).
    canClose: true
    closeText: Studio.hasDocument ? "" : t("studio.home.back_to_admin")
    closeIcon: Studio.hasDocument ? "close" : "back"

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function pick(v) { return (I18n.revision, I18n.pick(v)) }

    onOpenChanged: if (open) Studio.refreshLibrary()
    Component.onCompleted: if (open) Studio.refreshLibrary()  // (created open: StudioRoot loads sheets on demand)

    Column {
        id: col
        width: parent.width
        height: parent.height
        spacing: 26

        Text {
            text: root.t("studio.home.new")
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.body
            font.weight: Theme.semibold
        }
        Flow {
            id: templates
            width: parent.width
            spacing: 24
            Repeater {
                model: Studio.templateIds
                Item {
                    id: tpl
                    required property string modelData
                    width: root.width > root.height ? (templates.width - 48) / 3 : templates.width
                    height: root.width > root.height ? 300 : 190
                    Halo { anchors.fill: parent; radius: 40; color: Theme.aqua; strength: tplArea.containsMouse ? 0.8 : 0; spread: 24 }
                    Rectangle {
                        anchors.fill: parent
                        radius: 40
                        color: tplArea.containsMouse ? Theme.alpha(Theme.aqua, 0.10) : Theme.alpha(Theme.panel, 0.9)
                        border.width: Theme.hairline
                        border.color: tplArea.containsMouse ? Theme.aqua : Theme.glassEdge
                    }
                    Row {
                        anchors.verticalCenter: parent.verticalCenter
                        x: 40
                        spacing: 34
                        Rectangle {
                            anchors.verticalCenter: parent.verticalCenter
                            width: 110
                            height: 110
                            radius: 55
                            color: Theme.alpha(Theme.aqua, 0.14)
                            SIcon {
                                anchors.centerIn: parent
                                name: tpl.modelData === "hold" ? "pause" : tpl.modelData === "sides" ? "mirror" : "return"
                                size: 64
                                color: Theme.aqua
                            }
                        }
                        Column {
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 8
                            Text {
                                text: root.t("studio.home.template." + tpl.modelData)
                                color: Theme.text
                                textFormat: Text.PlainText
                                font.family: Theme.fontFamily
                                font.pixelSize: A.Adm.heading
                                font.weight: Theme.black
                            }
                            Text {
                                text: root.t("studio.home.template." + tpl.modelData + "_sub")
                                color: Theme.muted
                                textFormat: Text.PlainText
                                font.family: Theme.fontFamily
                                font.pixelSize: 38
                            }
                        }
                    }
                    MouseArea {
                        id: tplArea
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: root.picked(() => Studio.newExercise(tpl.modelData))
                    }
                }
            }
        }

        Item { width: 1; height: 10 }
        Text {
            text: root.t("studio.home.open")
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.body
            font.weight: Theme.semibold
        }
        Text {
            visible: Studio.libraryLoading || Studio.library.length === 0
            text: root.t(Studio.libraryLoading ? "studio.home.loading" : "studio.home.empty")
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
        }
        ListView {
            id: list
            width: parent.width
            height: col.height - y
            clip: true
            spacing: 14
            boundsBehavior: Flickable.StopAtBounds
            model: Studio.library
            delegate: Item {
                id: entry
                required property var modelData
                width: list.width
                height: 156
                Rectangle {
                    anchors.fill: parent
                    radius: 36
                    color: rowArea.containsMouse ? Theme.alpha(Theme.aqua, 0.07) : Theme.alpha(Theme.panel, 0.7)
                    border.width: Theme.hairline
                    border.color: rowArea.containsMouse ? Theme.alpha(Theme.aqua, 0.6) : Theme.glassEdge
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    enabled: entry.modelData.ok
                    onClicked: root.picked(() => Studio.openExercise(entry.modelData.id))
                }
                // The exercise's most telling key pose.
                MannequinItem {
                    id: thumb
                    x: 12
                    y: 6
                    width: 128
                    height: parent.height - 12
                    drawStyle: "thumbnail"
                    mirrored: true
                    showFloor: false
                    accent: entry.modelData.custom ? Theme.violet : Theme.aqua
                    zoom: 0.92
                    pitch: 6
                    Component.onCompleted: if (entry.modelData.thumb && entry.modelData.thumb.length === 96) setPoseSpec(entry.modelData.thumb)
                }
                Column {
                    x: 160
                    width: parent.width - x - dupBtn.width - (histBtn.visible ? histBtn.width + 16 : 0) - 40
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 4
                    Text {
                        width: parent.width
                        text: root.pick(entry.modelData.name)
                        color: entry.modelData.ok ? Theme.text : Theme.muted
                        textFormat: Text.PlainText
                        // a long name on the narrow tower sheet gets smaller before it is cut
                        fontSizeMode: Text.HorizontalFit
                        minimumPixelSize: 34
                        elide: Text.ElideRight
                        font.family: Theme.fontFamily
                        font.pixelSize: 48
                        font.weight: Theme.semibold
                    }
                    Row {
                        spacing: 14
                        Rectangle {
                            anchors.verticalCenter: parent.verticalCenter
                            width: badgeText.implicitWidth + 28
                            height: 54
                            radius: 27
                            color: Theme.alpha(entry.modelData.custom ? Theme.violet : Theme.muted, 0.14)
                            border.width: Theme.hairline
                            border.color: Theme.alpha(entry.modelData.custom ? Theme.violet : Theme.muted, 0.6)
                            Text {
                                id: badgeText
                                anchors.centerIn: parent
                                text: root.t(entry.modelData.custom ? "studio.home.custom" : "studio.home.builtin")
                                color: entry.modelData.custom ? Theme.violet : Theme.muted
                                textFormat: Text.PlainText
                                font.family: Theme.fontFamily
                                font.pixelSize: A.Adm.caption
                                font.weight: Theme.semibold
                            }
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            width: Math.max(0, entry.width - 160 - dupBtn.width - (histBtn.visible ? histBtn.width + 16 : 0) - 40
                                                - badgeText.implicitWidth - 42)
                            text: entry.modelData.ok
                                  ? root.t("studio.category." + entry.modelData.category) + " · " + root.t("studio.home.poses", { "n": entry.modelData.keyframes })
                                    + (entry.modelData.versions > 0 ? " · " + root.t("studio.home.versions", { "n": entry.modelData.versions }) : "")
                                  : entry.modelData.problem
                            color: entry.modelData.ok ? Theme.muted : Theme.amber
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.caption
                        }
                    }
                }
                // Earlier versions (kept saves of the administrator's own file).
                ToolButton {
                    id: histBtn
                    anchors.right: dupBtn.left
                    anchors.rightMargin: 16
                    anchors.verticalCenter: parent.verticalCenter
                    visible: entry.modelData.custom && entry.modelData.versions > 0
                    icon: "history"
                    kind: "ghost"
                    textSize: 36
                    text: root.t("studio.home.history")
                    onClicked: root.historyRequested(entry.modelData.id)
                }
                ToolButton {
                    id: dupBtn
                    anchors.right: parent.right
                    anchors.rightMargin: 16
                    anchors.verticalCenter: parent.verticalCenter
                    icon: "copy"
                    kind: "ghost"
                    textSize: 36
                    text: root.t("studio.home.duplicate")
                    enabled: entry.modelData.ok
                    onClicked: root.picked(() => Studio.duplicateExercise(entry.modelData.id))
                }
            }
        }
    }
}
