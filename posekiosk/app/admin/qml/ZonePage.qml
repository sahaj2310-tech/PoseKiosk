// ZonePage - the play zone (UI_DESIGN 7): drag the floor rectangle on a top-down map while watching everyone in
// view as a dot, start from the one- or two-player preset, check the outline on the live picture, apply (saved to
// the configuration, sent to the engine with set_zone, shown on the visitor screens at once).
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.zone.title"
    subtitleKey: "admin.zone.subtitle"

    readonly property QtObject zone: Admin.zone
    readonly property var draft: zone.draft

    actions: [
        AdmButton { compact: true; key: "admin.zone.revert"; icon: "refresh"; kind: "ghost"; enabled: page.zone.dirty; onClicked: page.zone.revert() },
        AdmButton {
            compact: true
            key: "admin.zone.apply"
            icon: "check"
            kind: "primary"
            enabled: page.zone.dirty && page.zone.issues.length === 0
            busy: page.zone.applying
            onClicked: page.zone.apply()
        }
    ]

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 2 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        AdmCard {
            titleKey: "admin.zone.map"
            icon: "zone"
            captionKey: "admin.zone.map_caption"
            Layout.fillWidth: true
            Layout.preferredWidth: 3
            Layout.rowSpan: page.wide ? 2 : 1
            Layout.alignment: Qt.AlignTop
            ZoneMapEditor {
                Layout.fillWidth: true
                Layout.preferredHeight: page.wide ? 1380 : width * 1.05
                draft: page.draft
                saved: page.zone.saved
                people: page.zone.people
                hfovDeg: page.zone.hfovDeg
            }
            RowLayout {
                spacing: Adm.gap
                Layout.fillWidth: true
                Legend { tint: Theme.aqua; filled: true; key: "admin.zone.legend_player" }
                Legend { tint: Theme.muted; filled: false; key: "admin.zone.legend_person" }
                Legend { tint: Theme.aqua; ring: true; key: "admin.zone.legend_inside" }
                Item { Layout.fillWidth: true }
            }
        }

        ColumnLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            Layout.preferredWidth: 2
            Layout.alignment: Qt.AlignTop

            AdmCard {
                titleKey: "admin.zone.presets"
                icon: "persons"
                Layout.fillWidth: true
                GridLayout {
                    columns: 2
                    columnSpacing: Adm.gapSm
                    rowSpacing: Adm.gapSm
                    Layout.fillWidth: true
                    PresetTile {
                        icon: "person"; titleKey: "admin.zone.preset_one"; subKey: "admin.zone.preset_one_sub"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        onChosen: page.zone.preset("one")
                    }
                    PresetTile {
                        icon: "persons"; titleKey: "admin.zone.preset_two"; subKey: "admin.zone.preset_two_sub"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        onChosen: page.zone.preset("two")
                    }
                }
            }

            AdmCard {
                titleKey: "admin.zone.numbers"
                icon: "ruler"
                Layout.fillWidth: true
                GridLayout {
                    columns: 2
                    columnSpacing: Adm.gap
                    rowSpacing: Adm.gap
                    Layout.fillWidth: true
                    AdmStat { labelKey: "admin.zone.width"; value: Adm.num(page.draft.width, 2); unit: "m"; Layout.fillWidth: true }
                    AdmStat { labelKey: "admin.zone.depth"; value: Adm.num(page.draft.depth, 2); unit: "m"; Layout.fillWidth: true }
                    AdmStat {
                        labelKey: "admin.zone.distance"
                        compact: true
                        value: Adm.num(page.draft.dMin, 2) + "–" + Adm.num(page.draft.dMax, 2)
                        unit: "m"
                        Layout.fillWidth: true
                    }
                    AdmStat {
                        labelKey: "admin.zone.lateral"
                        compact: true
                        value: Adm.num(page.draft.xMax, 2) + " / " + Adm.num(-page.draft.xMin, 2)
                        unit: "m"
                        subKey: "admin.zone.lateral_note"
                        Layout.fillWidth: true
                    }
                }
                Repeater {
                    model: page.zone.issues
                    AdmBadge { required property string modelData; key: "admin.zone.issue." + modelData; tone: "bad"; icon: "warn" }
                }
                Repeater {
                    model: page.zone.warnings
                    RowLayout {
                        required property string modelData
                        spacing: 12
                        Layout.fillWidth: true
                        AdmIcon { name: "warn"; size: 40; color: Adm.warn; Layout.alignment: Qt.AlignTop }
                        AdmText {
                            role: "caption"
                            text: Adm.t("admin.zone.warn." + parent.modelData)
                            color: Adm.warn
                            wrapMode: Text.WordWrap
                            elide: Text.ElideNone
                            Layout.fillWidth: true
                        }
                    }
                }
                AdmBadge {
                    visible: page.zone.dirty
                    key: "admin.zone.unsaved"
                    tone: "warn"
                }
            }

            AdmCard {
                titleKey: "admin.zone.on_camera"
                icon: "grid"
                captionKey: "admin.zone.on_camera_caption"
                Layout.fillWidth: true
                AdmLiveView {
                    Layout.fillWidth: true
                    Layout.preferredHeight: width * imageH / imageW
                    showZone: true
                    showGrid: false
                    grid: Admin.camera.grid
                }
            }
        }
    }
}
