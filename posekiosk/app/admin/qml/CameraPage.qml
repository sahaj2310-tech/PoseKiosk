// CameraPage - camera status, modes and controls, and the guided calibration (UI_DESIGN 7 "Camera & calibration"):
// start -> "stand on the near marker, then walk to the far marker" with live sample counts -> apply (optionally with
// a measured lens height, field of view or the person's height) -> diagnostics in plain words, and a floor grid drawn
// through the camera model over the live picture to judge the fit by eye.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.cam.title"
    subtitleKey: "admin.cam.subtitle"

    readonly property QtObject cam: Admin.camera
    readonly property var wiz: cam.wizard
    readonly property var status: cam.status
    readonly property var model: cam.model
    property string lastStage: ""  // the wizard stage last seen (no binding: the handler below compares against it)
    Component.onCompleted: lastStage = wiz.stage || "idle"

    actions: [
        Row {
            spacing: Adm.gapSm
            AdmToggle {
                anchors.verticalCenter: parent.verticalCenter
                checked: page.cam.showGrid
                showState: false
                onToggled: (on) => page.cam.setShowGrid(on)
            }
            AdmText { anchors.verticalCenter: parent.verticalCenter; role: "label"; key: "admin.cam.show_grid" }
        }
    ]

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 2 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ============================================================ left: picture + wizard
        ColumnLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            Layout.preferredWidth: 3
            Layout.alignment: Qt.AlignTop

            AdmCard {
                // on the tower the wizard shows its own compact live view while it runs (no second picture here)
                visible: page.wide || !wizardCard.liveShown
                titleKey: "admin.cam.live"
                icon: "grid"
                captionKey: page.cam.showGrid ? "admin.cam.grid_caption" : ""
                Layout.fillWidth: true
                trailing: [
                    AdmBadge {
                        key: page.model.calibrated ? "admin.cam.calibrated" : "admin.cam.nominal"
                        tone: page.model.calibrated ? "ok" : "warn"
                    }
                ]
                AdmLiveView {
                    Layout.fillWidth: true
                    Layout.preferredHeight: width * imageH / imageW
                    showGrid: page.cam.showGrid
                    showZone: true
                    grid: page.cam.grid
                }
            }

            CalibrationWizard {
                id: wizardCard
                readonly property bool liveShown: ownLiveView && (stage === "collecting" || stage === "result")
                Layout.fillWidth: true
                host: page.host
                ownLiveView: !page.wide
            }
        }

        // bring the wizard into view when it needs the operator: the guidance while collecting, then the result
        Connections {
            target: page.cam
            function onWizardChanged() {
                const stage = page.wiz.stage || "idle"
                if (stage === page.lastStage)
                    return
                page.lastStage = stage
                if (stage === "collecting" || stage === "result" || stage === "failed")
                    revealLater.restart()
            }
        }
        Timer { id: revealLater; interval: 180; onTriggered: page.reveal(wizardCard) }

        // ============================================================ right: status, controls, modes
        ColumnLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            Layout.preferredWidth: 2
            Layout.alignment: Qt.AlignTop

            AdmCard {
                titleKey: "admin.cam.status"
                icon: "camera"
                Layout.fillWidth: true
                trailing: [
                    AdmBadge {
                        key: page.status.ok ? "admin.cam.ok" : "admin.cam.not_ok"
                        tone: page.status.ok ? "ok" : "bad"
                        visible: page.status.device !== undefined
                    }
                ]
                KeyValue { labelKey: "admin.cam.device"; value: page.status.device || "-" }
                KeyValue { labelKey: "admin.cam.mode"; value: page.status.mode ? Adm.modeText(page.status.mode) : "-" }
                KeyValue {
                    labelKey: "admin.cam.rate"
                    value: page.status.fps !== undefined ? Adm.num(page.status.fps, 1) + " fps" : "-"
                }
                KeyValue {
                    labelKey: "admin.cam.repeats"
                    value: page.status.repeats_ratio !== undefined ? Adm.num(page.status.repeats_ratio * 100, 1) + " %" : "-"
                    tone: page.status.repeats_ratio > 0.05 ? "warn" : "neutral"
                }
                KeyValue {
                    visible: (page.status.error || "").length > 0
                    labelKey: "admin.cam.error"
                    value: page.status.error || ""
                    tone: "bad"
                }
                RowLayout {
                    visible: page.cam.calibrationNote.length > 0
                    spacing: 12
                    Layout.fillWidth: true
                    AdmIcon { name: "warn"; size: 40; color: Adm.warn; Layout.alignment: Qt.AlignTop }
                    ColumnLayout {
                        spacing: 2
                        Layout.fillWidth: true
                        AdmText { role: "caption"; key: "admin.cam.calib_not_used"; color: Adm.warn; wrapMode: Text.WordWrap; elide: Text.ElideNone; Layout.fillWidth: true }
                        AdmText { role: "caption"; text: page.cam.calibrationNote; wrapMode: Text.WordWrap; elide: Text.ElideNone; Layout.fillWidth: true }
                    }
                }
                // device choice (auto = the best working camera)
                AdmText { visible: page.cam.devices.length > 0; role: "label"; key: "admin.cam.devices"; Layout.topMargin: Adm.gapSm }
                Repeater {
                    model: page.cam.devices.length > 0 ? ["auto"].concat(page.cam.devices) : []
                    Item {
                        id: devRow
                        required property string modelData
                        readonly property bool chosen: page.cam.device === modelData
                                                       || (modelData !== "auto" && page.cam.device !== "auto" && modelData.indexOf(page.cam.device) >= 0)
                        Layout.fillWidth: true
                        Layout.preferredHeight: 84
                        Rectangle {
                            anchors.fill: parent
                            radius: Adm.radiusSm
                            color: devRow.chosen ? Adm.rowSelected : (devHover.hovered ? Adm.rowHover : "transparent")
                        }
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: Adm.gapSm
                            anchors.rightMargin: Adm.gapSm
                            spacing: Adm.gapSm
                            Rectangle {
                                width: 30; height: 30; radius: 15
                                color: "transparent"
                                border.width: 4
                                border.color: devRow.chosen ? Theme.aqua : Theme.edge
                                Rectangle { anchors.centerIn: parent; width: 14; height: 14; radius: 7; color: Theme.aqua; visible: devRow.chosen }
                            }
                            AdmText {
                                role: "body"
                                text: devRow.modelData === "auto" ? Adm.t("admin.cam.device_auto") : devRow.modelData
                                Layout.fillWidth: true
                            }
                            AdmBadge {
                                visible: devRow.modelData === page.status.device
                                key: "admin.cam.mode_current"
                                tone: "ok"
                            }
                        }
                        HoverHandler { id: devHover; cursorShape: Qt.PointingHandCursor }
                        TapHandler { onTapped: if (!devRow.chosen) page.cam.chooseDevice(devRow.modelData) }
                    }
                }
            }

            AdmCard {
                titleKey: "admin.cam.controls"
                icon: "settings"
                Layout.fillWidth: true
                captionKey: "admin.cam.controls_caption"
                ControlRow {
                    labelKey: "admin.cam.rotation"
                    AdmSegmented {
                        compact: true
                        minSegment: 110
                        value: page.cam.rotation
                        options: [{ "value": 0, "text": "0°" }, { "value": 90, "text": "90°" },
                                  { "value": 180, "text": "180°" }, { "value": 270, "text": "270°" }]
                        onPicked: (v) => page.cam.setRotation(v)
                    }
                }
                ControlRow {
                    labelKey: "admin.cam.power_line"
                    AdmSegmented {
                        compact: true
                        minSegment: 110
                        value: page.cam.powerLine
                        options: [{ "value": 60, "text": "60 Hz" }, { "value": 50, "text": "50 Hz" },
                                  { "value": 0, "key": "admin.common.off" }]
                        onPicked: (v) => page.cam.setPowerLine(v)
                    }
                }
                ControlRow {
                    labelKey: "admin.cam.exposure"
                    AdmSegmented {
                        compact: true
                        minSegment: 130
                        value: page.cam.exposureLock
                        options: [{ "value": false, "key": "admin.cam.exposure_auto" },
                                  { "value": true, "key": "admin.cam.exposure_lock" }]
                        onPicked: (v) => page.cam.setExposureLock(v)
                    }
                }
                ControlRow {
                    // the saved setting (1 on, 0 off, -1 left to the camera); the camera's own value as the caption
                    labelKey: "admin.cam.backlight"
                    desc: page.cam.backlightCamera >= 0
                          ? Adm.t("admin.cam.backlight_now", { "value": page.cam.backlightCamera }) : ""
                    AdmSegmented {
                        compact: true
                        minSegment: 110
                        value: page.cam.backlight
                        options: [{ "value": 1, "key": "admin.common.on" }, { "value": 0, "key": "admin.common.off" },
                                  { "value": -1, "key": "admin.cam.backlight_driver" }]
                        onPicked: (v) => page.cam.setBacklightMode(v)
                    }
                }
                AdmText {
                    visible: page.cam.message.key !== undefined
                    role: "caption"
                    text: page.cam.message.key ? Adm.t(page.cam.message.key) + (page.cam.message.detail ? "  (" + page.cam.message.detail + ")" : "") : ""
                    color: Adm.tone(page.cam.message.tone)
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }

            AdmCard {
                titleKey: "admin.cam.modes"
                icon: "film"
                captionKey: "admin.cam.modes_caption"
                Layout.fillWidth: true
                Repeater {
                    model: page.cam.modes
                    Item {
                        id: modeRow
                        required property var modelData
                        Layout.fillWidth: true
                        Layout.preferredHeight: 88
                        Rectangle {
                            anchors.fill: parent
                            radius: Adm.radiusSm
                            color: modeRow.modelData.current ? Adm.rowSelected : (modeHover.hovered ? Adm.rowHover : "transparent")
                        }
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: Adm.gapSm
                            anchors.rightMargin: Adm.gapSm
                            spacing: Adm.gapSm
                            AdmText {
                                role: "body"
                                tabular: true
                                text: Adm.modeText(modeRow.modelData.label, true)
                                Layout.fillWidth: true
                            }
                            AdmBadge { visible: modeRow.modelData.current; key: "admin.cam.mode_current"; tone: "ok" }
                            AdmBadge { visible: modeRow.modelData.preferred && !modeRow.modelData.current; key: "admin.cam.mode_preferred"; tone: "info" }
                        }
                        HoverHandler { id: modeHover; cursorShape: Qt.PointingHandCursor }
                        TapHandler {
                            onTapped: page.host.ask({
                                "title": "admin.cam.mode_confirm", "titleArgs": { "mode": Adm.modeText(modeRow.modelData.label) },
                                "body": "admin.cam.mode_confirm_body", "confirm": "admin.cam.mode_use", "tone": "info",
                                "icon": "film", "confirmIcon": "check",
                                "onConfirm": function () { page.cam.chooseMode(modeRow.modelData.label) }
                            })
                        }
                    }
                }
                AdmText {
                    visible: page.cam.modes.length === 0
                    role: "caption"
                    key: "admin.cam.no_modes"
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }

            AdmCard {
                titleKey: "admin.cam.model"
                icon: "target"
                Layout.fillWidth: true
                GridLayout {
                    columns: 2
                    columnSpacing: Adm.gap
                    rowSpacing: Adm.gap
                    Layout.fillWidth: true
                    AdmStat { labelKey: "admin.cam.hfov"; value: Adm.num(page.model.hfovDeg, 1); unit: "°"; Layout.fillWidth: true }
                    AdmStat { labelKey: "admin.cam.pitch"; value: Adm.num(page.model.pitchDeg, 1); unit: "°"; Layout.fillWidth: true }
                    AdmStat { labelKey: "admin.cam.height"; value: Adm.num(page.model.heightM, 2); unit: "m"; Layout.fillWidth: true }
                    AdmStat {
                        labelKey: "admin.cam.image"
                        value: page.model.width ? page.model.width + "×" + page.model.height : "-"
                        Layout.fillWidth: true
                    }
                }
            }
        }
    }
}
