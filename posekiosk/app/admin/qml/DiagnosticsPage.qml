// DiagnosticsPage - pose devices and their self-test reports (hello.pose), the engine and application logs, the
// camera's own description, a test recording with a clear privacy warning (engine command `record`), system facts,
// and "exit to desktop" (exit code 0: the supervisor stops the kiosk).
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.diag.title"
    subtitleKey: "admin.diag.subtitle"

    readonly property QtObject g: Admin.diag
    readonly property var rec: g.recording
    property bool includeFrames: false

    actions: [
        AdmButton { compact: true; icon: "refresh"; key: "admin.common.refresh"; kind: "ghost"; busy: page.g.logsBusy; onClicked: page.g.refresh() }
    ]

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 2 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ------------------------------------------------------------ test recording
        AdmCard {
            titleKey: "admin.diag.record"
            icon: "record"
            accent: page.rec.active ? Adm.bad : "transparent"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            trailing: [
                AdmBadge {
                    visible: page.rec.active === true
                    text: Adm.t("admin.diag.rec") + "  " + Adm.clock(page.rec.seconds || 0)
                    tone: "bad"
                    pulse: true
                }
            ]
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: warnCol.implicitHeight + 2 * Adm.gap
                radius: Adm.radiusSm
                color: Theme.alpha(Adm.warn, 0.08)
                border.width: Adm.hairline
                border.color: Theme.alpha(Adm.warn, 0.5)
                ColumnLayout {
                    id: warnCol
                    x: Adm.gap
                    y: Adm.gap
                    width: parent.width - 2 * Adm.gap
                    spacing: 8
                    RowLayout {
                        spacing: 12
                        AdmIcon { name: "shield"; size: 52; color: Adm.warn }
                        AdmText { role: "label"; key: "admin.diag.privacy_title"; color: Adm.warn }
                    }
                    AdmText {
                        role: "body"
                        key: "admin.diag.privacy_body"
                        color: Theme.textSoft
                        wrapMode: Text.WordWrap
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                }
            }
            ControlRow {
                labelKey: "admin.diag.frames"
                descKey: page.g.framesAllowed ? "admin.diag.frames_allowed" : "admin.diag.frames_blocked"
                AdmToggle {
                    enabled: page.g.framesAllowed && !page.rec.active
                    checked: page.includeFrames && page.g.framesAllowed
                    onToggled: (on) => page.includeFrames = on
                }
            }
            RowLayout {
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmButton {
                    visible: !page.rec.active
                    icon: "record"
                    key: "admin.diag.record_start"
                    kind: "danger"
                    busy: page.rec.busy === true
                    enabled: Admin.engine.connected
                    onClicked: page.host.ask({
                        "title": "admin.diag.record_q", "body": page.includeFrames ? "admin.diag.record_body_frames" : "admin.diag.record_body",
                        "confirm": "admin.diag.record_start", "tone": "danger", "icon": "shield", "confirmIcon": "record",
                        "onConfirm": function () { page.g.recordStart(page.includeFrames) }
                    })
                }
                AdmButton {
                    visible: page.rec.active === true
                    icon: "stop"
                    key: "admin.diag.record_stop"
                    kind: "primary"
                    busy: page.rec.busy === true
                    onClicked: page.g.recordStop()
                }
                AdmText {
                    role: "caption"
                    text: page.rec.active ? Adm.t("admin.diag.recording_to", { "path": page.rec.path || "" })
                        : (page.rec.lastPath ? Adm.t("admin.diag.recorded_to", { "path": page.rec.lastPath, "s": page.rec.lastSeconds || 0 })
                        : (page.rec.unsupported ? Adm.t("admin.diag.record_unsupported") + " " + (page.rec.error || "") : ""))
                    color: page.rec.unsupported ? Adm.warn : Theme.textSoft
                    wrapMode: Text.WrapAnywhere
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }

        // ------------------------------------------------------------ devices and self-tests
        AdmCard {
            titleKey: "admin.diag.devices"
            icon: "target"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            caption: page.g.pose.variant ? Adm.t("admin.diag.variant", { "v": page.g.pose.variant }) : ""
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                Repeater {
                    model: page.g.pose.devices || []
                    AdmBadge { required property var modelData; text: Adm.tk("admin.dash.dev." + modelData.stage, modelData.stage) + "  " + modelData.device; tone: "info"; icon: "target" }
                }
                Repeater {
                    model: page.g.pose.fused || []
                    AdmBadge { required property var modelData; text: Adm.t("admin.diag.fused") + " " + modelData.kind + " " + modelData.size + "  " + modelData.device; tone: "neutral"; dot: false }
                }
            }
            AdmText { role: "label"; key: "admin.diag.selftests"; Layout.topMargin: Adm.gapSm; visible: (page.g.pose.selftests || []).length > 0 }
            Repeater {
                model: page.g.pose.selftests || []
                RowLayout {
                    required property var modelData
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    AdmIcon { name: modelData.ok ? "check" : "warn"; size: 44; color: modelData.ok ? Adm.ok : Adm.bad }
                    AdmText { role: "body"; text: modelData.model; Layout.preferredWidth: 260 }
                    AdmText { role: "body"; text: modelData.device + (modelData.cache ? "  (" + Adm.t("admin.diag.cache") + ")" : ""); Layout.preferredWidth: 260 }
                    AdmText {
                        role: "caption"
                        tabular: true
                        text: modelData.error ? modelData.error : (modelData.maxErr !== null ? Adm.t("admin.diag.max_err", { "e": modelData.maxErr }) : "")
                        color: modelData.error ? Adm.bad : Theme.muted
                        Layout.fillWidth: true
                    }
                }
            }
            AdmText {
                visible: !page.g.pose.known
                role: "caption"
                key: "admin.diag.no_pose"
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }

        // ------------------------------------------------------------ engine log
        AdmCard {
            titleKey: "admin.diag.engine_log"
            icon: "diagnostics"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            LogList { Layout.fillWidth: true; lines: page.g.engineLog; emptyKey: "admin.diag.log_empty" }
        }

        // ------------------------------------------------------------ app log
        AdmCard {
            titleKey: "admin.diag.app_log"
            icon: "courses"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            LogList { Layout.fillWidth: true; lines: page.g.appLog; emptyKey: "admin.diag.log_empty" }
        }

        // ------------------------------------------------------------ camera describe()
        AdmCard {
            titleKey: "admin.diag.camera"
            icon: "camera"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            Repeater {
                model: page.g.camera
                KeyValue {
                    required property var modelData
                    label: modelData.labelKey ? Adm.t(modelData.labelKey) : modelData.key
                    value: modelData.valueKey ? Adm.t(modelData.valueKey) : modelData.value
                    tone: modelData.tone || "neutral"
                }
            }
            AdmText {
                visible: page.g.camera.length === 0
                role: "caption"
                key: "admin.diag.camera_none"
                Layout.fillWidth: true
            }
        }

        // ------------------------------------------------------------ system
        AdmCard {
            titleKey: "admin.diag.system"
            icon: "info"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            RowLayout {
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmButton { compact: true; icon: "swap"; key: "admin.diag.ping"; kind: "ghost"; busy: page.g.ping.busy === true; enabled: Admin.engine.connected; onClicked: page.g.pingEngine() }
                AdmText {
                    visible: page.g.ping.ms !== undefined
                    role: "label"
                    tabular: true
                    text: page.g.ping.ok ? Adm.t("admin.diag.ping_ms", { "ms": page.g.ping.ms }) : Adm.t("admin.diag.ping_failed")
                    color: page.g.ping.ok ? Adm.ok : Adm.bad
                }
            }
            Repeater {
                model: page.g.versions
                KeyValue {
                    required property var modelData
                    label: Adm.tk("admin.diag.sys." + modelData.key, modelData.key)
                    value: modelData.value
                }
            }
            KeyValue {
                labelKey: "admin.diag.store"
                value: page.g.store.state !== undefined
                       ? Adm.tk("admin.diag.store_state." + page.g.store.state, page.g.store.state) + " · "
                         + Adm.t("admin.diag.store_rows", { "n": page.g.store.written })
                       : "-"
                tone: page.g.store.lastError ? "warn" : (page.g.store.state === "locked" || page.g.store.state === "unavailable" ? "bad" : "neutral")
            }
            Repeater {
                model: page.g.paths
                ColumnLayout {
                    required property var modelData
                    spacing: 0
                    Layout.fillWidth: true
                    AdmText { role: "caption"; text: Adm.tk("admin.diag.path." + modelData.key, modelData.key) }
                    AdmText { role: "caption"; text: modelData.value; color: Theme.textSoft; wrapMode: Text.WrapAnywhere; elide: Text.ElideNone; Layout.fillWidth: true }
                }
            }
            Repeater {
                model: page.g.configIssues
                AdmText { required property string modelData; role: "caption"; text: modelData; color: Adm.warn; wrapMode: Text.WordWrap; elide: Text.ElideNone; Layout.fillWidth: true }
            }
        }

        // ------------------------------------------------------------ exit to desktop
        AdmCard {
            titleKey: "admin.diag.exit"
            icon: "power"
            accent: Theme.alpha(Adm.bad, 0.5)
            captionKey: "admin.diag.exit_caption"
            Layout.fillWidth: true
            Layout.columnSpan: page.wide ? 2 : 1
            Layout.alignment: Qt.AlignTop
            AdmButton {
                icon: "power"
                key: "admin.diag.exit_now"
                kind: "danger"
                onClicked: page.host.ask({
                    "title": "admin.diag.exit_q", "body": "admin.diag.exit_body", "confirm": "admin.diag.exit_now",
                    "tone": "danger", "icon": "power", "confirmIcon": "power", "holdMs": 1500,
                    "onConfirm": function () { Admin.exitToDesktop() }
                })
            }
        }
    }
}
