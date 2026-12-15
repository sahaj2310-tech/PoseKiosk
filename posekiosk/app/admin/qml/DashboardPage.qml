// DashboardPage - the kiosk at a glance (UI_DESIGN 7): live picture with every skeleton, kiosk operation, engine
// health against the deck targets (15 FPS, 100 ms), per-stage timing, people in view / zone / playing, today's
// visits from the data store, and the tail of the health log.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.dash.title"
    subtitleKey: Admin.engine.connected ? "admin.dash.subtitle" : "admin.dash.subtitle_off"

    readonly property QtObject dash: Admin.dash
    readonly property var st: dash.status
    readonly property var today: dash.today
    function has(name) { return today[name] !== undefined && today[name] !== null }
    readonly property bool fresh: dash.statusAge >= 0 && dash.statusAge < 4
    // models.processor_report: the processors of the engine's status in words (empty until a status arrives)
    readonly property var proc: st.processors ? st.processors
        : ({ "state": "", "stateKey": "", "detailKey": "", "tone": "neutral", "args": {}, "stages": [], "reasons": [] })
    readonly property int peopleInView: dash.people.known ? dash.people.inView : Kiosk.people.length

    function fpsTone(v) { return v >= 15 ? "ok" : (v >= 10 ? "warn" : "bad") }
    // processing time of one frame (p95): within one frame at 15 fps is good (the KPI "response latency" is end to end,
    // on the Data page, with its own target)
    function latTone(v) { return v <= 0 ? "neutral" : (v <= 66 ? "ok" : (v <= 100 ? "warn" : "bad")) }

    actions: [
        AdmButton { compact: true; icon: "refresh"; key: "admin.common.refresh"; kind: "ghost"; busy: page.dash.todayBusy; onClicked: page.dash.refresh() }
    ]

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 3 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ------------------------------------------------------------ live picture
        AdmCard {
            titleKey: "admin.dash.live"
            icon: "eye"
            Layout.columnSpan: page.wide ? 2 : 1
            Layout.rowSpan: page.wide ? 2 : 1
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredWidth: 2
            trailing: [
                AdmBadge { key: "admin.dash.live_badge"; tone: page.fresh ? "ok" : "bad"; pulse: page.fresh },
                AdmBadge { text: Adm.t("admin.dash.people_n", { "n": page.peopleInView }); icon: "persons"; tone: "info" }
            ]
            AdmLiveView {
                Layout.fillWidth: true
                Layout.preferredHeight: width * imageH / imageW
                showZone: true
                grid: Admin.camera.grid
            }
            AdmText {
                role: "caption"
                text: page.st.camera ? (page.st.camera.device + "  ·  " + Adm.modeText(page.st.camera.mode)) : ""
                Layout.fillWidth: true
            }
        }

        // ------------------------------------------------------------ kiosk operation
        AdmCard {
            titleKey: "admin.dash.kiosk"
            icon: "power"
            accent: Admin.kioskMode || Admin.previewWindow ? "transparent" : Adm.warn
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            AdmText {
                role: "label"
                text: Adm.t(Admin.previewWindow ? "admin.dash.window_preview" : (Admin.kioskMode ? "admin.dash.window_kiosk" : "admin.dash.window_normal"))
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
            AdmText {
                role: "caption"
                key: "admin.dash.paused_note"
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
            Item { Layout.preferredHeight: Adm.gapSm }
            AdmButton {
                key: "admin.dash.start_kiosk"
                icon: "play"
                kind: "primary"
                Layout.fillWidth: true
                onClicked: Admin.startKiosk()
            }
            AdmButton {
                visible: !Admin.previewWindow && Admin.kioskMode
                key: "admin.dash.stop_kiosk"
                icon: "stop"
                kind: "secondary"
                accent: Adm.warn
                Layout.fillWidth: true
                onClicked: Admin.setKioskMode(false)
            }
        }

        // ------------------------------------------------------------ engine health
        AdmCard {
            titleKey: "admin.dash.engine"
            icon: "diagnostics"
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            trailing: [
                AdmBadge {
                    key: Admin.engine.connected ? (Admin.engine.simulated ? "admin.dash.sim" : "admin.dash.connected") : "admin.dash.offline"
                    tone: Admin.engine.connected ? (Admin.engine.simulated ? "info" : "ok") : "bad"
                }
            ]
            GridLayout {
                columns: 2
                columnSpacing: Adm.gap
                rowSpacing: Adm.gap
                Layout.fillWidth: true
                AdmStat {
                    labelKey: "admin.dash.fps"
                    value: page.fresh ? Adm.num(page.st.fpsPipeline, 1) : "-"
                    unit: "fps"
                    tone: page.fresh ? page.fpsTone(page.st.fpsPipeline) : "neutral"
                    subKey: "admin.dash.fps_target"
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.dash.latency"
                    value: page.fresh && page.st.msP95 > 0 ? Adm.num(page.st.msP95, 0) : "-"
                    unit: "ms"
                    tone: page.fresh ? page.latTone(page.st.msP95) : "neutral"
                    subKey: "admin.dash.latency_target"
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.dash.camera_fps"
                    value: page.fresh ? Adm.num(page.st.fpsCamera, 1) : "-"
                    unit: "fps"
                    sub: page.fresh ? Adm.t("admin.dash.dropped", { "n": page.st.dropped }) : ""
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.dash.memory"
                    value: page.fresh && page.st.memoryMb > 0 ? Adm.num(page.st.memoryMb, 0) : "-"
                    unit: "MB"
                    Layout.fillWidth: true
                    Layout.alignment: Qt.AlignTop  // its neighbour has a sub-line; keep the labels on one line
                }
            }
            // processors: which device runs each stage and the NPU's state, in words (status devices + npu)
            ColumnLayout {
                visible: page.fresh && (page.proc.stages.length > 0 || page.proc.reasons.length > 0)
                spacing: 8
                Layout.fillWidth: true
                Layout.topMargin: Adm.gapSm
                RowLayout {
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    AdmText {
                        role: "label"
                        key: "admin.dash.npu.title"
                        wrapMode: Text.WordWrap  // beside the badge in a narrow card (landscape): two lines, not "..."
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                    AdmBadge {
                        visible: page.proc.stateKey.length > 0
                        key: page.proc.stateKey
                        tone: page.proc.tone
                        Layout.alignment: Qt.AlignTop
                    }
                }
                AdmText {
                    visible: page.proc.detailKey.length > 0
                    role: "caption"
                    text: page.proc.detailKey.length > 0 ? Adm.t(page.proc.detailKey, page.proc.args) : ""
                    color: page.proc.tone === "warn" ? Adm.warn : Theme.textSoft
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
                Repeater {
                    model: page.proc.stages
                    KeyValue {
                        required property var modelData
                        label: Adm.tk("admin.dash.dev." + modelData.stage, modelData.stage)
                        value: modelData.device
                        tone: modelData.device === "CPU" ? "warn" : "neutral"
                    }
                }
                Repeater {
                    model: page.proc.reasons
                    RowLayout {
                        required property var modelData
                        spacing: 12
                        Layout.fillWidth: true
                        AdmIcon { name: "warn"; size: 36; color: Adm.warn; Layout.alignment: Qt.AlignTop }
                        AdmText {
                            role: "caption"
                            text: modelData.key ? Adm.t(modelData.key, modelData.args) : modelData.text
                            color: Adm.warn
                            wrapMode: Text.WordWrap
                            elide: Text.ElideNone
                            Layout.fillWidth: true
                        }
                    }
                }
            }
            AdmText {
                visible: !page.fresh
                role: "caption"
                key: Admin.engine.connected ? "admin.dash.no_status" : "admin.dash.engine_off_note"
                color: Adm.warn
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }

        // ------------------------------------------------------------ timing
        AdmCard {
            titleKey: "admin.dash.timing"
            icon: "clock"
            Layout.fillWidth: true
            Layout.columnSpan: page.wide ? 2 : 1
            Layout.preferredWidth: 2
            Layout.alignment: Qt.AlignTop
            captionKey: "admin.dash.timing_caption"
            captionArgs: ({ "ms": Adm.num(page.st.msTotal, 1) })
            StageBar {
                Layout.fillWidth: true
                stages: page.dash.stages
            }
            AdmText {
                visible: page.dash.stageParts.length > 0
                role: "caption"
                text: page.dash.stageParts.length > 0 ? Adm.t("admin.dash.timing_parts", { "parts": page.dash.stageParts.map(
                          p => Adm.tk("admin.stage." + p.name, p.name) + " " + Adm.num(p.ms, 1) + " ms").join(" · ") }) : ""
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
            GridLayout {
                columns: page.wide ? 2 : 1
                columnSpacing: Adm.pad
                rowSpacing: Adm.gap
                Layout.fillWidth: true
                Layout.topMargin: Adm.gapSm
                ColumnLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    AdmText { role: "caption"; key: "admin.dash.fps_history" }
                    AdmSpark {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 170
                        values: page.dash.fpsHistory
                        target: 15
                        color: Theme.aqua
                    }
                }
                ColumnLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    AdmText { role: "caption"; key: "admin.dash.p95_history" }
                    AdmSpark {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 170
                        values: page.dash.p95History
                        target: 100
                        goodAbove: false
                        color: Theme.violet
                    }
                }
            }
        }

        // ------------------------------------------------------------ people
        AdmCard {
            titleKey: "admin.dash.people"
            icon: "persons"
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            RowLayout {
                spacing: Adm.gap
                Layout.fillWidth: true
                AdmStat { labelKey: "admin.dash.in_view"; value: String(page.peopleInView); Layout.fillWidth: true }
                AdmStat {
                    labelKey: "admin.dash.in_zone"
                    value: String(page.dash.people.known ? page.dash.people.inZone : Kiosk.people.filter(p => p.inZone).length)
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.dash.engaged"
                    value: String(page.dash.people.known ? page.dash.people.engaged : Kiosk.playerCount)
                    tone: "ok"
                    Layout.fillWidth: true
                }
            }
        }

        // ------------------------------------------------------------ today
        AdmCard {
            titleKey: "admin.dash.today"
            icon: "data"
            Layout.fillWidth: true
            Layout.columnSpan: page.wide ? 2 : 1
            Layout.preferredWidth: 2
            Layout.alignment: Qt.AlignTop
            GridLayout {
                columns: page.wide ? 4 : 2
                columnSpacing: Adm.gap
                rowSpacing: Adm.gap
                Layout.fillWidth: true
                AdmStat { labelKey: "admin.dash.sessions"; value: page.has("sessions") ? String(page.today.sessions) : "-"; Layout.fillWidth: true }
                AdmStat { labelKey: "admin.dash.participants"; value: page.has("participants") ? String(page.today.participants) : "-"; Layout.fillWidth: true }
                AdmStat {
                    labelKey: "admin.dash.completed"
                    value: page.has("completionRate") ? Adm.num(page.today.completionRate * 100, 0) : "-"
                    unit: "%"
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.dash.satisfaction"
                    value: page.has("surveyMean") ? Adm.num(page.today.surveyMean, 2) : "-"
                    unit: "/ 5"
                    sub: Adm.t("admin.dash.answers", { "n": page.today.surveyCount || 0 })
                    tone: page.has("surveyMean") && page.today.surveyMean >= 4.5 ? "ok" : "neutral"
                    Layout.fillWidth: true
                }
            }
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                Repeater {
                    model: page.today.byMode ? Object.keys(page.today.byMode) : []
                    AdmBadge {
                        required property string modelData
                        text: Adm.tk("admin.mode." + modelData, modelData) + "  " + page.today.byMode[modelData]
                        tone: "info"
                        dot: true
                    }
                }
            }
        }

        // ------------------------------------------------------------ health log
        AdmCard {
            titleKey: "admin.dash.health"
            icon: "shield"
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            Repeater {
                model: page.dash.health
                RowLayout {
                    required property var modelData
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    AdmText { role: "caption"; text: modelData.time; tabular: true; Layout.preferredWidth: 190 }
                    AdmBadge {
                        text: modelData.component + " · " + modelData.kind
                        tone: modelData.bad ? "bad" : (modelData.kind === "start" ? "ok" : "neutral")
                    }
                    AdmText { role: "caption"; text: modelData.detail; Layout.fillWidth: true }
                }
            }
            AdmText {
                visible: page.dash.health.length === 0
                role: "caption"
                key: "admin.dash.health_empty"
                Layout.fillWidth: true
            }
        }
    }
}
