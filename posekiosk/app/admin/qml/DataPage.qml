// DataPage - Data & reports (UI_DESIGN 7): the deck's five KPIs against their targets (pass / not met / not enough
// data) for a date range, the visits behind them, export of every table as CSV plus the Markdown KPI report,
// purging old visitor records (press and hold to confirm), and the Pose Wall board: today's top five as visitors see
// it (read from the visit records), a CSV of every run of the period with its place, and a reset of today's board.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.data.title"
    subtitleKey: "admin.data.subtitle"

    readonly property QtObject d: Admin.data
    readonly property var sum: d.summary
    property int purgeDays: 90

    function rangeText() {
        if (d.range === "all")
            return Adm.t("admin.data.range_all")
        return (d.start || "…") + "  –  " + (d.end || "…")
    }

    actions: [
        AdmButton { compact: true; icon: "refresh"; key: "admin.common.refresh"; kind: "ghost"; busy: page.d.busy; onClicked: page.d.refresh() }
    ]

    // ------------------------------------------------------------ sections (tower: one tap to each part of the page)
    property string section: "kpi"
    property bool purgeDetails: false
    property bool wallDetails: false
    function goTo(name) {
        section = name
        page.scrollToItem(name === "kpi" ? rangeCard : name === "visits" ? lowerGrid : name === "purge" ? purgeCard : wallCard)
    }
    AdmSegmented {
        objectName: "dataSections"
        visible: !page.wide
        compact: true
        minSegment: 150
        value: page.section
        options: [{ "value": "kpi", "key": "admin.data.sec.kpi" }, { "value": "visits", "key": "admin.data.sec.visits" },
                  { "value": "purge", "key": "admin.data.sec.purge" }, { "value": "wall", "key": "admin.data.sec.wall" }]
        onPicked: (v) => page.goTo(v)
        Layout.fillWidth: true
    }

    // ------------------------------------------------------------ range
    AdmCard {
        id: rangeCard
        titleKey: "admin.data.range"
        icon: "clock"
        caption: page.rangeText() + (page.d.updated ? "   ·   " + Adm.t("admin.data.updated", { "time": page.d.updated }) : "")
        Layout.fillWidth: true
        Flow {
            Layout.fillWidth: true
            spacing: Adm.gap
            AdmSegmented {
                compact: true
                minSegment: 130
                value: page.d.range
                options: [{ "value": "today", "key": "admin.data.r_today" }, { "value": "week", "key": "admin.data.r_week" },
                          { "value": "month", "key": "admin.data.r_month" }, { "value": "all", "key": "admin.data.r_all" },
                          { "value": "custom", "key": "admin.data.r_custom" }]
                onPicked: (v) => { if (v === "custom") page.d.setCustom(fStart.text || page.d.start, fEnd.text || page.d.end); else page.d.setRange(v) }
            }
            Row {
                visible: page.d.range === "custom"
                spacing: Adm.gapSm
                AdmField { id: fStart; width: 330; placeholder: "2026-11-01"; text: page.d.start; onAccepted: page.d.setCustom(fStart.text, fEnd.text) }
                AdmText { anchors.verticalCenter: parent.verticalCenter; role: "body"; text: "–" }
                AdmField { id: fEnd; width: 330; placeholder: "2026-11-30"; text: page.d.end; onAccepted: page.d.setCustom(fStart.text, fEnd.text) }
                AdmButton { compact: true; key: "admin.data.apply_range"; kind: "secondary"; onClicked: page.d.setCustom(fStart.text, fEnd.text) }
            }
        }
        AdmText {
            visible: page.d.error.length > 0
            role: "caption"
            text: Adm.t(page.d.error)
            color: Adm.bad
            Layout.fillWidth: true
        }
    }

    // ------------------------------------------------------------ KPIs
    // tower: compact rows in two columns (the five KPIs fit in about one third of the page)
    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 5 : 2
        columnSpacing: page.wide ? Adm.gap : Adm.gapSm
        rowSpacing: page.wide ? Adm.gap : Adm.gapSm
        Repeater {
            model: page.d.kpis
            KpiCard {
                required property var modelData
                kpi: modelData
                compact: !page.wide
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.preferredWidth: 1
            }
        }
    }
    RowLayout {
        visible: page.d.kpis.length === 0
        spacing: Adm.gapSm
        AdmSpinner { visible: page.d.busy; size: 48 }
        AdmText { role: "body"; key: page.d.busy ? "admin.data.loading" : "admin.data.no_kpis"; color: Theme.muted }
    }

    GridLayout {
        id: lowerGrid
        Layout.fillWidth: true
        columns: page.wide ? 3 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ------------------------------------------------------------ visits
        AdmCard {
            titleKey: "admin.data.visits"
            icon: "persons"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            GridLayout {
                columns: 2
                columnSpacing: Adm.gap
                rowSpacing: Adm.gap
                Layout.fillWidth: true
                AdmStat { labelKey: "admin.dash.sessions"; value: page.sum.sessions !== undefined ? String(page.sum.sessions) : "-"; Layout.fillWidth: true }
                AdmStat { labelKey: "admin.dash.participants"; value: page.sum.participants !== undefined ? String(page.sum.participants) : "-"; Layout.fillWidth: true }
                AdmStat {
                    labelKey: "admin.dash.completed"
                    value: page.sum.completionRate !== undefined && page.sum.completionRate !== null ? Adm.num(page.sum.completionRate * 100, 0) : "-"
                    unit: "%"
                    Layout.fillWidth: true
                }
                AdmStat {
                    labelKey: "admin.data.mean_duration"
                    value: page.sum.meanDurationS !== undefined && page.sum.meanDurationS !== null ? Adm.clock(page.sum.meanDurationS) : "-"
                    Layout.fillWidth: true
                }
            }
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                Repeater {
                    model: page.sum.byMode ? Object.keys(page.sum.byMode) : []
                    AdmBadge {
                        required property string modelData
                        text: Adm.tk("admin.mode." + modelData, modelData) + "  " + page.sum.byMode[modelData]
                        tone: "info"
                    }
                }
            }
            SurveyBars {
                visible: (page.sum.surveyCount || 0) > 0
                Layout.fillWidth: true
                distribution: page.sum.distribution || ({})
            }
        }

        // ------------------------------------------------------------ export
        AdmCard {
            titleKey: "admin.data.export"
            icon: "export"
            captionKey: "admin.data.export_caption"
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            AdmButton {
                icon: "export"
                key: "admin.data.export_now"
                kind: "primary"
                busy: page.d.exportBusy
                Layout.fillWidth: true
                onClicked: page.d.exportNow()
            }
            ColumnLayout {
                visible: page.d.exportResult.folder !== undefined && page.d.exportResult.folder.length > 0
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmText {
                    role: "label"
                    text: Adm.t(page.d.exportResult.ok ? "admin.data.export_done" : "admin.data.export_partial",
                                { "files": page.d.exportResult.files || 0, "rows": page.d.exportResult.rows || 0 })
                    color: page.d.exportResult.ok ? Adm.ok : Adm.warn
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: pathText.implicitHeight + 2 * Adm.gapSm
                    radius: Adm.radiusSm
                    color: Adm.well
                    TextEdit {
                        id: pathText
                        x: Adm.gapSm
                        y: Adm.gapSm
                        width: parent.width - 2 * Adm.gapSm
                        readOnly: true
                        selectByMouse: true
                        wrapMode: TextEdit.WrapAnywhere
                        text: page.d.exportResult.folder || ""
                        color: Theme.textSoft
                        font.family: Theme.fontFamily
                        font.pixelSize: Adm.caption
                        textFormat: TextEdit.PlainText
                    }
                }
                AdmButton {
                    compact: true
                    icon: "folder"
                    key: "admin.data.open_folder"
                    kind: "ghost"
                    onClicked: page.d.openFolder(page.d.exportResult.folder)
                }
                AdmText {
                    visible: Admin.kioskMode && !Admin.previewWindow
                    role: "caption"
                    key: "admin.data.folder_note"
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }

        // ------------------------------------------------------------ purge
        AdmCard {
            id: purgeCard
            titleKey: "admin.data.purge"
            icon: "trash"
            accent: Theme.alpha(Adm.bad, 0.6)
            captionKey: "admin.data.purge_caption"
            captionArgs: ({ "days": page.d.retentionDays })
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                Repeater {
                    model: ["session", "attempt", "survey", "perf_sample"]
                    AdmBadge {
                        required property string modelData
                        text: Adm.t("admin.data.table." + modelData) + "  " + (page.d.counts[modelData] !== undefined ? page.d.counts[modelData] : "-")
                        tone: "neutral"
                        dot: false
                    }
                }
            }
            AdmText { role: "label"; key: "admin.data.purge_older"; Layout.topMargin: Adm.gapSm }
            RowLayout {
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmSegmented {
                    compact: true
                    minSegment: 120
                    value: page.purgeDays
                    options: [{ "value": 30, "text": Adm.t("admin.data.days", { "n": 30 }) },
                              { "value": 90, "text": Adm.t("admin.data.days", { "n": 90 }) },
                              { "value": 365, "text": Adm.t("admin.data.days", { "n": 365 }) }]
                    onPicked: (v) => page.purgeDays = v
                }
                Item { Layout.fillWidth: true }
                AdmButton {
                    compact: true
                    icon: "trash"
                    key: "admin.data.purge_now"
                    kind: "danger"
                    busy: page.d.purgeBusy
                    onClicked: page.host.ask({
                        "title": "admin.data.purge_q", "titleArgs": { "n": page.purgeDays },
                        "body": "admin.data.purge_body", "confirm": "admin.data.purge_now", "tone": "danger", "holdMs": 1500,
                        "onConfirm": function () { page.d.purgeOlder(page.purgeDays) }
                    })
                }
            }
            AdmButton {
                icon: "trash"
                key: "admin.data.wipe"
                kind: "danger"
                Layout.fillWidth: true
                Layout.topMargin: Adm.gapSm
                busy: page.d.purgeBusy
                onClicked: page.host.ask({
                    "title": "admin.data.wipe_q", "body": "admin.data.wipe_body", "confirm": "admin.data.wipe",
                    "tone": "danger", "holdMs": 2500,
                    "onConfirm": function () { page.d.wipeAll() }
                })
            }
            AdmText {
                visible: page.d.purgeResult.ok !== undefined
                role: "caption"
                text: page.d.purgeResult.ok ? Adm.t("admin.data.msg.purged", { "n": page.d.purgeResult.rows || 0 })
                                            : Adm.t("admin.data.msg.purge_failed")
                                              + (page.purgeDetails && page.d.purgeResult.error ? "\n" + page.d.purgeResult.error : "")
                color: page.d.purgeResult.ok ? Adm.ok : Adm.bad
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
            AdmButton {
                visible: page.d.purgeResult.ok === false && (page.d.purgeResult.error || "").length > 0
                compact: true
                kind: "quiet"
                text: Adm.t(page.purgeDetails ? "admin.common.hide_details" : "admin.common.details")
                onClicked: page.purgeDetails = !page.purgeDetails
            }
        }
    }

    // ------------------------------------------------------------ Pose Wall board (the session's, from the records)
    AdmCard {
        id: wallCard
        objectName: "wallBoardCard"
        titleKey: "admin.data.wall.title"
        icon: "star"
        captionKey: "admin.data.wall.caption"
        Layout.fillWidth: true
        Component.onCompleted: page.d.refreshWall()

        /** A stored nickname (adjective / animal indices) in the current language. */
        function nickName(nick) {
            if (!nick || nick.length < 2)
                return ""
            return (I18n.revision, I18n.t("nick.format", { "adj": I18n.t("nick.adj." + nick[0]),
                                                           "animal": I18n.t("nick.animal." + nick[1]) }))
        }

        AdmText {
            role: "label"
            text: page.d.wallRuns > 0 ? Adm.t("admin.data.wall.runs_today", { "n": page.d.wallRuns })
                                      : Adm.t("admin.data.wall.empty")
            color: page.d.wallRuns > 0 ? Theme.text : Theme.muted
            Layout.fillWidth: true
        }
        Repeater {
            model: page.d.wallTop
            RowLayout {
                required property var modelData
                required property int index
                spacing: Adm.gap
                Layout.fillWidth: true
                AdmText { role: "label"; text: String(index + 1); color: index === 0 ? Theme.amber : Theme.muted; Layout.preferredWidth: 60 }
                AdmText { role: "body"; text: wallCard.nickName(modelData.nick); Layout.fillWidth: true }
                AdmText { role: "label"; text: Adm.t("admin.data.wall.points", { "n": modelData.score }) }
            }
        }
        AdmText { role: "caption"; key: "admin.data.wall.export_caption"; wrapMode: Text.WordWrap; elide: Text.ElideNone; Layout.fillWidth: true; Layout.topMargin: Adm.gapSm }
        Flow {
            Layout.fillWidth: true
            spacing: Adm.gapSm
            AdmButton {
                compact: true
                icon: "export"
                key: "admin.data.wall.export"
                kind: "secondary"
                busy: page.d.wallBusy
                onClicked: page.d.exportWallCsv()
            }
            AdmButton {
                compact: true
                icon: "folder"
                key: "admin.data.open_folder"
                kind: "ghost"
                visible: page.d.wallResult.folder !== undefined && page.d.wallResult.folder.length > 0
                onClicked: page.d.openFolder(page.d.wallResult.folder)
            }
            AdmButton {
                compact: true
                icon: "trash"
                key: "admin.data.wall.reset"
                kind: "danger"
                onClicked: page.host.ask({
                    "title": "admin.data.wall.reset_q", "body": "admin.data.wall.reset_body",
                    "confirm": "admin.data.wall.reset", "tone": "danger", "holdMs": 1500,
                    "onConfirm": function () { page.d.resetWallBoard() }
                })
            }
        }
        AdmText {
            visible: page.d.wallResult.ok !== undefined
            role: "caption"
            // the file goes on its own (details) line; an error's own words only on request
            text: page.d.wallResult.ok ? Adm.t("admin.data.wall.exported", { "rows": page.d.wallResult.rows || 0 })
                                         + (page.d.wallResult.path ? "\n" + page.d.wallResult.path : "")
                                       : Adm.t("admin.data.msg.wall_export_failed")
                                         + (page.wallDetails && page.d.wallResult.error ? "\n" + page.d.wallResult.error : "")
            color: page.d.wallResult.ok ? Adm.ok : Adm.bad
            wrapMode: Text.WrapAnywhere
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        AdmButton {
            visible: page.d.wallResult.ok === false && (page.d.wallResult.error || "").length > 0
            compact: true
            kind: "quiet"
            text: Adm.t(page.wallDetails ? "admin.common.hide_details" : "admin.common.details")
            onClicked: page.wallDetails = !page.wallDetails
        }
    }
}
