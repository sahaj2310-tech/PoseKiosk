// LibraryPage - built-in and custom exercises (UI_DESIGN 7 "Library"): validation warnings and errors from the
// files and the engine, enable / disable (never offered to visitors when off), duplicate into the user library,
// delete custom ones (moved to the library's .trash), a compile check against the current camera, and "open in
// Pose Studio" (APP_CONTRACT 7: Studio.open(id), then mode "studio").
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.lib.title"
    subtitleKey: "admin.lib.subtitle"
    subtitleArgs: ({ "n": lib.counts.all || 0 })

    readonly property QtObject lib: Admin.library
    readonly property var detail: lib.detail
    property bool checkDetails: false
    readonly property var shown: {
        const f = lib.filter
        const out = []
        for (let i = 0; i < lib.items.length; i++) {
            const it = lib.items[i]
            if (f === "all" || (f === "builtin" && it.builtin) || (f === "custom" && it.custom)
                    || (f === "problems" && (it.errors > 0 || it.warnings > 0)) || (f === "disabled" && !it.enabled))
                out.push(it)
        }
        return out
    }

    function issueText(issue) { return I18n.language === "ko" ? issue.ko : issue.en }

    actions: [
        AdmButton { compact: true; icon: "refresh"; key: "admin.common.refresh"; kind: "ghost"; busy: page.lib.busy; onClicked: page.lib.refresh() },
        AdmButton { compact: true; icon: "plus"; key: "admin.lib.new"; kind: "primary"; enabled: Admin.studioAvailable; onClicked: page.host.openStudio("") }
    ]

    AdmSegmented {
        Layout.fillWidth: false
        compact: true
        minSegment: 150
        value: page.lib.filter
        options: [
            { "value": "all", "text": Adm.t("admin.lib.f_all") + "  " + (page.lib.counts.all || 0) },
            { "value": "builtin", "text": Adm.t("admin.lib.f_builtin") + "  " + (page.lib.counts.builtin || 0) },
            { "value": "custom", "text": Adm.t("admin.lib.f_custom") + "  " + (page.lib.counts.custom || 0) },
            { "value": "problems", "text": Adm.t("admin.lib.f_problems") + "  " + (page.lib.counts.problems || 0) },
            { "value": "disabled", "text": Adm.t("admin.lib.f_disabled") + "  " + (page.lib.counts.disabled || 0) }
        ]
        onPicked: (v) => page.lib.setFilter(v)
    }

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 2 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ------------------------------------------------------------ the list (below the detail on narrow screens)
        AdmCard {
            padding: Adm.gapSm + 8
            Layout.fillWidth: true
            Layout.preferredWidth: 3
            Layout.alignment: Qt.AlignTop
            Layout.row: page.wide ? 0 : 1
            Layout.column: 0
            Repeater {
                model: page.shown
                ExerciseRow {
                    required property var modelData
                    item: modelData
                    selected: modelData.id === page.lib.selected
                    Layout.fillWidth: true
                    onClicked: {
                        page.lib.select(modelData.id)
                        if (!page.wide)
                            scrollUp.restart()
                    }
                    onToggled: (on) => page.lib.setEnabled(modelData.id, on)
                }
            }
            NumberAnimation {
                id: scrollUp
                target: page.flickable
                property: "contentY"
                to: 0
                duration: Theme.slow
                easing.type: Theme.easing
            }
            RowLayout {
                visible: page.shown.length === 0
                spacing: Adm.gapSm
                Layout.fillWidth: true
                Layout.margins: Adm.gap
                AdmSpinner { visible: page.lib.busy; size: 48 }
                AdmText {
                    role: "body"
                    key: page.lib.busy ? "admin.lib.loading" : "admin.lib.empty"
                    color: Theme.muted
                    Layout.fillWidth: true
                }
            }
        }

        // ------------------------------------------------------------ the selected exercise
        AdmCard {
            objectName: "libraryDetail"
            visible: page.detail.id !== undefined
            Layout.fillWidth: true
            Layout.preferredWidth: 2
            Layout.alignment: Qt.AlignTop
            Layout.row: 0
            Layout.column: page.wide ? 1 : 0
            title: page.detail.name ? Adm.pick(page.detail.name) : ""
            // (no file id here: ids belong to Diagnostics; the name says which exercise it is)
            icon: "studio"
            trailing: [
                AdmToggle {
                    checked: page.detail.enabled === true
                    onToggled: (on) => page.lib.setEnabled(page.detail.id, on)
                }
            ]
            Item {
                Layout.fillWidth: true
                Layout.preferredHeight: page.wide ? 760 : 640
                Rectangle { anchors.fill: parent; radius: Adm.radiusSm; color: Adm.well }
                MannequinItem {
                    id: figure
                    anchors.fill: parent
                    anchors.margins: 20
                    mirrored: true
                    loop: true
                    holdSeconds: 0.9
                    pitch: 6
                    zoom: 1.0
                    showFloor: true
                    accent: Theme.aqua
                    highlight: page.detail.region ? [page.detail.region] : []
                    readonly property var pv: page.lib.preview
                    onPvChanged: {
                        if (pv && pv.goal) playPath(pv.start || {}, pv.goal, 2.2)
                        else { stop(); setPoseSpec({}) }
                    }
                }
                AdmBadge {
                    x: Adm.gapSm; y: Adm.gapSm
                    visible: (page.lib.preview.goalKey || "").length > 0
                    // the key poses' names (never their file ids); unnamed poses read "start pose -> goal pose"
                    text: Adm.t("admin.lib.preview_keys", {
                        "start": Adm.pick(page.lib.preview.startName || ({})) || Adm.t("admin.lib.start_pose"),
                        "goal": Adm.pick(page.lib.preview.goalName || ({})) || Adm.t("admin.lib.goal_pose") })
                    tone: "neutral"
                    dot: false
                }
            }
            AdmText {
                visible: text.length > 0
                role: "body"
                text: page.detail.about ? Adm.pick(page.detail.about) : ""
                color: Theme.textSoft
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                maximumLineCount: 4
                Layout.fillWidth: true
            }
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                AdmBadge { text: Adm.t("admin.cat." + (page.detail.category || "full")); tone: "info"; dot: false; icon: "target" }
                AdmBadge { text: Adm.t("admin.lib.facing." + (page.detail.facing || "auto")); tone: "neutral"; icon: "eye" }
                AdmBadge { text: Adm.t("admin.lib.legs_n", { "n": page.detail.legs || 0 }); tone: "neutral"; dot: false; icon: "courses" }
                AdmBadge { visible: page.detail.holdS > 0; text: Adm.t("admin.lib.hold_s", { "n": page.detail.holdS }); tone: "neutral"; icon: "clock" }
                AdmBadge { visible: !!page.detail.sides && page.detail.sides !== "none"; text: Adm.tk("admin.lib.sides." + page.detail.sides, ""); tone: "neutral"; icon: "swap" }
                AdmBadge { text: page.detail.builtin ? Adm.t("admin.lib.builtin") : Adm.t("admin.lib.custom"); tone: page.detail.builtin ? "neutral" : "ok"; dot: true }
            }
            Repeater {
                model: page.detail.issues || []
                RowLayout {
                    required property var modelData
                    spacing: 12
                    Layout.fillWidth: true
                    AdmIcon { name: "warn"; size: 40; color: modelData.severity === "error" ? Adm.bad : Adm.warn; Layout.alignment: Qt.AlignTop }
                    AdmText {
                        role: "caption"
                        text: page.issueText(modelData)
                        color: modelData.severity === "error" ? Theme.mix(Theme.text, Adm.bad, 0.4) : Theme.textSoft
                        wrapMode: Text.WordWrap
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                }
            }
            // compile check against the current camera
            RowLayout {
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmButton {
                    compact: true
                    icon: "target"
                    key: "admin.lib.check"
                    kind: "ghost"
                    busy: page.lib.checkBusy
                    enabled: page.detail.file !== undefined && page.detail.file.length > 0
                    onClicked: page.lib.runCheck(page.detail.id)
                }
                AdmText {
                    visible: page.lib.check.ok !== undefined
                    role: "caption"
                    text: page.lib.check.ok ? Adm.t(page.lib.check.warnings.length ? "admin.lib.check_warn" : "admin.lib.check_ok",
                                                   { "n": page.lib.check.warnings.length, "deg": Adm.num(page.lib.check.facingDeg, 0) })
                                            : Adm.t("admin.lib.check_failed")
                                              + (page.checkDetails && page.lib.check.error ? "\n" + page.lib.check.error : "")
                    color: page.lib.check.ok ? (page.lib.check.warnings.length ? Adm.warn : Adm.ok) : Adm.bad
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
                // the engine's own words only on request
                AdmButton {
                    visible: page.lib.check.ok === false && (page.lib.check.error || "").length > 0
                    compact: true
                    kind: "quiet"
                    text: Adm.t(page.checkDetails ? "admin.common.hide_details" : "admin.common.details")
                    onClicked: page.checkDetails = !page.checkDetails
                }
            }
            Repeater {
                model: page.lib.check.warnings || []
                AdmText {
                    required property var modelData
                    role: "caption"
                    text: "·  " + page.issueText(modelData)
                    color: Theme.textSoft
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
            Item { Layout.preferredHeight: Adm.gapSm }
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                AdmButton {
                    icon: "studio"
                    key: "admin.lib.open_studio"
                    kind: "primary"
                    enabled: Admin.studioAvailable && page.detail.canEdit === true
                    onClicked: page.host.openStudio(page.detail.id)
                }
                AdmButton {
                    icon: "copy"
                    key: "admin.lib.duplicate"
                    kind: "secondary"
                    enabled: page.detail.canDuplicate === true
                    onClicked: page.lib.duplicate(page.detail.id)
                }
                AdmButton {
                    visible: page.detail.canDelete === true
                    icon: "trash"
                    key: "admin.lib.delete"
                    kind: "danger"
                    onClicked: page.host.ask({
                        "title": "admin.lib.delete_q", "titleArgs": { "name": Adm.pick(page.detail.name) },
                        "body": page.detail.replaces ? "admin.lib.delete_body_replaces" : "admin.lib.delete_body",
                        "confirm": "admin.lib.delete", "tone": "danger", "holdMs": 1200,
                        "onConfirm": function () { page.lib.remove(page.detail.id) }
                    })
                }
            }
            AdmText {
                visible: !Admin.studioAvailable
                role: "caption"
                key: "admin.lib.no_studio_note"
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }
    }
}
