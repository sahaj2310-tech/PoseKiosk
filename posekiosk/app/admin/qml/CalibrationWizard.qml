// CalibrationWizard - the guided camera calibration (Admin.camera.wizard): start, walk the markers with live sample
// counts, apply with optional known values, then the verdict in one sentence; the plain-word notes on residual,
// conditioning and identifiability and the numbers are behind "Details". The floor grid on the live picture shows the
// fit.
//
// On the tower the wizard carries its own compact live view with the floor grid (collecting and result), so the
// operator walking the markers and judging the fit never has to scroll back to the camera card; Back, Next and Apply
// sit right under the instruction (in reach), which is at least 72 units while collecting.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmCard {
    id: card

    property var host: null
    /** Show the compact live view inside the card (the tower: the camera card is far above). */
    property bool ownLiveView: false
    readonly property QtObject cam: Admin.camera
    readonly property var wiz: cam.wizard
    readonly property string stage: wiz.stage || "idle"
    readonly property var prog: wiz.progress || ({})
    readonly property var result: wiz.result || ({})
    property bool details: false
    onStageChanged: details = false
    function eg(v) { return Adm.t("admin.calib.eg", { "v": v }) }

    // ---------------------------------------------------------------- the live picture with the floor grid
    AdmLiveView {
        objectName: "calibLiveView"
        visible: card.ownLiveView && (card.stage === "collecting" || card.stage === "result")
        showGrid: true
        showZone: card.stage === "result"
        grid: card.cam.grid
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(720, width * imageH / imageW)
    }

    titleKey: "admin.calib.title"
    icon: "target"
    accent: stage === "collecting" ? Theme.aqua : (stage === "result" ? Adm.tone(result.verdict) : "transparent")

    // ---------------------------------------------------------------- idle
    ColumnLayout {
        visible: card.stage === "idle"
        spacing: Adm.gap
        Layout.fillWidth: true
        AdmText {
            role: "body"
            text: Adm.t("admin.calib.intro", { "near": card.wiz.nearM, "far": card.wiz.farM })
            color: Theme.textSoft
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        MarkerDiagram { Layout.fillWidth: true; Layout.preferredHeight: 300; step: -1; nearM: card.wiz.nearM || 1.6; farM: card.wiz.farM || 3.4 }
        RowLayout {
            spacing: Adm.gapSm
            Layout.fillWidth: true
            AdmButton { key: "admin.calib.start"; icon: "play"; kind: "primary"; enabled: Admin.engine.connected; onClicked: card.cam.calibStart() }
            Item { Layout.fillWidth: true }
            AdmButton {
                key: "admin.calib.reset"
                icon: "refresh"
                kind: "ghost"
                enabled: Admin.engine.connected
                onClicked: card.host.ask({
                    "title": "admin.calib.reset_q", "body": "admin.calib.reset_body", "confirm": "admin.calib.reset",
                    "tone": "danger", "icon": "refresh", "confirmIcon": "refresh",
                    "onConfirm": function () { card.cam.calibReset() }
                })
            }
        }
    }

    // ---------------------------------------------------------------- starting / applying
    RowLayout {
        visible: card.stage === "starting" || card.stage === "applying"
        spacing: Adm.gap
        Layout.fillWidth: true
        AdmSpinner { size: 72 }
        AdmText {
            role: "label"
            key: card.stage === "starting" ? "admin.calib.starting" : "admin.calib.applying"
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
    }

    // ---------------------------------------------------------------- collecting
    ColumnLayout {
        visible: card.stage === "collecting"
        spacing: Adm.gap
        Layout.fillWidth: true

        // step chips
        Row {
            spacing: Adm.gapSm
            Repeater {
                model: ["admin.calib.step_near", "admin.calib.step_far", "admin.calib.step_sides"]
                AdmBadge {
                    required property string modelData
                    required property int index
                    text: (index + 1) + "  " + Adm.t(modelData)
                    tone: index < card.wiz.step ? "ok" : (index === card.wiz.step ? "info" : "neutral")
                    icon: index < card.wiz.step ? "check" : ""
                }
            }
        }
        // the instruction, large (read from a few steps away while walking the markers)
        AdmText {
            objectName: "calibInstruction"
            role: "heading"
            font.pixelSize: 72
            text: Adm.t(card.wiz.guidance, { "near": card.wiz.nearM, "far": card.wiz.farM })
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        // the actions, right under the instruction
        Flow {
            spacing: Adm.gapSm
            Layout.fillWidth: true
            AdmButton {
                objectName: "calibBack"
                text: "← " + Adm.t("admin.common.back")
                compact: true
                kind: "ghost"
                enabled: card.wiz.step > 0
                onClicked: card.cam.calibBack()
            }
            AdmButton {
                objectName: "calibNext"
                text: Adm.t("admin.common.next") + " →"
                compact: true
                kind: "ghost"
                enabled: card.wiz.step < card.wiz.steps - 1
                onClicked: card.cam.calibNext()
            }
            AdmButton {
                objectName: "calibApply"
                key: "admin.calib.apply"
                icon: "check"
                kind: card.prog.ready || !card.wiz.progressSupported ? "primary" : "secondary"
                onClicked: card.cam.calibApply(fHeight.text, fFov.text, fStature.text)
            }
            AdmButton { key: "admin.common.cancel"; kind: "quiet"; onClicked: card.cam.calibCancel() }
        }
        MarkerDiagram { Layout.fillWidth: true; Layout.preferredHeight: 300; step: card.wiz.step; nearM: card.wiz.nearM || 1.6; farM: card.wiz.farM || 3.4 }

        // progress
        GridLayout {
            columns: card.width > 1300 ? 3 : 1
            columnSpacing: Adm.pad
            rowSpacing: Adm.gap
            Layout.fillWidth: true
            visible: card.wiz.progressSupported
            ProgressItem {
                labelKey: "admin.calib.samples"
                valueText: card.prog.samples + " / " + card.prog.needed
                fraction: card.prog.sampleFraction || 0
                done: card.prog.samples >= card.prog.needed
                Layout.fillWidth: true
            }
            ProgressItem {
                labelKey: "admin.calib.depth"
                valueText: "×" + Adm.num(card.prog.sizeRatio, 2) + "  (" + Adm.t("admin.calib.need") + " ×" + Adm.num(card.prog.targetRatio, 1) + ")"
                fraction: card.prog.depthFraction || 0
                done: card.prog.depthFraction >= 1
                Layout.fillWidth: true
            }
            ProgressItem {
                labelKey: "admin.calib.sides"
                valueText: Adm.num((card.prog.lateralSpan || 0) * 100, 0) + " %"
                fraction: card.prog.sideFraction || 0
                done: card.prog.sideFraction >= 1
                Layout.fillWidth: true
            }
        }
        AdmText {
            visible: !card.wiz.progressSupported
            role: "caption"
            key: "admin.calib.no_progress"
            color: Adm.warn
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        AdmBadge {
            visible: card.prog.ready === true
            key: "admin.calib.ready"
            tone: "ok"
            icon: "check"
        }

        // optional known values
        AdmText { role: "label"; key: "admin.calib.known"; Layout.topMargin: Adm.gapSm }
        AdmText {
            role: "caption"
            key: "admin.calib.known_caption"
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        GridLayout {
            columns: card.width > 1300 ? 3 : 1
            columnSpacing: Adm.gap
            rowSpacing: Adm.gapSm
            Layout.fillWidth: true
            ColumnLayout {
                spacing: 8
                Layout.fillWidth: true
                AdmText { role: "caption"; key: "admin.calib.known_height" }
                AdmField { id: fHeight; numeric: true; unit: "m"; placeholder: card.eg("1.95"); Layout.fillWidth: true }
            }
            ColumnLayout {
                spacing: 8
                Layout.fillWidth: true
                AdmText { role: "caption"; key: "admin.calib.known_fov" }
                AdmField { id: fFov; numeric: true; unit: "°"; placeholder: card.eg("90"); Layout.fillWidth: true }
            }
            ColumnLayout {
                spacing: 8
                Layout.fillWidth: true
                AdmText { role: "caption"; key: "admin.calib.known_stature" }
                AdmField { id: fStature; numeric: true; unit: "m"; placeholder: card.eg("1.70"); Layout.fillWidth: true }
            }
        }
        AdmText {
            visible: card.cam.message.key !== undefined && card.cam.message.tone === "error" && String(card.cam.message.key).indexOf("admin.calib.") === 0
            role: "caption"
            text: card.cam.message.key ? Adm.t(card.cam.message.key) : ""
            color: Adm.bad
            Layout.fillWidth: true
        }
    }

    // ---------------------------------------------------------------- result
    ColumnLayout {
        visible: card.stage === "result"
        spacing: Adm.gap
        Layout.fillWidth: true
        RowLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            Rectangle {
                width: 120; height: 120; radius: 60
                color: Theme.alpha(Adm.tone(card.result.verdict), 0.14)
                border.width: 4
                border.color: Adm.tone(card.result.verdict)
                AdmIcon {
                    anchors.centerIn: parent
                    name: card.result.verdict === "good" ? "check" : (card.result.verdict === "usable" ? "info" : "warn")
                    size: 64
                    weight: 3.4
                    color: Adm.tone(card.result.verdict)
                }
            }
            ColumnLayout {
                spacing: 6
                Layout.fillWidth: true
                AdmText {
                    role: "heading"
                    text: Adm.t("admin.calib.verdict." + (card.result.verdict || "usable"))
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
                AdmText {
                    role: "body"
                    key: "admin.calib.check_grid"
                    color: Theme.textSoft
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }
        // two actions, then the details (notes and numbers) on request
        Flow {
            spacing: Adm.gapSm
            Layout.fillWidth: true
            AdmButton { objectName: "calibDone"; key: "admin.calib.done"; icon: "check"; kind: "primary"; onClicked: card.cam.calibAgain() }
            AdmButton { key: "admin.calib.again"; icon: "refresh"; kind: "ghost"; onClicked: card.cam.calibStart() }
        }
        AdmButton {
            objectName: "calibDetails"
            compact: true
            kind: "quiet"
            icon: "chevron"
            text: Adm.t(card.details ? "admin.common.hide_details" : "admin.calib.details")
            onClicked: card.details = !card.details
        }
        Repeater {
            model: card.details ? (card.result.notes || []) : []
            RowLayout {
                required property var modelData
                spacing: Adm.gapSm
                Layout.fillWidth: true
                AdmIcon {
                    name: modelData.level === "ok" ? "check" : "warn"
                    size: 48
                    color: modelData.level === "ok" ? Adm.ok : (modelData.level === "warn" ? Adm.warn : Adm.bad)
                    Layout.alignment: Qt.AlignTop
                }
                AdmText {
                    role: "body"
                    text: Adm.t(modelData.key, modelData.args)
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }
        GridLayout {
            visible: card.details
            columns: card.width > 1300 ? 4 : 2
            columnSpacing: Adm.gap
            rowSpacing: Adm.gap
            Layout.fillWidth: true
            Layout.topMargin: Adm.gapSm
            AdmStat { labelKey: "admin.cam.hfov"; value: Adm.num(card.result.summary ? card.result.summary.hfovDeg : NaN, 1); unit: "°"; Layout.fillWidth: true }
            AdmStat { labelKey: "admin.cam.pitch"; value: Adm.num(card.result.summary ? card.result.summary.pitchDeg : NaN, 1); unit: "°"; Layout.fillWidth: true }
            AdmStat { labelKey: "admin.cam.height"; value: Adm.num(card.result.summary ? card.result.summary.heightM : NaN, 2); unit: "m"; Layout.fillWidth: true }
            Repeater {
                model: card.result.numbers || []
                AdmStat {
                    required property var modelData
                    labelKey: modelData.key
                    value: String(modelData.value)
                    unit: modelData.unit === "deg" ? "°" : modelData.unit
                    Layout.fillWidth: true
                }
            }
        }
        RowLayout {
            visible: card.details
            spacing: Adm.gapSm
            Layout.fillWidth: true
            Item { Layout.fillWidth: true }
            AdmButton {
                key: "admin.calib.reset"
                kind: "quiet"
                onClicked: card.host.ask({
                    "title": "admin.calib.reset_q", "body": "admin.calib.reset_body", "confirm": "admin.calib.reset",
                    "tone": "danger", "icon": "refresh", "confirmIcon": "refresh",
                    "onConfirm": function () { card.cam.calibReset() }
                })
            }
        }
    }

    // ---------------------------------------------------------------- failed
    ColumnLayout {
        visible: card.stage === "failed"
        spacing: Adm.gap
        Layout.fillWidth: true
        RowLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            AdmIcon { name: "warn"; size: 80; color: Adm.warn }
            ColumnLayout {
                spacing: 6
                Layout.fillWidth: true
                AdmText {
                    role: "heading"
                    text: Adm.t(card.wiz.error || "admin.calib.err.apply")
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
                // the engine's own words only on request (plain language first)
                AdmText {
                    visible: card.details && (card.wiz.errorDetail || "").length > 0
                    role: "caption"
                    text: card.wiz.errorDetail || ""
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }
        Flow {
            spacing: Adm.gapSm
            Layout.fillWidth: true
            AdmButton { key: "admin.calib.again"; icon: "refresh"; kind: "primary"; onClicked: card.cam.calibStart() }
            AdmButton { key: "admin.common.close"; kind: "ghost"; onClicked: card.cam.calibAgain() }
            AdmButton {
                visible: (card.wiz.errorDetail || "").length > 0
                compact: true
                kind: "quiet"
                text: Adm.t(card.details ? "admin.common.hide_details" : "admin.common.details")
                onClicked: card.details = !card.details
            }
        }
    }
}
