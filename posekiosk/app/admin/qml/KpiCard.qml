// KpiCard - one deck KPI against its target: the measured value large, the target, a gauge whose bright tick is the
// target, the verdict (pass / not met / not enough data) in words and colour, and what the figure rests on.
//
// `compact` (the tower's Data page: two columns of rows about 200 units tall): the name and the verdict on the first
// line, the value with its target on the second, the gauge under them; what the figure rests on is left out.
// The joint-recognition KPI cannot be measured by the kiosk itself (no ground truth on site): while it has no data it
// says "needs on-site measurement" in a neutral badge and points to the KPI protocol.
import QtQuick
import QtQuick.Layouts
import Posekiosk

AdmCard {
    id: card

    property var kpi: ({})
    property bool compact: false
    readonly property string status: kpi.status || "insufficient"
    readonly property bool onSite: kpi.key === "joint_accuracy" && status === "insufficient"
    readonly property string tone: status === "pass" ? "ok" : (status === "fail" ? "bad" : (onSite ? "neutral" : "warn"))
    readonly property string unitText: kpi.key === "joint_accuracy" ? "%"
                                     : kpi.key === "simultaneous_people" ? Adm.t("admin.data.unit_people")
                                     : (kpi.unit === "fraction" ? "" : (kpi.unit || ""))
    readonly property string statusText: onSite ? Adm.t("admin.data.status.on_site") : Adm.t("admin.data.status." + status)
    readonly property string targetText: Adm.t("admin.data.target", { "cmp": kpi.comparison === "<=" ? "≤" : "≥",
                                                                      "value": kpi.targetDisplay || "-", "unit": unitText })
    readonly property bool empty: !kpi.display || kpi.display === "-"

    objectName: "kpi_" + (kpi.key || "")
    titleKey: compact ? "" : (kpi.labelKey || "")
    accent: Theme.alpha(Adm.tone(tone), status === "insufficient" ? 0.25 : 0.7)
    padding: compact ? 28 : Adm.pad - 8

    // ------------------------------------------------------------ compact row
    // name (up to two lines), then the value with the verdict at the right, then the target, then the gauge
    AdmText {
        visible: card.compact
        role: "label"
        text: Adm.t(card.kpi.labelKey || "")
        wrapMode: Text.WordWrap
        elide: Text.ElideNone
        Layout.fillWidth: true
    }
    // (a Flow: a long verdict - "Needs on-site measurement" - goes under the value instead of out of the card)
    Flow {
        visible: card.compact
        spacing: Adm.gapSm
        Layout.fillWidth: true
        AdmText {
            role: "heading"
            font.pixelSize: 64
            tabular: true
            text: card.empty ? "—" : card.kpi.display + (card.unitText.length > 0 ? " " + card.unitText : "")
            color: card.empty ? Theme.alpha(Theme.muted, 0.6)
                              : (card.status === "insufficient" ? Theme.textSoft : Adm.tone(card.tone))
        }
        AdmBadge {
            text: card.statusText
            tone: card.tone
            icon: card.status === "pass" ? "check" : (card.onSite ? "ruler" : "warn")
        }
    }
    AdmText {
        visible: card.compact
        role: "caption"
        tabular: true
        text: card.targetText
        wrapMode: Text.WordWrap
        elide: Text.ElideNone
        Layout.fillWidth: true
    }
    // ------------------------------------------------------------ full card
    AdmBadge {
        visible: !card.compact
        text: card.statusText
        tone: card.tone
        icon: card.status === "pass" ? "check" : (card.onSite ? "ruler" : "warn")
    }
    Row {
        visible: !card.compact
        spacing: 10
        Layout.topMargin: Adm.gapSm
        AdmText {
            id: big
            role: "stat"
            tabular: true
            text: card.empty ? "—" : card.kpi.display
            color: card.empty ? Theme.alpha(Theme.muted, 0.6)
                              : (card.status === "insufficient" ? Theme.textSoft : Adm.tone(card.tone))
        }
        AdmText {
            anchors.baseline: big.baseline
            visible: card.unitText.length > 0 && !card.empty
            role: "label"
            text: card.unitText
            color: Theme.muted
        }
    }
    AdmText {
        visible: !card.compact
        role: "caption"
        tabular: true
        text: card.targetText
        Layout.fillWidth: true
    }

    // ------------------------------------------------------------ both
    AdmMeter {
        Layout.fillWidth: true
        Layout.rightMargin: 12  // (its target tick reaches past the bar's end)
        Layout.topMargin: card.compact ? 2 : 8
        fraction: card.kpi.gauge !== undefined ? card.kpi.gauge : -1
        tone: card.status === "insufficient" ? "neutral" : card.tone
    }
    AdmText {
        visible: !card.compact || card.onSite
        role: "caption"
        text: card.onSite ? Adm.t("admin.data.kpi_protocol")
                          : Adm.t("admin.data.basis." + (card.kpi.key || "throughput_fps"), { "n": card.kpi.n || 0 })
        wrapMode: Text.WordWrap
        elide: Text.ElideNone
        Layout.fillWidth: true
        Layout.topMargin: card.compact ? 0 : 6
    }
}
