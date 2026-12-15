// SettingRow - one configuration value with the control its spec asks for (toggle, slider, choice, or an optional
// slider for nullable values), its description, a "back to default" link and the result of the last change.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

ColumnLayout {
    id: row

    property var spec: ({})
    property var message: ({})
    readonly property bool mine: message.setting === spec.key
    readonly property var v: spec.value

    signal setValue(string key, var value)
    signal resetValue(string key)

    spacing: Adm.gapSm
    Layout.fillWidth: true

    function fmt(x) {
        if (x === null || x === undefined)
            return "-"
        if (spec.unit === "%")
            return Math.round(x * 100) + " %"
        if (spec.unit === "x")
            return "× " + Number(x).toFixed(spec.step < 0.1 ? 2 : 1)
        if (spec.unit === "s")
            return Number(x).toFixed(0) + Adm.t("admin.unit.s")
        return String(x)
    }
    function choiceText(c) {
        if (spec.key === "app.default_language")
            return Adm.t("admin.set.lang." + c)
        if (spec.key === "display.contrast")
            return Adm.t("admin.set.contrast." + c)
        if (spec.choicePrefix)
            return Adm.t(spec.choicePrefix + c)
        return String(c)
    }

    Rectangle { Layout.fillWidth: true; Layout.preferredHeight: Adm.hairline; color: Theme.alpha(Theme.line, 0.6) }

    RowLayout {
        spacing: Adm.gap
        Layout.fillWidth: true
        Layout.topMargin: Adm.gapSm
        ColumnLayout {
            spacing: 4
            Layout.fillWidth: true
            AdmText {
                role: "label"
                key: row.spec.labelKey || ""
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
            AdmText {
                role: "caption"
                key: row.spec.descKey || ""
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }
        // compact controls sit at the right
        AdmToggle {
            visible: row.spec.control === "toggle" || row.spec.control === "optional_slider"
            checked: row.spec.control === "toggle" ? row.v === true : (row.v !== null && row.v !== undefined)
            Layout.alignment: Qt.AlignTop
            onToggled: (on) => {
                if (row.spec.control === "toggle")
                    row.setValue(row.spec.key, on)
                else
                    row.setValue(row.spec.key, on ? row.spec.onValue : null)
            }
        }
        AdmSegmented {
            visible: row.spec.control === "choice"
            compact: true
            minSegment: 120
            value: row.v
            options: (row.spec.choices || []).map(c => ({ "value": c, "text": row.choiceText(c) }))
            Layout.alignment: Qt.AlignTop
            onPicked: (c) => row.setValue(row.spec.key, c)
        }
    }

    AdmSlider {
        visible: row.spec.control === "slider" || (row.spec.control === "optional_slider" && row.v !== null && row.v !== undefined)
        Layout.fillWidth: true
        from: row.spec.min !== undefined ? row.spec.min : 0
        to: row.spec.max !== undefined ? row.spec.max : 1
        step: row.spec.step || 0.1
        value: row.v === null || row.v === undefined ? (row.spec.onValue || 0) : row.v
        reversed: row.spec.reversed === true
        mark: typeof row.spec.default === "number" ? row.spec.default : NaN
        format: row.fmt
        leftText: row.spec.reversed ? Adm.t("admin.set.relaxed") : row.fmt(row.spec.min)
        rightText: row.spec.reversed ? Adm.t("admin.set.strict") : row.fmt(row.spec.max)
        onCommitted: (x) => row.setValue(row.spec.key, x)
    }

    RowLayout {
        spacing: Adm.gapSm
        Layout.fillWidth: true
        visible: !row.spec.isDefault || row.mine
        AdmText {
            visible: row.mine
            role: "caption"
            text: row.mine ? Adm.t(row.message.key) + (row.message.detail ? "  (" + row.message.detail + ")" : "") : ""
            color: Adm.tone(row.message.tone)
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
        Item { visible: !row.mine; Layout.fillWidth: true }
        AdmButton {
            visible: !row.spec.isDefault
            compact: true
            kind: "quiet"
            icon: "refresh"
            text: Adm.t("admin.set.reset", { "value": row.spec.control === "toggle" ? Adm.t(row.spec.default ? "admin.common.on" : "admin.common.off")
                                                                               : (row.spec.control === "choice" ? row.choiceText(row.spec.default)
                                                                                                                : (row.spec.default === null ? Adm.t("admin.common.off") : row.fmt(row.spec.default))) })
            onClicked: row.resetValue(row.spec.key)
        }
    }
}
