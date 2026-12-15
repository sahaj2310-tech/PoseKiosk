// Adm - design tokens of the administrator area, on top of the Posekiosk Theme (same palette, fonts and motion).
//
// The administrator stands at the screen (or sits at the landscape dev monitor), so text may be smaller than on
// visitor screens - never below 36 canvas units (UI_DESIGN 7). Sizes are canvas units; colours are Theme colours.
pragma Singleton
import QtQuick
import Posekiosk
import Posekiosk.Native

QtObject {
    // ------------------------------------------------------------------------------------------------------ type
    readonly property int caption: 36
    readonly property int body: 40
    readonly property int label: 44
    readonly property int heading: 56
    readonly property int title: 80
    readonly property int stat: 96
    readonly property int hero: 140

    // --------------------------------------------------------------------------------------------------- metrics
    readonly property int pad: 48
    readonly property int gap: 32
    readonly property int gapSm: 20
    readonly property int radius: 36
    readonly property int radiusSm: 22
    readonly property int control: 96
    readonly property int controlSm: 80
    readonly property int hairline: 2

    // --------------------------------------------------------------------------------------------------- colours
    readonly property color ok: Theme.aqua
    readonly property color warn: Theme.amber
    readonly property color bad: Theme.danger
    readonly property color info: Theme.violet
    readonly property color sub: Theme.muted
    /** Faint lavender for disabled marks and placeholder strokes (Theme.muted at 55 %). */
    readonly property color faint: Theme.alpha(Theme.muted, 0.55)
    /** Recessed wells inside cards (charts, logs, previews): the night ink at 55 %. */
    readonly property color well: Theme.alpha(Theme.ink, 0.55)
    readonly property color rowHover: Qt.rgba(1, 1, 1, 0.045)
    readonly property color rowSelected: Theme.alpha(Theme.aqua, 0.10)
    /** Per-category colours of exercises (neck, shoulder, trunk, hip, leg, balance, full body). */
    readonly property var categoryColors: ({ "neck": Theme.aqua, "shoulder": "#8FA9C9", "trunk": Theme.violet,
                                             "hip": Theme.coral, "leg": Theme.amber, "balance": Theme.lime,
                                             "full": Theme.muted })
    /** Colours of the engine's pipeline stages (StageBar), in order. */
    readonly property var stageColors: [Theme.aqua, "#8FA9C9", Theme.violet, "#C99BC0", Theme.coral, Theme.amber,
                                        Theme.lime, "#A89CC4"]

    /** Colour of a status or tone word: ok/pass/success, warn/insufficient, bad/fail/error, info. */
    function tone(name) {
        if (name === "ok" || name === "pass" || name === "success" || name === "good")
            return ok
        if (name === "warn" || name === "insufficient" || name === "usable")
            return warn
        if (name === "bad" || name === "fail" || name === "error" || name === "poor" || name === "failed")
            return bad
        if (name === "info")
            return info
        return sub
    }

    /** Catalogue text; reading I18n.revision makes calling bindings follow a language switch. */
    function t(key, args) {
        if (!key)
            return ""
        return I18n.revision >= 0 ? (args === undefined || args === null ? I18n.t(key) : I18n.t(key, args)) : ""
    }
    /** Catalogue text when the key exists, else `fallback` (names that come from data, e.g. session modes). */
    function tk(key, fallback) { return I18n.revision >= 0 && I18n.has(key) ? I18n.t(key) : fallback }
    /** {ko, en} mapping in the current language. */
    function pick(m) { return I18n.revision >= 0 ? I18n.pick(m) : "" }

    /** Number with fixed decimals, "-" for missing values. */
    function num(v, digits) {
        if (v === undefined || v === null || isNaN(v))
            return "-"
        return Number(v).toFixed(digits === undefined ? 0 : digits)
    }
    /** A camera mode in plain words: "NV12 960×540@30 s0" -> "960×540, 30 fps" (`withFormat`: "... · NV12", to tell
     *  modes apart in a list); the raw text when it does not parse. */
    function modeText(raw, withFormat) {
        const s = String(raw || "")
        const m = s.match(/(\d+)\s*[x×]\s*(\d+)\s*@\s*([\d.]+)/)
        if (!m)
            return s
        const plain = t("admin.cam.mode_plain", { "w": m[1], "h": m[2], "fps": Math.round(Number(m[3])) })
        const fmt = s.match(/^\s*([A-Z0-9]{3,5})\s/)
        return withFormat && fmt ? plain + "  ·  " + fmt[1] : plain
    }
    /** Seconds as m:ss. */
    function clock(seconds) {
        const s = Math.max(0, Math.round(seconds))
        const m = Math.floor(s / 60)
        const r = s % 60
        return m + ":" + (r < 10 ? "0" : "") + r
    }
}
