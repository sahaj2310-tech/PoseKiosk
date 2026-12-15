// Theme - the POSEKIOSK design tokens (docs/UI_DESIGN.md section 3, docs/APP_CONTRACT.md section 3.1).
//
// Every size is in canvas units of the 1337 x 3840 logical surface (KioskCanvas scales the whole surface), every
// colour is sRGB. Components read all of their sizes, colours, fonts and timings from here; nothing else in the
// module hard-codes a screen size or a font family string.
pragma Singleton
import QtQuick
import Posekiosk.Native

QtObject {
    id: theme

    // ------------------------------------------------------------------------------------------------------ canvas
    readonly property int canvasWidth: 1337
    readonly property int canvasHeight: 3840
    /** Zone boundaries on the tower canvas (y from the top): A crown 0-460, B mirror 460-2520, C coach 2520-3320,
        D plinth 3320-3840. */
    readonly property int zoneA: 460
    readonly property int zoneB: 2520
    readonly property int zoneC: 3320
    /** Eye-level band for visitors 1.45-1.85 m tall (live feedback belongs here). */
    readonly property int eyeTop: 620
    readonly property int eyeBottom: 1280
    /** Nothing important above this line (top 6 %) or below zoneC-ish (bottom 15 %). */
    readonly property int safeTop: 230
    readonly property int safeBottom: 3264

    // ---------------------------------------------------------------------------------------------------- contrast
    /** "normal" | "high" - follows Shell.contrast (config display.contrast). High contrast brightens `muted` and
        `edge`, makes glass opaque, switches Halo, sheen and the aurora off and draws the live skeleton thicker. */
    readonly property string contrast: (typeof Shell !== "undefined" && Shell && Shell.contrast === "high") ? "high" : "normal"
    readonly property bool highContrast: contrast === "high"

    // ----------------------------------------------------------------------------------------------------- palette
    // "Midnight Champagne" (2026-12-14): a near-black midnight with a warm undertone, ivory type, champagne-gold and
    // rose-gold accents, pearl-lavender for the target figure, warm smoked glass and fine gold hairlines - calm,
    // premium and easy on the eye on a 79-inch panel. The token names are the contract's (aqua = the primary accent,
    // now champagne gold; coral = the secondary accent, now rose). Every ratio below is WCAG contrast.
    /** Midnight at the top of the backdrop; also the dark label colour on bright fills (>= 9:1 on every accent). */
    readonly property color ink: "#09080D"
    /** The deep aubergine-charcoal at the bottom of the backdrop (the backdrop runs ink -> sky). */
    readonly property color sky: "#18141F"
    /** Opaque inset surface (wells, thumbnails, the plinth chips). */
    readonly property color panel: "#131119"
    /** Decorative hairlines only (dividers, grid lines), never the only edge of something that matters. */
    readonly property color line: "#2A2531"
    /** Edges that carry meaning (tile faces, ghost / glass buttons, panels, progress outlines): antique gold,
        3.6:1 on ink. */
    readonly property color edge: highContrast ? "#B4A486" : "#7A6C55"
    readonly property color text: "#F7F2E8"
    /** Warm stone for secondary text: 9.4:1 on ink. */
    readonly property color muted: highContrast ? "#E1D8C8" : "#BDB2A0"
    /** Primary accent - champagne gold: player 1, positive, progress (11.9:1 on ink). */
    readonly property color aqua: "#E2C285"
    /** Secondary accent - rose: player 2 (9.0:1 on ink). */
    readonly property color coral: "#E7A0B0"
    /** Highlight - pale champagne: celebrations, "new", the light end of a gold gradient. */
    readonly property color lime: "#F3E3BC"
    /** Copper: low scores, "adjust", badges, the play-zone outline. */
    readonly property color amber: "#D08A55"
    /** Target figure - pearl lavender: the goal pose glows over the camera picture (11.0:1 on ink). */
    readonly property color violet: "#C8B6F2"
    /** Deep amethyst: the far end of the rose gradient, the aurora's middle light and the Pose Wall's glass. */
    readonly property color grape: "#7A64B0"
    /** Antique bronze: the far end of the gold gradient. */
    readonly property color orange: "#A8804C"
    /** The stretch highlight on the coach (the muscles a move lengthens): terracotta. */
    readonly property color stretch: "#E08A5C"
    /** Safety warnings only - never used for low scores. */
    readonly property color danger: "#E5484D"
    /** Readable aliases of the two player accents. */
    readonly property color cyan: aqua
    readonly property color pink: coral

    // Derived glass tones (warm smoked glass over midnight, only with alpha; opaque in high contrast).
    readonly property real _glassAlpha: highContrast ? 1.0 : 0.86
    readonly property color glass: Qt.rgba(0.086, 0.075, 0.110, highContrast ? 1.0 : 0.84)  // #16131C
    readonly property color glassTop: Qt.rgba(0.133, 0.118, 0.161, _glassAlpha)      // #221E29
    readonly property color glassBottom: Qt.rgba(0.075, 0.067, 0.094, _glassAlpha)   // #131118
    /** The subtle gold rim of glass that is decoration, not a boundary that matters (those use `edge`). */
    readonly property color glassEdge: Qt.rgba(0.290, 0.251, 0.188, 1.0)              // #4A4030
    /** Light catching the top of a glass card (a hairline and a soft band). */
    readonly property color sheen: highContrast ? "transparent" : Qt.rgba(1, 0.96, 0.88, 0.08)
    /** Halo glows are switched off in high contrast (they lower the edge contrast of what they surround). */
    readonly property real haloScale: highContrast ? 0 : 1
    /** Near-opaque glass for sheets, popovers and tooltips over busy content (the Pose Studio). */
    readonly property color sheetTop: Qt.rgba(0.118, 0.106, 0.145, 0.98)             // #1E1B25
    readonly property color sheetBottom: Qt.rgba(0.063, 0.055, 0.078, 0.98)          // #100E14
    readonly property color textSoft: Qt.rgba(0.969, 0.949, 0.910, highContrast ? 0.95 : 0.84)
    readonly property color track: Qt.rgba(0.153, 0.137, 0.176, 0.95)                // #27232D
    readonly property color scrim: Qt.rgba(0.035, 0.031, 0.051, 0.66)
    // The backdrop light: soft pools of warm gold high, amethyst in the middle, rose low (kept very faint).
    readonly property color auroraA: aqua
    readonly property color auroraB: grape
    readonly property color auroraC: coral

    /** The metallic gradient partner of an accent (buttons, tiles, medallions): gold -> bronze, rose -> amethyst,
        champagne -> gold, lavender -> rose, copper -> rose; anything else blends toward amethyst. */
    function accentEnd(c) {
        if (Qt.colorEqual(c, aqua))
            return orange
        if (Qt.colorEqual(c, coral))
            return grape
        if (Qt.colorEqual(c, lime))
            return aqua
        if (Qt.colorEqual(c, violet))
            return coral
        if (Qt.colorEqual(c, amber))
            return coral
        return mix(c, grape, 0.5)
    }

    // -------------------------------------------------------------------------------------------------------- type
    /** Bundled Pretendard (SIL OFL). Loaded here so the module also works when the application did not register
        the font files itself; the family name comes from the font file, not from a string constant. */
    property FontLoader fontRegular: FontLoader { source: Qt.resolvedUrl("../../assets/fonts/Pretendard-Regular.otf") }
    property FontLoader fontSemiBold: FontLoader { source: Qt.resolvedUrl("../../assets/fonts/Pretendard-SemiBold.otf") }
    property FontLoader fontBlack: FontLoader { source: Qt.resolvedUrl("../../assets/fonts/Pretendard-ExtraBold.otf") }
    readonly property string fontFamily: fontRegular.status === FontLoader.Ready ? fontRegular.name : Qt.application.font.family

    /** Latin text needs more pixels than Hangul for the same legibility at 2-3 m (lower x-height, longer words):
        the two small sizes grow in English. */
    readonly property bool _latin: typeof I18n !== "undefined" && I18n && I18n.language === "en"
    readonly property int textXs: 40        // admin / dev only, never on visitor screens
    /** Meta labels only (brand, privacy mark, step counter, captions): 54 Korean / 60 English. */
    readonly property int textSm: _latin ? 60 : 54
    /** Instructions and body text: 72 Korean / 80 English. */
    readonly property int textMd: _latin ? 80 : 72
    readonly property int textLg: 104
    readonly property int textXl: 160
    readonly property int numeral: 320
    readonly property int regular: 400
    readonly property int semibold: 600
    readonly property int black: 800
    /** Line heights (Text.lineHeight, proportional): headings and one-liners / wrapped body text. */
    readonly property real leadingTight: 1.0
    readonly property real leadingBody: 1.15
    /** OpenType features for numbers that count or tick: tabular figures so digits never jitter sideways. */
    readonly property var tabular: ({ "tnum": 1 })
    /** Tracking (letter spacing) as a fraction of the pixel size: slightly tight for big headings. */
    function tracking(pixelSize) { return pixelSize >= textLg ? -0.012 * pixelSize : (pixelSize >= textMd ? -0.006 * pixelSize : 0) }

    // ----------------------------------------------------------------------------------------------------- metrics
    readonly property int radius: 48
    /** Smaller radii: chips and small badges / inner cards and thumbnails. */
    readonly property int radiusSm: 16
    readonly property int radiusMd: 28
    readonly property int stroke: 6
    readonly property int hairline: 2
    readonly property int gap: 80
    readonly property int tileMinW: 520
    readonly property int tileMinH: 360
    // Spacing scale.
    readonly property int s1: 8
    readonly property int s2: 16
    readonly property int s3: 24
    readonly property int s4: 40
    readonly property int s5: 56
    readonly property int s6: 80
    readonly property int s7: 120
    /** Inner padding of panels and tiles. */
    readonly property int pad: 56
    /** Outer side margin of full-width content on the tower canvas (= s5): content is 1337 - 2 x 56 = 1225 wide. */
    readonly property int margin: s5
    /** Inner inset of text and controls from the edge of a full-width band (= s4): crown text sits at 96. */
    readonly property int inset: s4
    /** Icon stroke in 48-grid units for an icon `size` canvas units tall: about 5 canvas units on screen, between
        2.5 (large icons) and 4 (small ones) grid units, so small glyphs do not turn into hairlines. */
    function iconStroke(size) { return clamp(5 / (Math.max(1, size) / 48), 2.5, 4) }
    /** Pill height for buttons and badges (fits 54 px text with air). */
    readonly property int pillHeight: 132

    // ------------------------------------------------------------------------------------------------------ motion
    readonly property int fast: 160
    readonly property int normal: 280
    readonly property int slow: 420
    readonly property int easing: Easing.OutCubic
    readonly property int easingIn: Easing.InCubic
    readonly property int easingInOut: Easing.InOutCubic
    /** Dwell time of a hand-cursor selection (UI_DESIGN 4). */
    readonly property int dwellMs: 1200
    /** Minimum time a cue stays on screen. */
    readonly property int cueMinMs: 1200
    /** Breathing period of the ghost / calm indicators: 0.5 Hz. */
    readonly property int breatheMs: 2000

    // --------------------------------------------------------------------------------------------------- functions
    function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)) }

    function smoothstep(e0, e1, x) {
        const t = clamp((x - e0) / (e1 - e0), 0, 1)
        return t * t * (3 - 2 * t)
    }

    /** Colour `c` with alpha `a` (0..1). */
    function alpha(c, a) { return Qt.rgba(c.r, c.g, c.b, a) }

    /** Linear mix of two colours in sRGB, t in 0..1. */
    function mix(a, b, t) {
        t = clamp(t, 0, 1)
        return Qt.rgba(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t)
    }

    /** Player colour by slot: 0 = P1 aqua (cyan), 1 = P2 coral (pink), anything else muted. */
    function playerColor(slot) { return slot === 0 ? aqua : (slot === 1 ? coral : muted) }

    /** Score colour, amber (low) to aqua (high), interpolated in OKLCH: perceived lightness and chroma stay even,
        so the ring is equally luminous at every score and the middle is a clean lime instead of the muddy
        grey-green of an RGB mix or the neon green of an HSL mix. */
    function scoreColor(score01) {
        const t = smoothstep(0.35, 0.92, score01)
        const a = _amberLch, b = _aquaLch
        return _fromOklch(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)
    }

    // OKLab helpers (Bjorn Ottosson's matrices), used by scoreColor.
    readonly property var _amberLch: _toOklch(amber)
    readonly property var _aquaLch: _toOklch(aqua)
    function _lin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4) }
    function _gam(c) { c = clamp(c, 0, 1); return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055 }
    function _toOklch(c) {
        const r = _lin(c.r), g = _lin(c.g), b = _lin(c.b)
        const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
        const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
        const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
        const L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
        const A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
        const B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        return [L, Math.sqrt(A * A + B * B), Math.atan2(B, A)]
    }
    function _fromOklch(L, C, h) {
        const A = C * Math.cos(h), B = C * Math.sin(h)
        const l = Math.pow(L + 0.3963377774 * A + 0.2158037573 * B, 3)
        const m = Math.pow(L - 0.1055613458 * A - 0.0638541728 * B, 3)
        const s = Math.pow(L - 0.0894841775 * A - 1.2914855480 * B, 3)
        return Qt.rgba(_gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                       _gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                       _gam(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s), 1.0)
    }

    /** Translated text for `key`. Reading I18n.revision makes every binding that calls tr() re-evaluate when the
        language changes. */
    function tr(key) {
        if (!key)
            return ""
        return I18n.revision >= 0 ? I18n.t(key) : I18n.t(key)
    }

    /** Fire a UI tone through the Audio service when one is registered (no-op otherwise). */
    function tone(name) {
        if (!name)
            return
        if (typeof Audio !== "undefined" && Audio && Audio.play)
            Audio.play(name)
    }

    /** URL of a bundled SVG icon (posekiosk/app/assets/icons/<name>.svg). */
    function iconUrl(name) { return Qt.resolvedUrl("../../assets/icons/" + name + ".svg") }
}
