// SurveyScreen - "오늘 어땠나요?" with five large stars at eye level, selectable by hand cursor (dwell), touch or mouse;
// skippable, times out after a few seconds (UI_DESIGN 6.10). Below the stars the visitor sees themselves pointing in
// the mirror (on the tower it fills the lower half of the panel, so the screen stays a mirror rather than a form).
// The stars fill the pointing area left to right (the simulator aims at the same centres,
// posekiosk.app.sim.survey_star_centre).
import QtQuick
import Posekiosk
import Posekiosk.Native

ScreenBase {
    id: screen

    readonly property int rating: Kiosk.session.surveyRating
    readonly property rect b: layout ? layout.body : Qt.rect(60, 460, 1217, 2060)
    readonly property real eye: layout ? layout.eyeTop : 620

    // Tower / portrait: from below the skip button down to the end of the coach zone; landscape: the left half.
    readonly property real mirrorTop: skip.y + skip.height + Theme.s6
    readonly property real mirrorBottom: layout ? layout.coach.y + layout.coach.height : 3320
    mirrorRect: !layout || layout.landscape || mirrorBottom - mirrorTop < 700
                ? (layout ? layout.miniMirror : Qt.rect(338, 2540, 660, 760))
                : Qt.rect(screen.lw / 2 - Math.min(980, (mirrorBottom - mirrorTop) * 0.55) / 2, mirrorTop,
                          Math.min(980, (mirrorBottom - mirrorTop) * 0.55), mirrorBottom - mirrorTop)
    mirrorOpacity: rating > 0 ? 0.5 : 0.95
    showSkeleton: true
    pointArea: Qt.rect(stars.x, stars.y, stars.width, stars.height)

    TopBar {
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: (I18n.revision, I18n.t("survey.title"))
    }

    Label {
        id: hint
        x: screen.b.x
        width: screen.b.width
        // At eye level, but never inside the crown (the landscape crown reaches below the eye line).
        y: Math.max(screen.eye - 80, (layout ? layout.crown.y + layout.crown.height : 460) + Theme.s3)
        horizontalAlignment: Text.AlignHCenter
        key: screen.rating > 0 ? "survey.thanks" : "survey.hint"
        size: screen.rating > 0 ? Theme.textLg : Theme.textMd
        weight: Theme.black
        color: screen.rating > 0 ? Theme.aqua : Theme.text
    }

    StarRow {
        id: stars
        x: screen.b.x + (screen.b.width - width) / 2
        y: Math.max(screen.eye + 120, hint.y + 120 + Theme.s5)
        count: 5
        interactive: screen.rating === 0
        value: screen.rating
        spacing: Theme.s4
        starSize: Math.min(210, (screen.b.width - 4 * Theme.s4) / 5)
        onSelected: (n) => Kiosk.choose("star" + n)
    }

    Label {
        x: screen.b.x
        width: screen.b.width
        y: stars.y + stars.height + Theme.s5
        horizontalAlignment: Text.AlignHCenter
        key: screen.rating > 0 ? "survey.star" + screen.rating : ""
        color: Theme.amber
        size: Theme.textLg
        weight: Theme.black
    }

    // Skipping, with the time left running down in the pill's left end (the survey moves on by itself).
    PillButton {
        id: skip
        objectName: "surveySkip"
        x: screen.b.x + (screen.b.width - width) / 2
        y: stars.y + stars.height + Theme.s7 + Theme.s6
        width: Math.max(480, implicitWidth + 1.2 * height)
        text: (I18n.revision, I18n.t("survey.skip"))
        textSize: Theme.textMd
        kind: "ghost"
        accent: Theme.muted
        visible: screen.rating === 0
        onClicked: Kiosk.choose("skip")
        RingArc {
            objectName: "surveyCountdown"
            x: 14
            y: 14
            width: parent.height - 28
            height: width
            progress: Math.max(0, 1 - Kiosk.session.stageProgress)
            thickness: 7
            color: Theme.alpha(Theme.muted, 0.9)
            trackColor: Theme.alpha(Theme.text, 0.10)
            capDot: false
            glow: false
        }
    }
}
