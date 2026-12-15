// NoticeScreen - privacy promise and a short body check (6-8 s) while the engine measures the visitor; no buttons
// (UI_DESIGN 6.5). The measurement shows as a ProgressBadge (segments filling around a person glyph, "몸 재는 중" - no
// percentage, so it does not read as a score) in a column beside the body at eye level, on whichever side covers no
// head and no arm; the one instruction ("편하게 서서 팔을 내려 주세요", or a concrete request) is a banner across the top
// of the mirror, above the head, so the whole body - feet included - stays in view. Nothing covers the face.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi
import "../../session/qml/hud.js" as Hud

ScreenBase {
    id: screen

    readonly property real progress: Kiosk.session.stageProgress
    /** The body check's concrete request (too close / too far / not fully visible), "" when all is well. */
    readonly property string hint: Kiosk.session.bodyHint
    readonly property bool two: Kiosk.playerCount >= 2
    readonly property rect m: layout ? layout.mirror : Qt.rect(56, 460, 1225, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property bool wide: layout ? layout.landscape : false
    readonly property color tone: hint.length > 0 ? Theme.amber : (progress >= 1 ? Theme.aqua : Theme.violet)

    mirrorRect: m
    mirrorOpacity: 1
    showSkeleton: true
    pointArea: actions.handReach ? actions.pointRect : Qt.rect(0, 0, 0, 0)

    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: (I18n.revision, I18n.t("notice.title"))
        Row {
            spacing: Theme.s2
            Repeater {
                id: badges
                model: Kiosk.players
                PlayerBadge {
                    required property var modelData
                    slot: modelData.slot
                    nickname: modelData.nickname
                    textSize: Theme.textSm
                    maxWidth: (crown.trailingRoom - Theme.s2 * (badges.count - 1)) / Math.max(1, badges.count)
                }
            }
        }
    }

    SessionUi.SessionActions {
        id: actions
        area: layout ? layout.crown : Qt.rect(0, 0, 1337, 460)
    }

    // ------------------------------------------------------------------------ the measurement, beside the body
    // A column at eye level on the side that covers no head and no arm (re-checked a few times a second; it glides).
    readonly property real colW: Math.round(Math.min(360, m.width * 0.3))
    /** The column's top: eye level, and never under the banner (a two-line English request reaches below it). */
    readonly property real colTop: Math.max(eye, banner.y + banner.height + Theme.s3)
    // Eye level beside the body first; when two people fill the picture (both columns cover a head or an arm), the
    // badge - read at rest, not while moving - goes to the bottom of the mirror, between or beside the legs.
    readonly property real colBottom: m.y + m.height - (colW + 140) - Theme.s4
    readonly property var spots: [Qt.rect(m.x + m.width - colW - Theme.s3, colTop, colW, colW + 140),
                                  Qt.rect(m.x + Theme.s3, colTop, colW, colW + 140),
                                  Qt.rect(m.x + (m.width - colW) / 2, colBottom, colW, colW + 140),
                                  Qt.rect(m.x + m.width - colW - Theme.s3, colBottom, colW, colW + 140),
                                  Qt.rect(m.x + Theme.s3, colBottom, colW, colW + 140)]
    property int spotIndex: 0
    function relayout() {
        const avoid = []
        for (let s = 0; s < 2; s++) {
            avoid.push(Hud.grow(MirrorMap.headRect(s), Theme.s3))
            avoid.push(Hud.armRegion(MirrorMap.bodyRect(s)))
            const b = MirrorMap.bodyRect(s)  // the legs count too (only the bottom spots can meet them)
            if (b.width > 1)
                avoid.push(Qt.rect(b.x, b.y + b.height * 0.55, b.width, b.height * 0.45))
        }
        const i = Hud.leastCoveringIndex(spots, avoid)
        if (i >= 0 && i !== spotIndex
                && Hud.cost(spots[spotIndex], avoid) > Hud.cost(spots[i], avoid) + 2000)
            spotIndex = i
    }
    Timer {
        interval: 300
        repeat: true
        running: screen.visible
        triggeredOnStart: true
        onTriggered: screen.relayout()
    }
    ProgressBadge {
        id: badge
        objectName: "noticeBadge"
        readonly property rect spot: screen.spots[screen.spotIndex]
        x: spot.x + (spot.width - width) / 2
        y: spot.y
        Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Behavior on y { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        size: screen.colW - Theme.s4
        progress: screen.progress
        done: screen.progress >= 1
        glyph: screen.two ? "persons" : "person"
        color: screen.hint.length > 0 ? Theme.amber : Theme.violet
        caption: (I18n.revision, I18n.t(screen.progress >= 1 ? "notice.done" : "session.notice.measuring"))
    }

    // ------------------------------------------------------------------------ the one instruction, above the head
    Rectangle {
        id: banner
        objectName: "noticeBanner"
        x: screen.m.x + (screen.m.width - width) / 2
        y: screen.m.y + Theme.s4
        width: Math.min(screen.m.width - 2 * Theme.s4, bannerRow.implicitWidth + 2 * Theme.s5)
        height: Math.max(176, bannerRow.implicitHeight + Theme.s5)
        radius: Math.min(height / 2, Theme.radius * 2)
        color: Theme.alpha(Theme.ink, 0.78)
        border.width: Theme.hairline
        border.color: Theme.alpha(screen.tone, 0.55)
        Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Row {
            id: bannerRow
            anchors.centerIn: parent
            spacing: Theme.s4
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: 128
                height: 128
                radius: 64
                color: screen.tone
                Behavior on color { ColorAnimation { duration: Theme.normal } }
                Icon {
                    anchors.centerIn: parent
                    name: screen.hint === "notice.too_close" ? "step_back"
                          : screen.hint === "notice.too_far" ? "step_forward"
                          : screen.hint.length > 0 ? "eye_off"
                          : screen.progress >= 1 ? "check" : (screen.two ? "persons" : "person")
                    size: 80
                    color: Theme.ink
                    weight: 3.2
                }
            }
            Column {
                anchors.verticalCenter: parent.verticalCenter
                // the longest line the banner can hold beside its disc; longer requests wrap onto a second line
                readonly property real maxText: screen.m.width - 2 * Theme.s4 - 2 * Theme.s5 - 128 - Theme.s4
                TextMetrics {
                    id: mainMetrics
                    font: mainText.font
                    text: mainText.text
                }
                Label {
                    id: mainText
                    // One line while the request fits beside the disc; a longer one (English) wraps onto a second
                    // line at the same size rather than shrinking or running past the banner.
                    width: Math.min(mainMetrics.advanceWidth + 8, parent.maxText)
                    role: "instruction"
                    key: screen.hint.length > 0 ? screen.hint
                         : screen.progress >= 1 ? "notice.done" : (screen.two ? "session.notice.two" : "notice.stand")
                    weight: Theme.black
                    color: screen.hint.length > 0 ? Theme.amber : Theme.text
                    lineHeight: Theme.leadingTight
                }
            }
        }
    }

    // Privacy promise in the coach zone: three icon chips and the safety line.
    Panel {
        x: screen.c.x + Theme.margin
        y: screen.c.y + Theme.s5
        width: screen.c.width - 2 * Theme.margin
        height: Math.min(screen.c.height - Theme.s6, privacyCol.implicitHeight + 2 * padding)
        accent: Theme.violet
        accentStrength: 0.5
        Column {
            id: privacyCol
            width: parent.width
            spacing: Theme.s4
            Repeater {
                model: [{ "i": "eye_off", "k": "notice.privacy_video" }, { "i": "check", "k": "notice.privacy_score" },
                        { "i": "person", "k": "notice.privacy_anon" }]
                Row {
                    required property var modelData
                    spacing: Theme.s4
                    Rectangle {
                        anchors.verticalCenter: parent.verticalCenter
                        width: 112; height: 112; radius: 56
                        color: Theme.alpha(Theme.violet, 0.12)
                        border.width: 3
                        border.color: Theme.alpha(Theme.violet, 0.55)
                        Icon { anchors.centerIn: parent; size: 68; name: modelData.i; color: Theme.violet }
                    }
                    Label {
                        anchors.verticalCenter: parent.verticalCenter
                        width: privacyCol.width - 112 - Theme.s4
                        key: modelData.k
                        size: Theme.textMd
                        weight: Theme.semibold
                    }
                }
            }
            Label {
                width: parent.width
                topPadding: Theme.s2
                key: "notice.caution"
                color: Theme.muted
            }
        }
    }
}
