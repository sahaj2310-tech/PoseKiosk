// JoinScreen - the mirror fades in; "raise a hand above your head to start!" with a ring filling around the head of
// whoever holds the gesture (UI_DESIGN 6.3). Nobody has chosen a language yet, so every line is in both (the current
// language first, the other under it, smaller). Zone C keeps the gesture permanently on show (StrikeAPose, R7 12);
// a small floor map with everyone in view sits in the mirror's lower corner, the visitor marked "나 / You".
//
// Two other ways in:
// * hands-free (for anyone who cannot raise a hand): one person standing still on the footprints, facing the screen,
//   is engaged after 3 s (session flow); an outline fills around their body while they wait, with the line
//   "가만히 서 있으면 3초 뒤에 시작해요";
// * touch, only on a kiosk that has a touch screen (Shell.hasTouch): "눌러서 시작" for a companion standing at the
//   screen - it stays 3 s after the zone empties, so the person who walks up to tap still finds it.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi

ScreenBase {
    id: screen

    readonly property rect m: layout ? layout.mirror : Qt.rect(56, 460, 1225, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property bool wide: layout ? layout.landscape : false

    mirrorRect: m
    mirrorFocus: "zone"
    joinRing: true
    showSkeleton: false

    readonly property real progress: {
        let p = 0
        const pp = Kiosk.people
        for (let i = 0; i < pp.length; i++)
            if (pp[i].inZone)
                p = Math.max(p, pp[i].joinProgress)
        return p
    }
    /** The person the flow speaks to: the one waiting to start hands-free, else whoever stands in the zone nearest
        the footprints. */
    readonly property int youTrack: {
        const still = Session.extra.stillTrack
        if (still >= 0)
            return still
        const z = Kiosk.zone, pp = Kiosk.people
        const xc = 0.5 * (z.xMin + z.xMax), zc = 0.5 * (z.zMin + z.zMax)
        let best = -1, bestD = 1e9
        for (let i = 0; i < pp.length; i++) {
            if (!pp[i].inZone || pp[i].engaged)
                continue
            const d = Math.abs(pp[i].x - xc) + Math.abs(pp[i].z - zc)
            if (d < bestD) { bestD = d; best = pp[i].trackId }
        }
        return best
    }
    readonly property real still: Session.extra.stillProgress

    // ================================================================================================ crown
    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: ""
    }
    SessionUi.BiLine {
        id: joinTitle
        objectName: "joinTitle"
        x: crown.x + Theme.margin + Theme.inset
        width: crown.width - 2 * (Theme.margin + Theme.inset)
        y: crown.y + Math.max(150, crown.height - height - Theme.s5)
        key: screen.progress > 0.05 ? "join.hold" : "join.title"
        // A title that fits one line is set large; one that needs two (the English one) - and any title in landscape,
        // where the crown is only 420 tall - at the instruction size, so that two lines and the other language still
        // end above the mirror / the gesture card.
        size: screen.wide || titleFit.advanceWidth > width * 0.97 ? Theme.textMd : Theme.textLg
        minimumSize: Theme.textMd
        ratio: 0.62
        horizontalAlignment: Text.AlignLeft
        // Korean fits one line; the English title ("Raise a hand above your head to start!") needs two even at the
        // minimum size (one line elided it).
        maxLines: 2
        otherMaxLines: 2
    }
    TextMetrics {
        id: titleFit
        text: joinTitle.primary
        font.family: Theme.fontFamily
        font.weight: Theme.black
        font.pixelSize: Theme.textLg
    }

    // ================================================================================================ zone C
    // The gesture card: on the tower one row (the hand in its ring, then the words) across zone C; in landscape the
    // information column holds the card at its natural height and the floor map under it.
    /** Landscape: the floor map's least height under the card (the card keeps the rest, so both languages fit it). */
    readonly property real mapMinH: 520
    readonly property rect area: wide ? Qt.rect(layout.infoX, 440, layout.infoW, layout.h - 440 - 300 - Theme.s4)
                                      : Qt.rect(c.x + Theme.margin, c.y + Theme.s4, c.width - 2 * Theme.margin,
                                                c.height - Theme.s4 - Theme.s3)
    Panel {
        id: card
        x: screen.area.x
        y: screen.area.y
        width: screen.area.width
        height: screen.wide ? Math.min(screen.area.height - screen.mapMinH - Theme.s4, cardBody.implicitHeight + 2 * padding)
                            : Math.min(screen.area.height, Math.max(cardBody.implicitHeight, ringBox.height) + 2 * padding)
        accent: Theme.aqua
        accentStrength: 0.6 + 0.4 * screen.progress
        Item {
            id: cardBody
            anchors.fill: parent
            implicitHeight: screen.wide ? ringBox.height + Theme.s4 + words.implicitHeight : words.implicitHeight
            Item {
                id: ringBox
                // Sized from the card's width (never from a squashed height).
                width: screen.wide ? Math.min(200, parent.width * 0.4) : Math.min(260, parent.width * 0.24)
                height: width
                x: screen.wide ? (parent.width - width) / 2 : 0
                y: screen.wide ? 0 : (parent.height - height) / 2
                RingArc {
                    anchors.fill: parent
                    progress: screen.progress
                    thickness: 14
                    color: Theme.aqua
                    trackColor: Theme.alpha(Theme.aqua, 0.18)
                }
                Icon {
                    id: hand
                    anchors.centerIn: parent
                    size: parent.width * 0.6
                    name: "hand_raised"
                    color: Theme.aqua
                    SequentialAnimation on anchors.verticalCenterOffset {
                        loops: Animation.Infinite
                        running: screen.visible && card.visible
                        NumberAnimation { from: 12; to: -16; duration: 900; easing.type: Easing.OutCubic }
                        PauseAnimation { duration: 700 }
                        NumberAnimation { from: -16; to: 12; duration: 700; easing.type: Easing.InOutSine }
                    }
                }
            }
            Column {
                id: words
                x: screen.wide ? 0 : ringBox.width + Theme.s5
                width: parent.width - x
                y: screen.wide ? ringBox.height + Theme.s4 : (parent.height - height) / 2
                spacing: Theme.s3
                SessionUi.BiLine {
                    objectName: "joinGestureLabel"
                    width: parent.width
                    key: "join.gesture_label"
                    size: Theme.textMd
                    color: Theme.aqua
                    horizontalAlignment: screen.wide ? Text.AlignHCenter : Text.AlignLeft
                }
                SessionUi.BiLine {
                    objectName: "joinGestureSub"
                    width: parent.width
                    key: "join.sub"
                    size: Theme.textMd
                    weight: Theme.semibold
                    color: Theme.textSoft
                    maxLines: 3
                    horizontalAlignment: screen.wide ? Text.AlignHCenter : Text.AlignLeft
                }
            }
        }
    }

    // Where to stand: on the tower a small floor map in the mirror's lower left corner (the feet are in the middle);
    // in landscape under the card, as tall as the column allows.
    ZoneMap {
        id: map
        readonly property real side: Math.round(Math.min(420, screen.m.width * 0.34))
        // Top and height from the card and the area only (neither reads the other: no binding loop while the window
        // changes between the tower and the landscape layout).
        readonly property real mapTop: screen.wide ? card.y + card.height + Theme.s4
                                                : screen.m.y + screen.m.height - Math.round(side * 0.86) - Theme.s3
        x: screen.wide ? screen.area.x : screen.m.x + Theme.s3
        y: mapTop
        width: screen.wide ? screen.area.width : side
        height: screen.wide ? Math.max(screen.mapMinH, screen.area.y + screen.area.height - mapTop) : Math.round(side * 0.86)
        people: Kiosk.people
        zone: Kiosk.zone
        youTrackId: screen.youTrack
        target: ({ "x": 0.5 * (Kiosk.zone.xMin + Kiosk.zone.xMax), "z": 0.5 * (Kiosk.zone.zMin + Kiosk.zone.zMax) })
        extentX: 4.4
        depthMax: 4.2
        hfovDeg: 75
    }

    // ================================================================================================ hands-free
    // The person waiting on the footprints: an outline fills around their body in the mirror, and one line says why.
    readonly property var stillPerson: {
        const pp = Kiosk.people, t = Session.extra.stillTrack
        for (let i = 0; i < pp.length; i++)
            if (pp[i].trackId === t)
                return pp[i]
        return null
    }
    ProgressOutline {
        id: outline
        objectName: "stillOutline"
        readonly property rect r: screen.stillPerson && screen.stillPerson.bw > 1
                                  ? MirrorMap.mapRect(Qt.rect(screen.stillPerson.bx, screen.stillPerson.by,
                                                              screen.stillPerson.bw, screen.stillPerson.bh), -1)
                                  : Qt.rect(0, 0, 0, 0)
        readonly property real pad: Theme.s3
        x: Math.max(screen.m.x + 4, r.x - pad)
        y: Math.max(screen.m.y + 4, r.y - pad)
        width: Math.min(screen.m.x + screen.m.width - 4, r.x + r.width + pad) - x
        height: Math.min(screen.m.y + screen.m.height - 4, r.y + r.height + pad) - y
        progress: r.width > 1 ? screen.still : 0
        radius: Theme.radius
        lineWidth: 10
        color: Theme.aqua
        opacity: screen.still > 0.04 ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
    }
    Rectangle {
        id: stillPill
        objectName: "stillLine"
        x: screen.m.x + (screen.m.width - width) / 2
        // At the top of the mirror when that is above the waiting person; else (a tall or near visitor, landscape)
        // just under the head, at the chest - never over the face (at eye level it lay across it).
        y: {
            const top = screen.m.y + Theme.s4
            const r = outline.r
            if (r.width <= 1 || top + height + Theme.s2 <= r.y)
                return top
            return Math.min(r.y + r.height * 0.22, screen.m.y + screen.m.height - height - Theme.s4)
        }
        width: Math.min(screen.m.width - 2 * Theme.s4, stillText.implicitWidth + 2 * Theme.s5)
        height: stillText.height + 2 * Theme.s3
        radius: Math.min(height / 2, Theme.radius)
        color: Theme.alpha(Theme.ink, 0.78)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.aqua, 0.7)
        opacity: screen.still > 0.04 && screen.progress < 0.05 ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        Label {
            id: stillText
            x: Theme.s5
            width: Math.min(implicitWidth, screen.m.width - 2 * Theme.s4 - 2 * Theme.s5)
            anchors.verticalCenter: parent.verticalCenter
            horizontalAlignment: Text.AlignHCenter
            role: "instruction"
            key: "session.join.still_start"
            color: Theme.text
        }
    }

    // ================================================================================================ touch
    // Touch / mouse start for a companion (the engine's `engage` for the person in the zone) - only on a kiosk with a
    // touch screen; it stays 3 s after the zone empties.
    readonly property bool someoneInZone: {
        const pp = Kiosk.people
        for (let i = 0; i < pp.length; i++)
            if (pp[i].inZone && !pp[i].engaged)
                return true
        return false
    }
    property bool touchShown: false
    onSomeoneInZoneChanged: {
        if (someoneInZone) {
            touchLinger.stop()
            touchShown = true
        } else if (touchShown) {
            touchLinger.restart()
        }
    }
    Component.onCompleted: touchShown = someoneInZone
    Timer {
        id: touchLinger
        interval: 3000
        onTriggered: screen.touchShown = false
    }
    Column {
        objectName: "joinTouch"
        x: screen.m.x + screen.m.width - width - Theme.s3
        y: screen.m.y + screen.m.height - height - Theme.s4
        width: Math.min(screen.m.width - map.width - 3 * Theme.s3, 760)
        spacing: Theme.s2
        visible: Shell.hasTouch && opacity > 0.01
        opacity: Shell.hasTouch && screen.touchShown && screen.progress < 0.05 ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        PillButton {
            anchors.horizontalCenter: parent.horizontalCenter
            text: (I18n.revision, I18n.t("session.join.touch"))
            textSize: Theme.textMd
            icon: "check"
            kind: "glass"
            accent: Theme.aqua
            dwellEnabled: false
            onClicked: Session.engage(-1)
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            role: "instruction"
            key: "session.join.companion_tap"
            style: Text.Outline
            styleColor: Theme.alpha(Theme.ink, 0.5)
        }
    }
}
