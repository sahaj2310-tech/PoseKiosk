// MenuScreen - three stacked DwellTiles at eye level (course, duel, pose wall) and two pills right under them
// (language, stop); below that the visitor sees themselves pointing in a mirror (UI_DESIGN 6.4).
// The tiles fill the top 80 % of the pointing area in three equal bands (the simulator aims at the same centres,
// posekiosk.app.sim.menu_tile_centre); the pills sit 80 units below the last tile, in the bottom 20 %. The one
// instruction ("손을 올려 고르고 잠시 멈춰 주세요") sits right above the tiles, at the instruction size.
//   stage "menu"    - the three modes. The duel tile with one player says "친구를 불러요"; choosing it waits 10 s for a
//                     second join: the mirror then shows everyone in the zone with the join ring around their heads,
//                     and an "add a friend" pill engages the person standing there (dwell; touch / mouse - the
//                     companion's tap hint only on a kiosk with a touch screen, kept 3 s after the zone empties).
//   stage "courses" - several courses are offered (content.default_course_ids): one tile per course in the same
//                     bands, each with its length as a badge ("90초", "3분"); "back" returns to the modes.
import QtQuick
import Posekiosk
import Posekiosk.Native

ScreenBase {
    id: screen

    readonly property string stage: Kiosk.session.stage
    readonly property bool picking: stage === "courses"
    readonly property int waitFriend: Kiosk.session.waitFriend
    readonly property bool needFriend: Kiosk.playerCount < 2
    readonly property var choices: Kiosk.session.courseChoices

    readonly property bool wide: layout ? layout.landscape : false
    readonly property real eye: layout ? layout.eyeTop : 620
    /** Tile height and the gap between tiles (tower). */
    readonly property real tileH: 400
    readonly property real tileGap: Theme.gap
    // Tower / portrait: the tiles start at eye level; the pointing area holds them in its top 80 % and the pills in
    // the bottom 20 %. Landscape: the whole information column between title and plinth.
    readonly property rect area: !layout ? Qt.rect(56, 580, 1225, 1800)
                                         : wide ? Qt.rect(layout.infoX, 520, layout.infoW, layout.h - 520 - 300)
                                                : Qt.rect(layout.body.x, eye - tileGap / 2, layout.body.width,
                                                          3 * (tileH + tileGap) / 0.8)
    // A short zone B (re-flowed portrait) packs the tiles tighter so they keep a usable height.
    readonly property real span: 0.8
    readonly property real band: area.height * span / 3
    readonly property real gapY: wide ? Theme.s3 : tileGap
    readonly property real stackBottom: area.y + area.height * span - gapY / 2

    // The visitor pointing, under the pills (tower); the landscape mirror stays as the layout has it.
    mirrorRect: !layout || wide ? (layout ? layout.miniMirror : Qt.rect(338, 2540, 660, 760))
                : Qt.rect(screen.lw / 2 - mirrorW / 2, pills.y + pills.height + Theme.s5, mirrorW, mirrorH)
    readonly property real mirrorH: Math.max(400, (layout ? layout.plinth.y : 3320) - Theme.s4 - (pills.y + pills.height + Theme.s5))
    readonly property real mirrorW: Math.min(layout ? layout.body.width : 1225, Math.round(mirrorH * 0.78))
    mirrorOpacity: 0.95
    mirrorFocus: waitFriend > 0 ? "all" : "players"
    joinRing: waitFriend > 0
    showSkeleton: true
    pointArea: area

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    function tr(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    /** "90초" / "3분": a course's length for its badge (under two minutes in seconds, to the nearest 10). */
    function duration(c) {
        const s = Number(c.duration_s || c.seconds || 0)
        if (s <= 0)
            return ""
        return s < 120 ? tr("session.menu.dur_s", { "n": Math.round(s / 10) * 10 })
                       : tr("session.menu.dur_min", { "n": Math.max(1, Math.round(s / 60)) })
    }

    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: screen.tr(screen.picking ? "session.menu.pick_course" : "menu.title")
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

    // ------------------------------------------------------------------ the instruction, right above the tiles
    Label {
        id: hint
        objectName: "menuHint"
        x: layout ? layout.body.x : Theme.margin
        width: layout ? layout.body.width : 1225
        // Its bottom stays above the first tile: a two-line instruction (English) rises into the crown's free lower
        // edge instead of running under the tile (the second line was hidden behind it).
        y: screen.wide ? 430 : Math.max((layout ? layout.crown.y + layout.crown.height : 460) - 60,
                                        screen.area.y + screen.gapY / 2 - height - Theme.s2)
        horizontalAlignment: Text.AlignHCenter
        role: "instruction"
        key: screen.waitFriend > 0 ? "session.menu.friend_hint" : "menu.hint"
        color: screen.waitFriend > 0 ? Theme.coral : Theme.textSoft
        lineHeight: Theme.leadingTight
        opacity: welcome.open ? 0 : 1
        Behavior on opacity { NumberAnimation { duration: Theme.fast } }
    }

    // ------------------------------------------------------------------ the three modes
    Item {
        id: modes
        anchors.fill: parent
        opacity: screen.picking ? 0 : 1
        visible: opacity > 0.01
        enabled: !screen.picking
        Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

        Repeater {
            model: [
                { "name": "course", "icon": "stretch", "accent": Theme.aqua, "title": "menu.course.title", "sub": "menu.course.sub" },
                { "name": "duel", "icon": "duel", "accent": Theme.coral, "title": "menu.duel.title", "sub": "menu.duel.sub" },
                { "name": "wall", "icon": "wall", "accent": Theme.violet, "title": "menu.wall.title", "sub": "menu.wall.sub" }
            ]
            DwellTile {
                required property var modelData
                required property int index
                readonly property bool oneCourse: modelData.name === "course" && screen.choices && screen.choices.length === 1
                x: screen.area.x
                y: screen.area.y + index * screen.band + screen.gapY / 2
                width: screen.area.width
                height: screen.band - screen.gapY
                title: screen.tr(modelData.title)
                subtitle: modelData.name === "duel" && screen.waitFriend > 0
                          ? screen.tr("menu.duel.waiting", { "seconds": screen.waitFriend })
                          : modelData.name === "duel" && !screen.needFriend
                            ? screen.tr("session.menu.players_two")
                            : modelData.name === "course" && screen.choices && screen.choices.length > 1
                              ? screen.tr("session.menu.course_sub_many")
                              : oneCourse
                                ? screen.tr("session.menu.course_meta_d", { "count": screen.choices[0].count,
                                                                            "duration": screen.duration(screen.choices[0]) })
                                : screen.tr(modelData.sub)
                icon: modelData.icon
                accent: modelData.accent
                badge: modelData.name === "duel" && screen.needFriend
                       ? (screen.waitFriend > 0 ? screen.tr("session.menu.friend_wait") : screen.tr("menu.duel.need_friend"))
                       : oneCourse ? screen.duration(screen.choices[0]) : ""
                onChosen: Kiosk.choose(modelData.name)
            }
        }
    }

    // ------------------------------------------------------------------ course picker
    Item {
        id: courses
        anchors.fill: parent
        opacity: screen.picking ? 1 : 0
        visible: opacity > 0.01
        enabled: screen.picking
        Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

        Repeater {
            model: screen.choices ? screen.choices.slice(0, 3) : []
            DwellTile {
                required property var modelData
                required property int index
                x: screen.area.x
                y: screen.area.y + index * screen.band + screen.gapY / 2
                width: screen.area.width
                height: screen.band - screen.gapY
                title: screen.pick(modelData.name)
                subtitle: screen.tr("session.menu.course_count", { "count": modelData.count })
                badge: screen.duration(modelData)
                icon: "stretch"
                accent: [Theme.aqua, Theme.violet, Theme.amber][index % 3]
                onChosen: Kiosk.choose("course:" + modelData.id)
            }
        }
    }

    // ------------------------------------------------------------------ pills under the stack
    // Language (or "add a friend" while waiting for one, or "back" in the picker) and "stop" - always reachable.
    Row {
        id: pills
        x: screen.area.x + (screen.area.width - width) / 2
        y: screen.wide ? screen.area.y + screen.area.height * screen.span + (screen.area.height * (1 - screen.span) - height) / 2
                       : screen.stackBottom + Theme.gap
        spacing: Theme.s5
        PillButton {
            width: Math.min(520, (screen.area.width - Theme.s5) / 2)
            text: screen.picking ? screen.tr("session.back")
                  : screen.waitFriend > 0 ? screen.tr("session.menu.friend_touch")
                  : screen.tr("menu.language")
            icon: screen.picking ? "" : screen.waitFriend > 0 ? "persons" : "language"
            accent: screen.waitFriend > 0 ? Theme.coral : Theme.aqua
            onClicked: {
                if (screen.picking)
                    Kiosk.choose("back")
                else if (screen.waitFriend > 0)
                    Session.engage(-1)
                else
                    Kiosk.choose("language")
            }
        }
        PillButton {
            width: Math.min(520, (screen.area.width - Theme.s5) / 2)
            text: screen.tr("app.quit")
            icon: "exit"
            accent: Theme.muted
            kind: "ghost"
            onClicked: Kiosk.choose("quit")
        }
    }

    // Just joined: a short welcome with the nickname (explains the badge on a muted kiosk too), in the instruction's
    // row right above the tiles - the instruction steps aside for it (at eye level it lay over the first tile's title).
    Toast {
        id: welcome
        objectName: "menuWelcome"
        x: screen.area.x
        width: screen.area.width
        // bottom-aligned with the instruction's row: the pill is taller than the line, and centred on it, it ran over
        // the first tile's top edge
        y: Math.max(layout ? layout.crown.y + layout.crown.height - Theme.s5 : 420, hint.y + hint.height - height)
        z: 5
        duration: 1500
        Component.onCompleted: {
            const from = Kiosk.previousMode
            const name = Kiosk.player0.nickname
            if ((from === "join" || from === "attract" || from === "approach") && name.length > 0)
                welcome.show(screen.tr("join.welcome", { "name": name }), "success")
        }
    }

    // Waiting for a friend on a kiosk with a touch screen: a companion standing at the screen may tap "친구 참여"
    // (kept 3 s after the zone empties, so whoever walks up to tap still finds the hint).
    readonly property bool friendInZone: {
        const pp = Kiosk.people
        for (let i = 0; i < pp.length; i++)
            if (pp[i].inZone && !pp[i].engaged)
                return true
        return false
    }
    property bool friendHint: false
    onFriendInZoneChanged: {
        if (friendInZone) {
            friendLinger.stop()
            friendHint = true
        } else if (friendHint) {
            friendLinger.restart()
        }
    }
    Timer { id: friendLinger; interval: 3000; onTriggered: screen.friendHint = false }
    Label {
        objectName: "menuTouchHint"
        x: screen.area.x
        width: screen.area.width
        y: pills.y + pills.height + Theme.s2
        horizontalAlignment: Text.AlignHCenter
        role: "instruction"
        key: "session.join.companion_tap"
        visible: Shell.hasTouch && opacity > 0.01
        opacity: Shell.hasTouch && screen.waitFriend > 0 && screen.friendHint ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        style: Text.Outline
        styleColor: Theme.alpha(Theme.ink, 0.5)
    }
}
