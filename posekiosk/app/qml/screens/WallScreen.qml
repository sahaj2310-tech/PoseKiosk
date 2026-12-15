// WallScreen - Pose Wall (UI_DESIGN 6.8), run by the games package (Games.wall).
//
// A violet glass wall flies toward the players in perspective inside the mirror (games/qml/WallView.qml, drawn in
// the mirror's image frame): its opening is the goal pose in each player's own proportions (the engine's ghost
// dressed with body capsules). The outline lights from violet toward aqua as the player fits; in the judging window
// (the last 1.2 s) the HUD says "그대로!" and the travel bar's last segment fills. Through: the opening flashes and
// the wall flies past; crash: it shudders and cracks, a heart is lost. Every wall comes faster, streaks multiply the
// points, three crashes end the run with the score, today's rank and the top five.
//
// Tower: crown = title, score, multiplier and hearts; zone B = the mirror with the wall, the pose name and the
// travel bar; zone C = the coach holding this wall's pose and the next two shapes. Landscape: the information column.
// Two players: the mirror is split into one picture per player (ScreenBase.mirrorSplit: side by side for an upright
// pose, one above the other for a wide one - Games.wall.split, chosen for the run from its poses' shapes), and each picture
// has its own wall growing in place over its player. A "target card" with the wall's pose sits at the top of the
// mirror during the intro, the countdown and the first part of the approach, and fades as the opening grows.
// When the session runs its built-in wall instead (Kiosk.session.wallSource "session"), the older glass slab and
// ghost of the shared mirror are used.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../games/qml"
import "../../session/qml/hud.js" as Hud

ScreenBase {
    id: screen

    readonly property QtObject w: Games.wall
    readonly property bool games: w.active || Kiosk.session.wallSource === "games"
    readonly property string phase: games ? w.phase : ""
    readonly property var last: w.last
    readonly property rect m: layout ? layout.mirror : Qt.rect(56, 460, 1225, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property bool wide: layout ? layout.landscape : false
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property var pose: w.pose
    /** Two players on the wall (one picture each). */
    readonly property bool two: games && w.slots.length > 1
    /** The pose on show: this wall's, or before the first wall (the intro) the first wall's. */
    readonly property var shownPose: pose && pose.spec !== undefined ? pose : (w.next.length > 0 ? w.next[0] : ({}))
    // --- built-in wall of the session (fallback)
    readonly property string sStage: Kiosk.session.stage
    readonly property real sProgress: Kiosk.session.wallProgress

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    function tr(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }

    mirrorRect: m
    mirrorSplit: two ? (w.split.length > 0 ? w.split : "columns") : ""
    showSkeleton: true
    mirrorOverlay: games ? wallComponent : null
    // Fallback (session wall): the shared mirror's slab and the growing ghost.
    showGhost: !games && (sStage === "wall" || sStage === "verdict")
    ghostStroke: 26
    wall: !games ? (sStage === "wall" ? sProgress : (sStage === "verdict" ? 1 : -1)) : -1
    ghostScale: !games && sStage === "wall" ? 0.24 + 0.76 * Math.pow(Math.min(1, sProgress), 1.6) : 1
    wallTint: Kiosk.session.wallLast === "pass" ? Theme.aqua : Theme.grape

    Component { id: wallComponent; WallView {} }

    // =========================================================================================== crown
    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: screen.tr("games.wall.title")
        accent: Theme.violet
        subtitle: screen.games && screen.w.index >= 0
                  ? (screen.w.streak >= 2 ? screen.tr("games.wall.streak", { "n": screen.w.streak })
                                          : screen.tr("games.wall.wall_n", { "n": screen.w.index + 1 }))
                  : ""
        Row {
            spacing: Theme.s4
            // Multiplier badge: appears once a streak earns more than x1.
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                visible: screen.games && screen.w.multiplier > 1
                width: multText.implicitWidth + 2 * Theme.s4
                height: 104
                radius: height / 2
                color: Theme.alpha(Theme.amber, 0.16)
                border.width: Theme.hairline + 1
                border.color: Theme.alpha(Theme.amber, 0.75)
                Halo { anchors.fill: parent; radius: parent.radius; color: Theme.amber; spread: 24; strength: 0.8 }
                Text {
                    id: multText
                    anchors.centerIn: parent
                    text: screen.tr("games.wall.multiplier", { "n": screen.w.multiplier })
                    color: Theme.amber
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textMd
                    font.features: Theme.tabular
                }
            }
            Column {
                spacing: Theme.s2
                Text {
                    id: scoreText
                    anchors.right: parent.right
                    property real shown: screen.games ? screen.w.score : Kiosk.session.wallScore
                    Behavior on shown { NumberAnimation { duration: 600; easing.type: Easing.OutCubic } }
                    text: Math.round(shown)
                    color: Theme.text
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textLg
                    font.features: Theme.tabular
                    renderType: Text.CurveRendering
                }
                Row {
                    anchors.right: parent.right
                    spacing: Theme.s2
                    Repeater {
                        model: screen.games ? screen.w.maxLives : 3
                        Heart {
                            required property int index
                            size: 60
                            alive: index < (screen.games ? screen.w.lives : Kiosk.session.wallLives)
                        }
                    }
                }
            }
        }
    }

    // =========================================================================================== zone B overlays
    // The target card: the wall's pose at the top of the mirror while the wall is still far (intro, countdown, the
    // first part of the approach); it fades as the opening grows, and the pose pill below takes over. Placed where it
    // covers no head and no raised arm (the least covering of left, centre and right).
    readonly property real cardShow: !games ? 0
                                      : phase === "intro" ? 1
                                      : phase === "approach" ? 1 - Theme.smoothstep(0.22, 0.42, w.progress) : 0
    TargetCard {
        id: target
        readonly property real cw: Math.round(Math.min(440, screen.m.width * 0.36))
        readonly property real ch: Math.round(cw * 1.55)  // room above the figure for an overhead arm
        readonly property var spots: [Qt.rect(screen.m.x + (screen.m.width - cw) / 2, screen.m.y + Theme.s4, cw, ch),
                                      Qt.rect(screen.m.x + Theme.s4, screen.m.y + Theme.s4, cw, ch),
                                      Qt.rect(screen.m.x + screen.m.width - cw - Theme.s4, screen.m.y + Theme.s4, cw, ch)]
        readonly property var avoid: {
            const out = []
            const slots = screen.w.slots.length > 0 ? screen.w.slots : [0]
            for (let i = 0; i < slots.length; i++) {
                out.push(Hud.grow(MirrorMap.headRect(slots[i]), Theme.s3))
                out.push(Hud.armRegion(MirrorMap.bodyRect(slots[i])))
            }
            return out
        }
        // The place is chosen when the card appears and re-checked a few times a second (the picture may split into
        // the players' cells as the intro begins): it glides only to a spot that covers clearly less (no flicker).
        property rect spot: spots[0]
        function choose(force) {
            const best = Hud.leastCovering(spots, avoid) || spots[0]
            if (force || Hud.cost(spot, avoid) > Hud.cost(best, avoid) + 2000)
                spot = best
        }
        onVisibleChanged: if (visible) choose(true)
        Timer {
            interval: 300
            repeat: true
            running: target.visible
            onTriggered: target.choose(false)
        }
        x: spot.x
        y: spot.y
        Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        width: spot.width
        height: spot.height
        spec: screen.shownPose.spec || ({})
        name: screen.pick(screen.shownPose.name)
        caption: screen.tr("games.target.wall")
        accent: Theme.violet
        opacity: screen.cardShow
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
    }

    // The shape to make, at the top of the mirror; in the judging window it turns into "그대로!".
    Item {
        id: posePill
        readonly property bool judging: screen.w.judging
        x: screen.m.x + (screen.m.width - width) / 2
        y: screen.m.y + Theme.s4
        width: Math.min(screen.m.width - 2 * Theme.s4, pillRow.implicitWidth + 2 * Theme.s5)
        height: Theme.pillHeight
        opacity: screen.games && screen.phase === "approach" && screen.cardShow < 0.3 ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: posePill.judging ? Theme.alpha(Theme.aqua, 0.22) : Theme.alpha(Theme.ink, 0.62)
            border.width: Theme.hairline + 1
            border.color: posePill.judging ? Theme.aqua : Theme.alpha(Theme.violet, 0.7)
            Behavior on color { ColorAnimation { duration: Theme.fast } }
        }
        Halo { anchors.fill: parent; radius: height / 2; color: Theme.aqua; spread: 30; strength: posePill.judging ? 1 : 0 }
        Row {
            id: pillRow
            anchors.centerIn: parent
            spacing: Theme.s3
            RingArc {
                anchors.verticalCenter: parent.verticalCenter
                width: 76
                height: 76
                visible: posePill.judging
                thickness: 12
                progress: screen.w.judgeProgress
                color: Theme.aqua
                trackColor: Theme.alpha(Theme.text, 0.2)
                capDot: false
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: posePill.judging ? screen.tr("games.wall.hold") : screen.pick(screen.pose.name)
                color: posePill.judging ? Theme.aqua : Theme.text
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textMd
                elide: Text.ElideRight
            }
        }
    }

    // Travel bar along the bottom of the mirror: where the wall is, and the judging window at its end.
    Item {
        id: travel
        x: screen.m.x + Theme.s5
        width: screen.m.width - 2 * Theme.s5
        y: screen.m.y + screen.m.height - Theme.s5 - height
        height: 30
        opacity: screen.games && (screen.phase === "approach" || screen.phase === "result") ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        readonly property real window: Math.min(0.6, 1.2 / Math.max(1.2, screen.w.period))
        Rectangle { anchors.fill: parent; radius: height / 2; color: Theme.alpha(Theme.ink, 0.6); border.width: 2; border.color: Theme.alpha(Theme.violet, 0.5) }
        Rectangle {  // the judging window
            x: parent.width * (1 - travel.window)
            width: parent.width * travel.window
            height: parent.height
            radius: height / 2
            color: Theme.alpha(Theme.aqua, screen.w.judging ? 0.55 : 0.22)
        }
        Rectangle {
            width: Math.max(height, parent.width * (screen.phase === "result" ? 1 : screen.w.progress))
            height: parent.height
            radius: height / 2
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: Theme.alpha(Theme.violet, 0.35) }
                GradientStop { position: 1.0; color: screen.w.judging ? Theme.aqua : Theme.violet }
            }
        }
    }

    // Intro: what to do, then 3-2-1 - under the target card, which shows the shape.
    Item {
        id: intro
        x: screen.m.x + Theme.s5
        width: screen.m.width - 2 * Theme.s5
        y: screen.m.y + Theme.s4 + target.ch + Theme.s4
        height: introCol.implicitHeight + Theme.s4 + countdown.height + 2 * Theme.pad
        // The 3-2-1 takes the room left above the mirror's bottom edge (the English rules take two lines each, and the
        // panel ran past the mirror into zone C): the numeral shrinks toward textXl rather than overflow.
        readonly property real countRoom: screen.m.y + screen.m.height - Theme.s4 - y - introCol.implicitHeight - Theme.s4
                                          - 2 * Theme.pad
        opacity: screen.games && screen.phase === "intro" ? 1 : 0
        visible: opacity > 0.01
        scale: 0.94 + 0.06 * opacity
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        Panel {
            anchors.fill: parent
            accent: Theme.violet
            accentStrength: 0.7
            topColor: Theme.alpha(Theme.panel, 0.88)
            bottomColor: Theme.alpha(Theme.ink, 0.86)
        }
        Column {
            id: introCol
            x: Theme.pad
            y: Theme.pad
            width: parent.width - 2 * Theme.pad
            spacing: Theme.s4
            Text {
                width: parent.width
                text: screen.tr("games.wall.title")
                color: Theme.violet
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textXl
                font.letterSpacing: Theme.tracking(Theme.textXl)
                renderType: Text.CurveRendering
                horizontalAlignment: Text.AlignHCenter
                fontSizeMode: Text.HorizontalFit
                minimumPixelSize: Theme.textLg
            }
            Text {
                width: parent.width
                text: screen.tr("games.wall.tagline")
                color: Theme.text
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textMd
                wrapMode: Text.WordWrap
                horizontalAlignment: Text.AlignHCenter
            }
            // Two players: one wall, an opening for each.
            Text {
                width: parent.width
                visible: screen.w.slots.length > 1
                text: screen.tr("games.wall.together")
                color: Theme.aqua
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textSm
                wrapMode: Text.WordWrap
                horizontalAlignment: Text.AlignHCenter
            }
            Repeater {
                model: [{ "icon": "person", "key": "games.wall.rule_fit" }, { "icon": "heart", "key": "games.wall.rule_lives" }]
                Row {
                    required property var modelData
                    spacing: Theme.s3
                    x: Theme.s3
                    Item {
                        width: 72; height: 72
                        anchors.verticalCenter: parent.verticalCenter
                        Icon { anchors.centerIn: parent; visible: modelData.icon !== "heart"; name: modelData.icon; size: 64; color: Theme.aqua }
                        Heart { anchors.centerIn: parent; visible: modelData.icon === "heart"; size: 60 }
                    }
                    Label {
                        objectName: "wallRule"
                        anchors.verticalCenter: parent.verticalCenter
                        width: introCol.width - 72 - Theme.s3 - Theme.s3
                        role: "instruction"
                        key: modelData.key
                    }
                }
            }
        }
        Text {
            id: countdown
            x: Theme.pad
            y: Theme.pad + introCol.implicitHeight + Theme.s4
            width: introCol.width
            height: Math.max(Theme.textXl, Math.min(Theme.numeral * 0.9, intro.countRoom))
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            text: screen.w.countdown > 0 ? screen.w.countdown : screen.tr("games.wall.ready")
            color: screen.w.countdown > 0 ? Theme.text : Theme.muted
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: screen.w.countdown > 0 ? Math.min(Theme.numeral, Math.round(height / 0.9)) : Theme.textLg
            font.features: Theme.tabular
            renderType: Text.CurveRendering
        }
    }

    // Verdict of a wall: through (points, multiplier) or bump, at eye level beside the head. The verdict it shows is
    // latched (`r`): when the next wall starts, Games.wall.last is cleared while this text is still fading out, and
    // without the latch the fade showed "쿵! 마지막 하트였어요" for a moment after every wall (seen with two players).
    Item {
        id: verdict
        property var r: ({})
        function latch() {
            if (screen.last && screen.last.kind !== undefined)
                r = screen.last
        }
        Connections {
            target: screen
            function onLastChanged() { verdict.latch() }
        }
        Component.onCompleted: latch()
        readonly property bool shown: screen.games && screen.phase === "result" && r.kind !== undefined
        readonly property bool good: r.kind === "pass"
        x: screen.m.x
        width: screen.m.width
        y: screen.eye - 40
        height: verdictCol.implicitHeight
        opacity: shown ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        property real rise: 0
        onShownChanged: if (shown) riseAnim.restart()
        NumberAnimation { id: riseAnim; target: verdict; property: "rise"; from: 30; to: -50; duration: 1300; easing.type: Easing.OutCubic }
        Column {
            id: verdictCol
            width: parent.width
            y: verdict.rise
            spacing: Theme.s2
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: verdict.good ? screen.tr(verdict.r.perfect ? "games.wall.perfect" : "games.wall.pass")
                                   : screen.tr("games.wall.crash")
                color: verdict.good ? Theme.aqua : Theme.amber
                style: Text.Outline
                styleColor: Theme.alpha(Theme.ink, 0.55)
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textXl
                renderType: Text.CurveRendering
            }
            // Points (and the multiplier), or after a bump a calm word on a dark pill so it reads over the body.
            Item {
                anchors.horizontalCenter: parent.horizontalCenter
                width: Math.min(verdictCol.width, subText.implicitWidth + 2 * Theme.s4)
                height: subText.implicitHeight + (verdict.good ? 0 : Theme.s3)
                visible: (verdict.r.points || 0) > 0 || !verdict.good
                Rectangle {
                    anchors.fill: parent
                    radius: height / 2
                    visible: !verdict.good
                    color: Theme.alpha(Theme.ink, 0.66)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.coral, 0.45)
                }
                Text {
                    id: subText
                    anchors.centerIn: parent
                    text: verdict.good || (verdict.r.points || 0) > 0
                          ? screen.tr("games.wall.points", { "n": verdict.r.points || 0 })
                            + ((verdict.r.multiplier || 1) > 1 ? "  " + screen.tr("games.wall.multiplier", { "n": verdict.r.multiplier }) : "")
                          : screen.tr((verdict.r.lives || 0) > 0 ? "games.wall.crash_sub" : "games.wall.crash_last")
                    color: verdict.good ? Theme.text : Theme.textSoft
                    style: verdict.good ? Text.Outline : Text.Normal
                    styleColor: Theme.alpha(Theme.ink, 0.55)
                    font.family: Theme.fontFamily
                    font.weight: verdict.good ? Theme.black : Theme.semibold
                    font.pixelSize: verdict.good ? Theme.textLg : Theme.textMd
                    font.features: Theme.tabular
                }
            }
            // Two players: who fitted through.
            Row {
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: Theme.s3
                visible: screen.w.slots.length > 1
                Repeater {
                    model: screen.w.slots.length > 1 ? screen.w.slots : []
                    Rectangle {
                        required property var modelData
                        readonly property bool fit: verdict.r.fits ? !!verdict.r.fits[modelData] : false
                        width: chipText.implicitWidth + 2 * Theme.s4
                        height: 96
                        radius: height / 2
                        color: Theme.alpha(Theme.playerColor(modelData), fit ? 0.24 : 0.08)
                        border.width: Theme.hairline + 1
                        border.color: Theme.alpha(Theme.playerColor(modelData), fit ? 0.9 : 0.4)
                        Text {
                            id: chipText
                            anchors.centerIn: parent
                            text: screen.tr(parent.fit ? "games.wall.player_fit" : "games.wall.player_miss", { "n": modelData + 1 })
                            color: Theme.text
                            font.family: Theme.fontFamily
                            font.weight: Theme.black
                            font.pixelSize: Theme.textSm
                        }
                    }
                }
            }
        }
    }

    // Game over: score, rank and today's top five over the dimmed mirror.
    Rectangle {
        x: screen.m.x
        y: screen.m.y
        width: screen.m.width
        height: screen.m.height
        radius: Theme.radius
        color: Theme.alpha(Theme.ink, 0.62)
        opacity: screen.games && screen.phase === "gameover" ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }
    WallGameOver {
        x: screen.m.x + Theme.s5
        width: screen.m.width - 2 * Theme.s5
        y: Math.max(screen.m.y + Theme.s5, screen.eye - 120)
        height: implicitHeight
        score: screen.w.score
        bestStreak: screen.w.bestStreak
        passes: screen.w.passes
        rank: screen.w.rank
        newBest: screen.w.newBest
        board: screen.w.board
        running: screen.games && screen.phase === "gameover"
        opacity: running ? 1 : 0
        visible: opacity > 0.01
        scale: 0.94 + 0.06 * opacity
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    // Fallback verdict line (session's built-in wall).
    Label {
        x: screen.m.x + Theme.s4
        width: screen.m.width - 2 * Theme.s4
        y: screen.m.y + screen.m.height * 0.56
        horizontalAlignment: Text.AlignHCenter
        visible: !screen.games && (screen.sStage === "verdict" || screen.sStage === "gameover")
        text: screen.sStage === "gameover" ? screen.tr("games.wall.game_over")
              : Kiosk.session.wallLast === "pass" ? screen.tr("games.wall.pass") : screen.tr("games.wall.crash")
        size: Theme.textXl
        weight: Theme.black
        color: Kiosk.session.wallLast === "pass" ? Theme.aqua : Theme.amber
    }

    // =========================================================================================== zone C
    // Landscape: the whole information column under the crown (the mirror holds the wall on the left).
    readonly property rect cBody: wide ? Qt.rect(layout.infoX, 520, layout.infoW, layout.h - 300 - 520 - Theme.s5)
                                       : Qt.rect(c.x + Theme.margin, c.y + Theme.s4, c.width - 2 * Theme.margin,
                                                 Math.max(240, c.height - Theme.s6))
    Coach {
        id: coach
        x: screen.cBody.x
        y: screen.cBody.y
        height: screen.cBody.height
        width: Math.min(height * 0.72, screen.cBody.width * 0.36)
        // The wall's pose (before the first wall: the first wall's); at the game over the coach cheers (arms up).
        path: !screen.games ? null
              : (screen.phase === "gameover" ? { "from": screen.shownPose.spec || {}, "to": screen.w.cheer || {} }
                                             : { "from": {}, "to": screen.shownPose.spec || {} })
        exercise: screen.games ? ({}) : Kiosk.session.exercise
        accent: Theme.violet
        floor: true
        zoom: 0.92
        seconds: screen.phase === "gameover" ? 1.0 : 0.6
        loop: false
        highlight: []
        opacity: !screen.games || (screen.phase === "approach" || screen.phase === "result"
                                   || screen.phase === "gameover") ? 1 : 0.35
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }
    Column {
        id: words
        readonly property bool over: screen.games && screen.phase === "gameover"
        x: coach.x + coach.width + Theme.s5
        width: screen.cBody.x + screen.cBody.width - x
        y: over ? coach.y + (coach.height - height) * 0.42 : coach.y + Theme.s4
        spacing: Theme.s2
        Text {
            width: parent.width
            // "make this shape" only once there is a shape to show
            visible: !words.over && (!screen.games || screen.shownPose.spec !== undefined)
            text: screen.tr("games.wall.this_pose")
            color: Theme.violet
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
        }
        Text {
            width: parent.width
            text: words.over ? screen.tr("games.wall.well_done")
                  : (screen.games ? screen.pick(screen.shownPose.name) : screen.pick(Kiosk.session.exercise.name))
            color: words.over ? Theme.violet : Theme.text
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: words.over ? Theme.textLg : Theme.textMd
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            elide: Text.ElideRight
        }
        Text {
            width: parent.width
            visible: words.over
            text: screen.tr("games.wall.well_done_sub")
            color: Theme.textSoft
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
            wrapMode: Text.WordWrap
        }
    }
    // Coming up: the next two shapes (before the first wall, the first of them is already the one on show).
    readonly property var upcomingPoses: pose && pose.spec !== undefined ? w.next : w.next.slice(1)
    Item {
        id: upcoming
        x: words.x
        width: words.width
        y: words.y + words.height + Theme.s4
        height: screen.cBody.y + screen.cBody.height - y
        visible: screen.games && screen.upcomingPoses.length > 0 && height > 200 && screen.phase !== "gameover"
        Text {
            id: nextLabel
            text: screen.tr("games.wall.next")
            color: Theme.muted
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
        }
        Row {
            y: nextLabel.height + Theme.s2
            spacing: Theme.s4
            Repeater {
                model: screen.upcomingPoses
                PoseThumb {
                    required property var modelData
                    required property int index
                    readonly property real cardH: Math.min(640, upcoming.height - nextLabel.height - Theme.s2)
                    height: cardH
                    width: Math.min(cardH * 0.78, (upcoming.width - Theme.s4) / 2)
                    spec: modelData.spec || {}
                    accent: Theme.violet
                    opacity: index === 0 ? 1 : 0.6
                }
            }
        }
    }
}
