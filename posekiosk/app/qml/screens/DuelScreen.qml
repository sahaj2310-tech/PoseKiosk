// DuelScreen - two players, one goal pose per round (UI_DESIGN 6.7): a 3-2-1 count, a 6 s scoring window, then the
// round verdict.
//
// Tower: the crown carries the pose's name, the round and the wins (each number beside its player's slot disc). Zone B
// is the players' own pictures - the mirror split into one cell per player (ScreenBase.mirrorSplit: side by side for an
// upright pose, one above the other for a wide one, chosen per round from the goal pose's shape, Kiosk.session.exercise
// .split), each framed on its player with room above the head for their P1 / P2 badge. During the intro and the count a
// target card at the top of the mirror shows the round's pose; then the ghost in each picture is the goal. At the
// cells' feet a compact band: one ring per player (the live match while scoring, the round's mean - "평균" - at the
// verdict, the winner glowing), the clock in the middle (round title, 3-2-1, seconds left with their unit, the
// verdict), the tug-of-war (driven by the difference of the two means) and the round dots, and one line of
// commentary. Landscape: the mirror on the left, the band and the coach in the information column.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../games/qml"
import "../../session/qml/hud.js" as Hud

ScreenBase {
    id: screen

    readonly property string stage: Kiosk.session.stage
    readonly property var ex: Kiosk.session.exercise
    readonly property var means: Kiosk.session.means
    readonly property var wins: Kiosk.session.wins
    readonly property int winner: Kiosk.session.roundWinner
    readonly property bool wide: layout ? layout.landscape : false
    readonly property rect zoneB: layout ? layout.mirror : Qt.rect(56, 460, 1225, 2060)
    /** Height of the band under the cells (tower): rings, captions and dots, the tug-of-war, one line. */
    readonly property real bandH: 640
    /** The players' pictures: zone B and the top of zone C on the tower (the band sits at their feet), zone B in
        landscape. */
    readonly property rect m: wide ? zoneB
                                   : Qt.rect(zoneB.x, zoneB.y, zoneB.width,
                                             Math.max(zoneB.height, lh - (layout ? lh - layout.plinth.y : 520)
                                                      - zoneB.y - bandH - Theme.s3))
    readonly property rect band: wide ? Qt.rect(layout.infoX, 440, layout.infoW, 1000)
                                      : Qt.rect(zoneB.x, m.y + m.height + Theme.s3, zoneB.width, bandH)
    readonly property rect c: wide ? Qt.rect(layout.infoX, 1460, layout.infoW, layout.h - 300 - 1460)
                                   : (layout ? layout.coach : Qt.rect(0, 2520, 1337, 800))
    readonly property real a: Number(means[0]) || 0
    readonly property real b: Number(means[1]) || 0

    // ------------------------------------------------------------------------------------------------- layout
    // One picture per player; the layout is chosen when a round starts (its intro) and kept for the whole round.
    property string roundSplit: "columns"
    function chooseSplit() {
        roundSplit = screen.ex && screen.ex.split === "rows" ? "rows" : "columns"
    }
    onStageChanged: if (stage === "intro") chooseSplit()
    onExChanged: if (stage === "intro" || stage === "") chooseSplit()

    mirrorRect: m
    mirrorSplit: roundSplit
    headroom: 0.18
    showSkeleton: true
    showGhost: stage === "intro" || stage === "count" || stage === "live"
    dimOutside: false
    // Shared picture only (no cells yet): badges ride above the heads, registered with the image.
    mirrorOverlay: cells.length >= 2 ? null : sharedBadges

    /** The cells as MirrorMap publishes them ([{slot, rect}], canvas units); [] while the mirror is one picture. */
    readonly property var cells: MirrorMap.cells
    function cellOf(slot) {
        for (let i = 0; i < cells.length; i++)
            if (cells[i].slot === slot)
                return cells[i].rect
        return Qt.rect(0, 0, 0, 0)
    }

    // Sides follow where the players are shown. With cells: the order MirrorMap publishes (left to right, or top to
    // bottom). Without (a shared picture): where they stand - the engine gives P1 the left of the mirror when the
    // second player joins, the simulator numbers by join order, and players may swap places later; a 40 px dead band
    // keeps the sides from flickering when two players stand close together.
    property bool flip: false
    readonly property real _x0: Kiosk.player0.bbox.x + Kiosk.player0.bbox.width / 2
    readonly property real _x1: Kiosk.player1.bbox.x + Kiosk.player1.bbox.width / 2
    function _updateFlip() {
        if (!(Kiosk.player0.present && Kiosk.player1.present && Kiosk.player0.bbox.width > 1 && Kiosk.player1.bbox.width > 1))
            return
        const d = _x1 - _x0  // mirrored: the larger image x appears on the left
        if (d > 40)
            flip = true
        else if (d < -40)
            flip = false
    }
    on_X0Changed: _updateFlip()
    on_X1Changed: _updateFlip()
    Component.onCompleted: { _updateFlip(); chooseSplit() }
    /** Slot shown on the left / right of the band (and the crown). */
    readonly property int leftSlot: cells.length >= 2 ? cells[0].slot : (flip ? 1 : 0)
    readonly property int rightSlot: leftSlot === 0 ? 1 : 0
    function meanOf(slot) { return slot === 1 ? b : a }

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    function tr(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function nameOf(slot) {
        const p = slot === 1 ? Kiosk.player1 : Kiosk.player0
        return p.nickname.length > 0 ? p.nickname : (I18n.revision, I18n.t("player.short")).arg(slot + 1)
    }

    // ================================================================================================ crown
    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: screen.pick(screen.ex.name)
        subtitle: screen.tr("duel.round", { "n": Kiosk.session.round, "count": Kiosk.session.roundCount })
        Row {  // wins in the order the players are shown, each number beside its player's disc
            spacing: Theme.s2
            PlayerBadge { anchors.verticalCenter: parent.verticalCenter; slot: screen.leftSlot; nickname: ""; textSize: Theme.textSm }
            Label { anchors.verticalCenter: parent.verticalCenter; text: screen.wins[screen.leftSlot]; size: Theme.textLg; weight: Theme.black; color: Theme.playerColor(screen.leftSlot); font.features: Theme.tabular; wrapMode: Text.NoWrap }
            Label { anchors.verticalCenter: parent.verticalCenter; text: ":"; size: Theme.textLg; weight: Theme.black; color: Theme.muted; wrapMode: Text.NoWrap }
            Label { anchors.verticalCenter: parent.verticalCenter; text: screen.wins[screen.rightSlot]; size: Theme.textLg; weight: Theme.black; color: Theme.playerColor(screen.rightSlot); font.features: Theme.tabular; wrapMode: Text.NoWrap }
            PlayerBadge { anchors.verticalCenter: parent.verticalCenter; slot: screen.rightSlot; nickname: ""; textSize: Theme.textSm }
        }
    }

    // ================================================================================================ zone B
    // Badges in each cell's top margin (the headroom above the head), never over the head itself.
    Repeater {
        id: cellBadges
        model: screen.cells.length >= 2 ? [0, 1] : []
        PlayerBadge {
            id: badge
            required property int modelData
            objectName: "playerBadge" + modelData
            readonly property rect cell: screen.cellOf(modelData)
            readonly property rect head: MirrorMap.headRect(modelData)
            readonly property real gap: Theme.s2
            readonly property QtObject player: modelData === 1 ? Kiosk.player1 : Kiosk.player0
            slot: modelData
            nickname: player.nickname
            active: player.present
            textSize: Theme.textSm
            maxWidth: Math.max(160, cell.width - 2 * Theme.s3)
            // Centred over the head when it is known, kept inside the cell; above the head, or beside it when the
            // head is too close to the top.
            readonly property real wantX: Hud.valid(head) ? head.x + head.width / 2 - width / 2 : cell.x + (cell.width - width) / 2
            readonly property real cx: Hud.clamp(wantX, cell.x + Theme.s3, cell.x + cell.width - width - Theme.s3)
            readonly property real cy: !Hud.valid(head) ? cell.y + Theme.s3
                                       : Hud.clamp(head.y - height - gap, cell.y + Theme.s2, cell.y + cell.height - height)
            readonly property bool clash: Hud.overlaps(Qt.rect(cx, cy, width, height), head, 0)
            readonly property real sideX: !Hud.valid(head) ? cx
                                          : (head.x - cell.x > cell.x + cell.width - head.x - head.width
                                             ? head.x - width - gap : head.x + head.width + gap)
            Smoother { id: bx; tau: 0.15; target: badge.clash ? Hud.clamp(badge.sideX, badge.cell.x + Theme.s2, badge.cell.x + badge.cell.width - badge.width - Theme.s2) : badge.cx }
            Smoother { id: by; tau: 0.15; target: badge.cy }
            x: bx.value
            y: by.value
            visible: cell.width > 1
        }
    }

    // Before the cells exist (a shared picture): each badge rides above its player's head, registered with the image;
    // before a player is framed it waits in that player's corner, and two badges part around the middle between them.
    Component {
        id: sharedBadges
        Item {
            id: ov
            readonly property Item view: parent && parent.mirrorView ? parent.mirrorView : null
            anchors.fill: parent

            function headOf(pl) {  // top centre of a player's body box, overlay coordinates; null when not framed
                const bb = pl.bbox
                if (!view || !pl.present || bb.width <= 1 || bb.height <= 1)
                    return null
                const p = view.mapFromSource(bb.x + bb.width / 2, bb.y)
                return Qt.point(p.x - view.contentRect.x, p.y - view.contentRect.y)
            }
            readonly property var h0: (Kiosk.player0.bbox, Kiosk.player0.present, view ? view.sourceRect : 0, headOf(Kiosk.player0))
            readonly property var h1: (Kiosk.player1.bbox, Kiosk.player1.present, view ? view.sourceRect : 0, headOf(Kiosk.player1))
            readonly property real edge: Theme.s3 + Theme.s1
            readonly property var xs: {
                const gap = Theme.s3, w0 = b0.width, w1 = b1.width, W = width, e = edge
                const corner = (slot, w) => ((slot === 0) !== screen.flip) ? Theme.s4 : W - w - Theme.s4
                let x0 = h0 ? h0.x - w0 / 2 : corner(0, w0)
                let x1 = h1 ? h1.x - w1 / 2 : corner(1, w1)
                const zeroLeft = x0 + w0 / 2 <= x1 + w1 / 2
                let L = zeroLeft ? x0 : x1, wl = zeroLeft ? w0 : w1
                let R = zeroLeft ? x1 : x0, wr = zeroLeft ? w1 : w0
                const overlap = L + wl + gap - R
                if (overlap > 0) { L -= overlap / 2; R += overlap / 2 }
                if (L < e) { R += e - L; L = e }
                if (R + wr > W - e) { L -= R + wr - (W - e); R = W - e - wr }
                L = Math.max(e, L)
                return zeroLeft ? [L, R] : [R, L]
            }
            function yOf(h, badge) { return h ? Math.max(edge, h.y - badge.height - Theme.s4) : Theme.s4 }
            Smoother { id: sx0; tau: 0.15; target: ov.xs[0] }
            Smoother { id: sx1; tau: 0.15; target: ov.xs[1] }
            Smoother { id: sy0; tau: 0.15; target: ov.yOf(ov.h0, b0) }
            Smoother { id: sy1; tau: 0.15; target: ov.yOf(ov.h1, b1) }
            PlayerBadge { id: b0; slot: 0; nickname: Kiosk.player0.nickname; active: Kiosk.player0.present; textSize: Theme.textSm; x: sx0.value; y: sy0.value }
            PlayerBadge { id: b1; slot: 1; nickname: Kiosk.player1.nickname; active: Kiosk.player1.present; textSize: Theme.textSm; x: sx1.value; y: sy1.value }
        }
    }

    // The round's pose at the top of the mirror while the players get ready (intro, count); in the scoring window the
    // ghost in each picture is the goal. Placed where it covers no head and no raised arm.
    TargetCard {
        id: target
        readonly property real cw: Math.round(Math.min(440, screen.m.width * 0.36))
        readonly property real ch: Math.round(cw * 1.55)  // room above the figure for an overhead arm
        readonly property var spots: [Qt.rect(screen.m.x + (screen.m.width - cw) / 2, screen.m.y + Theme.s4, cw, ch),
                                      Qt.rect(screen.m.x + Theme.s4, screen.m.y + Theme.s4, cw, ch),
                                      Qt.rect(screen.m.x + screen.m.width - cw - Theme.s4, screen.m.y + Theme.s4, cw, ch),
                                      // a little lower at the sides, under a name badge at the top of the cell
                                      Qt.rect(screen.m.x + Theme.s4, screen.m.y + Theme.s4 + 120, cw, ch),
                                      Qt.rect(screen.m.x + screen.m.width - cw - Theme.s4, screen.m.y + Theme.s4 + 120, cw, ch)]
        // the heads, the raised arms and the players' name badges (a badge half under the card lost its name)
        readonly property var avoid: {
            const out = [Hud.grow(MirrorMap.headRect(0), Theme.s3), Hud.grow(MirrorMap.headRect(1), Theme.s3),
                         Hud.armRegion(MirrorMap.bodyRect(0)), Hud.armRegion(MirrorMap.bodyRect(1))]
            for (let i = 0; i < cellBadges.count; i++) {
                const bd = cellBadges.itemAt(i)
                if (bd && bd.visible)
                    out.push(Qt.rect(bd.x, bd.y, bd.width, bd.height))
            }
            return out
        }
        property rect spot: spots[0]
        // Chosen when the card appears and re-checked a few times a second (the picture splits into the players'
        // cells during the intro, which moves the heads): it glides to a better spot only when that spot covers
        // clearly less (no flicker between two equal ones).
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
        Behavior on y { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        width: spot.width
        height: spot.height
        spec: {
            const e = screen.ex
            if (!e || !e.poses)
                return {}
            const goal = e.demo && e.demo.to && e.poses[e.demo.to] ? e.demo.to : ""
            return goal ? e.poses[goal] : {}
        }
        name: screen.pick(screen.ex.name)
        caption: screen.tr("games.target.duel")
        accent: Theme.violet
        opacity: screen.stage === "intro" || screen.stage === "count" ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    // ================================================================================================ the band
    //   [ring P-left]        [clock]        [ring P-right]
    //   [disc] caption       ● ● ●         caption [disc]
    //   [=============== tug-of-war ===============]
    //                 one line of commentary
    Item {
        id: arena
        x: screen.band.x
        width: screen.band.width
        y: screen.band.y
        height: screen.band.height

        readonly property string st: screen.stage
        readonly property bool live: st === "live"
        readonly property bool verdict: st === "verdict"
        readonly property bool before: st === "intro" || st === "count"
        readonly property real lineH: Math.ceil(Theme.textMd * 1.15)
        readonly property real rowH: 104
        readonly property real tugH: 60
        readonly property real ringD: Math.round(Math.min(width * 0.27,
                                                          height - rowH - tugH - lineH - 3 * Theme.s2))
        readonly property int need: Math.floor(Kiosk.session.roundCount / 2) + 1
        readonly property bool matchPoint: before && Kiosk.session.roundCount > 1
                                           && Math.max(screen.wins[0] || 0, screen.wins[1] || 0) === need - 1
        readonly property real lead: screen.a - screen.b
        readonly property real liveSeconds: Kiosk.session.stageDuration > 0 ? Kiosk.session.stageDuration : 6.0
        readonly property real liveLeft: Math.max(0, liveSeconds - Kiosk.session.stageTime)

        // One ring per player on the side they are shown: the live match while scoring, the round's mean at the
        // verdict ("평균"), "준비" before the scoring window (never a dimmed 0 %); under it the player's disc (colour is
        // never the only cue) and what the number is.
        Repeater {
            model: 2
            Item {
                id: mr
                required property int index
                readonly property int slot: index
                readonly property bool onLeft: slot === screen.leftSlot
                x: onLeft ? 0 : arena.width - width
                Behavior on x { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
                width: (arena.width - dots.width) / 2 - Theme.s3
                height: arena.ringD + Theme.s2 + arena.rowH
                readonly property QtObject runner: slot === 1 ? Kiosk.runner1 : Kiosk.runner0
                readonly property color tone: Theme.playerColor(slot)
                readonly property real now: arena.live && runner.active ? Number(runner.scoreAbs) || 0 : 0
                readonly property real mean: slot === 1 ? screen.b : screen.a
                readonly property bool won: arena.verdict && screen.winner === slot
                readonly property bool lost: arena.verdict && screen.winner !== slot && screen.winner !== 2
                readonly property real shown: arena.verdict ? mean : now
                property real eased: shown
                Behavior on eased { NumberAnimation { duration: 260; easing.type: Easing.OutCubic } }
                opacity: lost ? 0.5 : 1
                Behavior on opacity { NumberAnimation { duration: Theme.slow } }

                Item {
                    id: ringBox
                    x: mr.onLeft ? 0 : mr.width - width
                    width: arena.ringD
                    height: arena.ringD
                    Halo {
                        anchors.fill: parent
                        radius: width / 2
                        color: mr.tone
                        spread: 40
                        strength: mr.won ? 1 : 0
                        Behavior on strength { NumberAnimation { duration: Theme.slow } }
                    }
                    RingArc {
                        anchors.fill: parent
                        thickness: 28
                        progress: arena.before ? 0 : mr.eased
                        color: mr.tone
                        trackColor: Theme.alpha(mr.tone, 0.16)
                        scale: mr.won ? 1.06 : 1
                        Behavior on scale { NumberAnimation { duration: Theme.slow; easing.type: Easing.OutBack } }
                    }
                    Label {
                        objectName: "duelRingLabel"
                        readonly property real inner: arena.ringD - 2 * 28
                        anchors.centerIn: parent
                        // 0.9 of the inner circle: "Ready" / "100%" at the instruction size (80) fit, and a line that
                        // wide and one line tall still lies inside the circle (corners at 0.48 of its diameter)
                        width: inner * 0.9
                        horizontalAlignment: Text.AlignHCenter
                        text: arena.before ? screen.tr("session.duel.ready")
                                           : screen.tr("results.percent", { "n": Math.round(mr.eased * 100) })
                        size: arena.before ? Theme.textMd : Theme.textLg
                        weight: Theme.black
                        lineHeight: Theme.leadingTight
                        color: arena.before ? Theme.textSoft : mr.tone
                        font.features: Theme.tabular
                        wrapMode: Text.NoWrap
                        maximumLineCount: 1
                        fontSizeMode: Text.HorizontalFit
                        minimumPixelSize: Theme.textMd
                    }
                }
                Row {
                    x: mr.onLeft ? 0 : mr.width - width
                    y: arena.ringD + Theme.s2
                    height: arena.rowH
                    spacing: Theme.s3
                    layoutDirection: mr.onLeft ? Qt.LeftToRight : Qt.RightToLeft
                    PlayerBadge {
                        id: disc
                        anchors.verticalCenter: parent.verticalCenter
                        slot: mr.slot
                        nickname: ""
                        active: (mr.slot === 1 ? Kiosk.player1 : Kiosk.player0).present
                        textSize: Theme.textSm
                    }
                    Label {
                        objectName: "duelReach"
                        anchors.verticalCenter: parent.verticalCenter
                        width: Math.min(implicitWidth, mr.width - disc.width - Theme.s3)
                        visible: text.length > 0
                        role: "instruction"
                        text: arena.verdict ? screen.tr("session.duel.average")
                              : arena.live ? screen.tr("games.duel.reach") : ""
                        color: mr.won ? mr.tone : Theme.textSoft
                        lineHeight: Theme.leadingTight
                        wrapMode: Text.NoWrap
                    }
                }
            }
        }

        // The clock between the rings: round title (intro), 3-2-1 (count), the seconds left with their unit (live),
        // the verdict.
        Item {
            id: clock
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.min(arena.ringD, arena.width - 2 * arena.ringD - 2 * Theme.s3)
            height: arena.ringD
            Label {
                anchors.centerIn: parent
                width: arena.width - 2 * arena.ringD - 2 * Theme.s3
                horizontalAlignment: Text.AlignHCenter
                text: screen.tr("games.duel.round_n", { "n": Kiosk.session.round })
                size: Theme.textLg
                weight: Theme.black
                wrapMode: Text.NoWrap
                fontSizeMode: Text.HorizontalFit
                minimumPixelSize: Theme.textMd
                opacity: arena.st === "intro" ? 1 : 0
                visible: opacity > 0.01
                scale: 0.9 + 0.1 * opacity
                Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
            }
            Label {
                anchors.centerIn: parent
                text: Kiosk.session.countdown > 0 ? Kiosk.session.countdown : ""
                size: Math.round(Math.min(Theme.numeral, clock.height * 0.95))
                weight: Theme.black
                lineHeight: Theme.leadingTight
                font.features: Theme.tabular
                wrapMode: Text.NoWrap
                opacity: arena.st === "count" ? 1 : 0
                visible: opacity > 0.01
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }
            }
            Item {
                anchors.fill: parent
                opacity: arena.live ? 1 : 0
                visible: opacity > 0.01
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }
                RingArc {
                    anchors.fill: parent
                    anchors.margins: Theme.s3
                    thickness: 14
                    progress: arena.liveLeft / arena.liveSeconds
                    color: arena.liveLeft <= 2 ? Theme.amber : Theme.violet
                    trackColor: Theme.alpha(Theme.text, 0.10)
                    capDot: false
                }
                Column {
                    anchors.centerIn: parent
                    Label {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: Math.ceil(arena.liveLeft)
                        size: Theme.textLg
                        weight: Theme.black
                        lineHeight: Theme.leadingTight
                        color: arena.liveLeft <= 2 ? Theme.amber : Theme.text
                        font.features: Theme.tabular
                        wrapMode: Text.NoWrap
                    }
                    Label {
                        objectName: "duelClockUnit"
                        anchors.horizontalCenter: parent.horizontalCenter
                        role: "meta"
                        text: screen.tr("session.duel.seconds_unit")
                        color: Theme.muted
                        lineHeight: Theme.leadingTight
                        wrapMode: Text.NoWrap
                    }
                }
            }
            // The verdict: the winner's colour fills the middle (a tie shows both).
            Item {
                anchors.centerIn: parent
                width: parent.height * 0.8
                height: width
                opacity: arena.verdict ? 1 : 0
                visible: opacity > 0.01
                scale: 0.8 + 0.2 * opacity
                Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
                Rectangle {
                    anchors.fill: parent
                    radius: width / 2
                    color: screen.winner === 2 ? Theme.alpha(Theme.text, 0.10) : Theme.alpha(Theme.playerColor(screen.winner), 0.18)
                    border.width: Theme.hairline + 2
                    border.color: screen.winner === 2 ? Theme.alpha(Theme.text, 0.6) : Theme.playerColor(screen.winner)
                }
                Label {
                    anchors.centerIn: parent
                    text: screen.winner === 2 ? "=" : ("P" + (screen.winner + 1))
                    size: Theme.textLg
                    weight: Theme.black
                    wrapMode: Text.NoWrap
                    color: screen.winner === 2 ? Theme.text : Theme.playerColor(screen.winner)
                }
            }
        }

        // Round dots between the two captions: done rounds in the winner's colour (white for a tie), the current one
        // outlined and breathing while the players get ready.
        Row {
            id: dots
            anchors.horizontalCenter: parent.horizontalCenter
            y: arena.ringD + Theme.s2 + (arena.rowH - height) / 2
            spacing: Theme.s3
            readonly property var decided: (Kiosk.session.roundHistory || []).filter(h => !h.replay)
            Repeater {
                model: Math.max(1, Kiosk.session.roundCount)
                Item {
                    id: dot
                    required property int index
                    readonly property var rec: dots.decided.length > index ? dots.decided[index] : null
                    readonly property bool current: !rec && index === Kiosk.session.round - 1
                    width: 56
                    height: 56
                    Rectangle {
                        anchors.centerIn: parent
                        width: dot.rec ? 48 : 40
                        height: width
                        radius: width / 2
                        color: !dot.rec ? "transparent"
                               : (dot.rec.winner === 2 ? Theme.text : Theme.playerColor(dot.rec.winner))
                        border.width: dot.rec ? 0 : 4
                        border.color: dot.current ? Theme.text : Theme.edge
                        Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Easing.OutBack } }
                        opacity: dot.current ? 0.55 + 0.45 * breath.v : 1
                    }
                }
            }
        }
        QtObject {
            id: breath
            property real v: 1
            SequentialAnimation on v {
                loops: Animation.Infinite
                running: screen.visible && arena.before
                NumberAnimation { to: 0.3; duration: 1000; easing.type: Easing.InOutSine }
                NumberAnimation { to: 1.0; duration: 1000; easing.type: Easing.InOutSine }
            }
        }

        // The tug-of-war across the band: the rope tilts by the difference of the two means (a small gap tilts it a
        // little, a tie keeps the knot in the middle).
        Item {
            id: tug
            objectName: "duelTug"
            y: arena.ringD + Theme.s2 + arena.rowH + Theme.s2
            width: arena.width
            height: arena.tugH
            readonly property color leftColor: Theme.playerColor(screen.leftSlot)
            readonly property color rightColor: Theme.playerColor(screen.rightSlot)
            readonly property real split: Hud.tugSplit(screen.meanOf(screen.leftSlot), screen.meanOf(screen.rightSlot))
            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 12
                anchors.bottomMargin: 12
                radius: height / 2
                color: Theme.track
                clip: true
                Rectangle {
                    width: parent.width * tug.split
                    height: parent.height
                    radius: height / 2
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop { position: 0.0; color: Theme.mix(tug.leftColor, Theme.ink, 0.35) }
                        GradientStop { position: 1.0; color: tug.leftColor }
                    }
                    Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
                }
                Rectangle {
                    x: parent.width * tug.split
                    width: parent.width * (1 - tug.split)
                    height: parent.height
                    radius: height / 2
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop { position: 0.0; color: tug.rightColor }
                        GradientStop { position: 1.0; color: Theme.mix(tug.rightColor, Theme.ink, 0.35) }
                    }
                    Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
                    Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
                }
            }
            Rectangle {  // the knot in the middle of the rope
                x: tug.width * tug.split - width / 2
                anchors.verticalCenter: parent.verticalCenter
                width: 24
                height: tug.height
                radius: 12
                color: Theme.text
                Halo { anchors.fill: parent; radius: parent.radius; color: Theme.text; spread: 18; strength: 0.5 }
                Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
            }
        }

        // One line: get ready / match point / go / who leads / the verdict.
        Label {
            id: line
            x: 0
            width: arena.width
            y: tug.y + tug.height + Theme.s2
            horizontalAlignment: Text.AlignHCenter
            readonly property string txt: {
                const st = arena.st
                if (st === "verdict") {
                    if (Kiosk.session.roundReplay)
                        return screen.tr("games.duel.replay")
                    if (screen.winner === 2)
                        return screen.tr("duel.tie")
                    return screen.tr("duel.round_win", { "name": screen.nameOf(screen.winner === 1 ? 1 : 0) })
                }
                if (st === "intro" || st === "count")
                    return arena.matchPoint ? screen.tr("games.duel.match_point") : screen.tr("duel.get_ready")
                if (st === "live") {
                    if (Kiosk.session.stageTime < 0.9)
                        return screen.tr("duel.go")
                    if (Math.abs(arena.lead) < 0.03)
                        return screen.tr("games.duel.even")
                    return screen.tr("games.duel.lead", { "name": screen.nameOf(arena.lead > 0 ? 0 : 1) })
                }
                return ""
            }
            text: txt
            size: Theme.textMd
            weight: Theme.black
            color: {
                if (arena.verdict)
                    return screen.winner === 2 ? Theme.text : Theme.playerColor(screen.winner)
                if (arena.matchPoint)
                    return Theme.amber
                if (arena.live)
                    return Kiosk.session.stageTime < 0.9 ? Theme.aqua
                           : (Math.abs(arena.lead) < 0.03 ? Theme.textSoft : Theme.playerColor(arena.lead > 0 ? 0 : 1))
                return Theme.textSoft
            }
            wrapMode: Text.NoWrap
            fontSizeMode: Text.HorizontalFit
            minimumPixelSize: Theme.textMd
            lineHeight: Theme.leadingTight
        }
    }

    // ================================================================================================ landscape
    // The information column also holds the coach striking the round's pose.
    Coach {
        id: coach
        visible: screen.wide
        x: screen.c.x + Theme.margin
        y: screen.c.y + Theme.s4
        height: Math.max(240, screen.c.height - Theme.s6)
        width: Math.min(height * 0.8, screen.c.width * 0.42)
        exercise: screen.ex
        accent: Theme.violet
        floor: true
        zoom: 0.9
        seconds: 0.8
        loop: false
        highlight: []
    }
    Column {
        visible: screen.wide
        x: coach.x + coach.width + Theme.s5
        width: screen.c.x + screen.c.width - Theme.margin - x
        y: coach.y + (coach.height - height) / 2
        spacing: Theme.s3
        Label { width: parent.width; key: "duel.same_pose"; color: Theme.violet; weight: Theme.semibold }
        Label { width: parent.width; text: screen.pick(screen.ex.name); size: Theme.textLg; weight: Theme.black }
    }
}
