// CourseScreen - the guided stretch course on the tower zones (UI_DESIGN 2 and 6.6). Stages: Kiosk.session.stage.
//   intro  - zone B: the coach demonstrates, large, on a glass stage; the visitor small in its bottom-right corner;
//            what the move does in plain words. Zone C: today's course as a numbered list. A move that turns the
//            visitor half-way says so, and the coach stands at the first side's facing.
//   ready  - the mirror grows to fill zone B; the ghost appears; 준비… 시작!
//   live   - zone B: mirror + skeleton + ghost and the HUD at eye level (below). Zone C: the PhaseBar (with the time
//            left on the leg), the coach when it is not in the HUD, what the move does, what comes next.
//   result - zone B: stars, score and one word over the dimmed mirror. Zone C: the best moment as a frozen skeleton
//            (no photo) and one tip.
//
// The live HUD (tower; docs/UI_DESIGN.md 4, "HUD rule"): nothing covers the visitor's head, the goal pose (ghost) or
// the arms. The mirror keeps extra room above the head (headroom), and there, at the top of the eye band, sits the
// one instruction of the moment - the cue banner (two lines at most), the "can't see your ..." pill naming the part,
// the turn instruction, or the calm "it's fine to move on" line. Beside the body, on the side opposite the arm or leg
// the move works (Kiosk.runner0.activeSide; both / none: the side the goal pose leaves free) a column holds the coach,
// large, while the visitor finds the pose (the score as a compact pill above it), then - once the score first passes
// 0.6 - the full score / hold ring (the coach glides down to zone C; it comes back on a side change, a new move, or
// 3 s below 0.35). The column is re-checked against MirrorMap.headRect, ghostRect and the arm region of bodyRect a few
// times a second and glides (280 ms) to the other side, or turns compact, rather than cover the body.
// Landscape (the developer monitor) keeps the gauge beside the mirror's top and the cue on its bottom edge.
// "건너뛰기" / "그만하기" sit top right in the crown (the hand reaches them in the intro and result stages only; touch and
// mouse always). The pause veil comes from the ScreenHost.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi
import "../../session/qml/hud.js" as Hud

ScreenBase {
    id: screen

    readonly property string stage: Kiosk.session.stage
    readonly property var ex: Kiosk.session.exercise
    readonly property QtObject runner: Kiosk.runner0
    readonly property bool wide: layout ? layout.landscape : false
    /** Degrees the exercise is best seen turned (positive: toward the visitor's own left), from the compiler. */
    readonly property real facingDeg: ex && ex.facingDeg !== undefined ? ex.facingDeg : 0
    readonly property string facingKey: Math.abs(facingDeg) < 20 ? "" : (facingDeg > 0 ? "course.facing_left" : "course.facing_right")
    /** The leg plan: the engine's (start_exercise reply, 7.F) once it is here, else the library's compile. */
    readonly property var legPlan: Session.extra.legPlan.length > 0 ? Session.extra.legPlan : (ex && ex.legs ? ex.legs : [])
    /** The move turns the visitor between its sides. */
    readonly property bool turnsHalfway: Session.extra.turnsHalfway || (ex && ex.turns === true)
    /** The first leg's planned facing (degrees): the intro's coach stands that way when the move turns. */
    readonly property real firstFacingDeg: legPlan.length > 0 && legPlan[0].facing_deg !== undefined ? Number(legPlan[0].facing_deg) : 0
    /** The coach's path: the demo of the side the runner is on, else the exercise's first move. */
    readonly property var demoPath: {
        const e = screen.ex
        if (!e || !e.poses)
            return null
        const sides = e.sideDemo || {}
        const d = (live && runner.active && sides[runner.side]) ? sides[runner.side] : (e.demo || null)
        if (!d || !d.to || !e.poses[d.to])
            return null
        return { "from": e.poses[d.from] || {}, "to": e.poses[d.to] }
    }
    /** The exercise's authored phrase for the engine's current cue ("" when the cue has none). */
    readonly property string authoredCue: {
        const authored = runner.cueAuthored
        const cues = ex && ex.cues ? ex.cues : {}
        return authored.length > 0 && cues[authored] ? screen.pick(cues[authored]) : ""
    }
    /** The engine's current cue as a phrase (its body part, distance and angle filled in, 7.F). */
    readonly property string cuePhrase: {
        const key = runner.cueKey
        if (key.length === 0)
            return ""
        return (I18n.revision, I18n.cue(key, { "element": runner.cueElement, "distance": runner.cueDistance,
                                               "deg": runner.cueDeg }))
    }
    readonly property bool visibilityCue: runner.cueKey.indexOf("visibility") === 0
    /** The cue line: the authored phrase when it fits the banner, else the generic one (a cue is read
        mid-movement from 2-3 m: a cut-off sentence is worse than a short generic one). Visibility cues go to the
        visibility pill; nothing while the visitor turns (the turn instruction is the one thing on screen). */
    readonly property string cueText: {
        if (!live || !seeing || turning || runner.cueKey.length === 0 || visibilityCue)
            return ""
        if (authoredCue.length > 0 && cueFit.advanceWidth <= cueRoom * 2)
            return authoredCue
        return cuePhrase
    }
    // CueBanner's text room on one line: its width less the arrow badge (height 176 - 32), the gaps and the padding.
    readonly property real cueRoom: cueBand.width - (176 - 32) - Theme.s4 - 16 - Theme.s6 - 8
    TextMetrics {
        id: cueFit
        text: screen.authoredCue
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textMd
        font.letterSpacing: Theme.tracking(Theme.textMd)
    }
    /** The visibility banner's line: the engine's whole phrase ("0.5m 뒤로 가 주세요 · 왼쪽 아래팔이 안 보여요") when it
        fits two lines, else only the step to take (the English phrase ran to three lines and was cut mid-word); the
        part the camera misses is then left out - what to do comes first. */
    readonly property string visPhrase: {
        const p = cuePhrase
        if (!visibilityCue || p.length === 0 || visFit.advanceWidth <= cueRoom * 1.8)
            return p
        const i = p.indexOf(" · ")
        return i > 0 ? p.substring(0, i) : p
    }
    TextMetrics {
        id: visFit
        text: screen.cuePhrase
        font: cueFit.font
    }
    readonly property bool intro: stage === "intro" || stage === "waiting" || stage === ""
    readonly property bool ready: stage === "ready"
    readonly property bool live: stage === "live"
    readonly property bool result: stage === "result"
    readonly property bool hold: live && runner.active && runner.kind === "hold" && runner.holdNeedS > 0
    readonly property bool seeing: runner.canSee
    readonly property bool turning: live && runner.active && runner.turning
    /** The low score is explained by what the camera cannot see (7.F view_limited), not by the visitor. */
    readonly property bool limited: live && runner.active && seeing && runner.viewLimited
    readonly property bool stuck: live && Session.extra.stuck
    readonly property rect m: layout ? layout.mirror : Qt.rect(56, 460, 1225, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property real eyeLow: layout ? layout.eyeBottom : 1280
    readonly property int index: Kiosk.session.exerciseIndex
    readonly property var items: Kiosk.session.courseItems
    readonly property var nextItem: items && index + 1 < items.length ? items[index + 1] : null

    // ---------------------------------------------------------------------------------------------- geometry
    // Picture-in-picture: the visitor small in the bottom-right corner of the coach's stage (intro).
    readonly property real pipW: Math.round(Math.min(m.width * 0.3, 380))
    readonly property rect pip: Qt.rect(m.x + m.width - pipW - Theme.s4, m.y + m.height - Math.round(pipW * 1.4) - Theme.s4,
                                        pipW, Math.round(pipW * 1.4))
    // The coach on the intro stage, large (the words live in zone C, so the figure gets the whole stage).
    readonly property rect coachBig: Qt.rect(m.x + Theme.s4, m.y + 150, m.width - 2 * Theme.s4, m.height - 150 - Theme.s5)
    /** What the move does, in one plain sentence (session.ex_short.<id>); the exercise's first 'about' sentence for
        an exercise without one (an admin's new exercise). The anatomy stays in the quiz and the admin library. */
    readonly property string aboutShort: {
        const id = screen.ex && screen.ex.id ? screen.ex.id : ""
        if (id.length > 0 && (I18n.revision, I18n.has("session.ex_short." + id)))
            return I18n.t("session.ex_short." + id)
        const s = screen.pick(screen.ex.about)
        const i = s.search(/[.!?。](\s|$)/)
        return i >= 0 ? s.slice(0, i + 1) : s
    }
    /** The largest of `sizes` (canvas units) at which `text` needs at most `lines` lines of `width`: Hangul and other
        wide glyphs count one em, Latin about half. Long sentences step down a size instead of being cut off. */
    function fitSize(text, width, lines, sizes) {
        let em = 0
        for (let k = 0; k < text.length; k++)
            em += text.charCodeAt(k) >= 0x1100 ? 1.0 : (text[k] === " " ? 0.3 : 0.56)
        for (let j = 0; j < sizes.length; j++)
            if (Math.ceil(em * sizes[j] * 1.04 / Math.max(1, width)) <= lines)
                return sizes[j]
        return sizes[sizes.length - 1]
    }
    // Zone C: the phase bar along the top edge, then the coach on the left and words on the right.
    readonly property real barH: 150
    readonly property rect cBody: Qt.rect(c.x + Theme.margin, c.y + barH + Theme.s3, c.width - 2 * Theme.margin,
                                          Math.max(200, c.height - barH - Theme.s3 - Theme.s4))
    readonly property rect coachSmall: Qt.rect(cBody.x, cBody.y, Math.min(cBody.width * 0.36, cBody.height * 0.8), cBody.height)
    readonly property rect words: Qt.rect(coachSmall.x + coachSmall.width + Theme.s5, cBody.y,
                                          cBody.x + cBody.width - coachSmall.x - coachSmall.width - 2 * Theme.s5, cBody.height)

    // ------------------------------------------------------------------------------------------------ the HUD
    /** Height of the instruction band at the top of the mirror (above the head: the framing keeps room there). */
    readonly property real bandH: 270
    readonly property rect cueBand: wide ? Qt.rect(m.x + Theme.s4, m.y + m.height - 176 - Theme.s5, m.width - 2 * Theme.s4, 176)
                                         : Qt.rect(m.x + Theme.s4, m.y + Theme.s3, m.width - 2 * Theme.s4, bandH - Theme.s3)
    /** The HUD column: width, the two places it can be, and which one it is in. */
    readonly property real colW: Math.round(Math.min(380, m.width * 0.31))
    readonly property real colY: m.y + bandH + Theme.s3
    /** The column holds a compact score pill and the coach card (about 380 x 720), or the full ring. */
    readonly property real colH: Theme.pillHeight + Theme.s3 + Math.min(720, m.y + m.height - colY - Theme.pillHeight - Theme.s3 - Theme.s4)
    readonly property real hudH: coachUp ? colH : colW
    readonly property var cols: [Qt.rect(m.x + Theme.s3, colY, colW, hudH),
                                 Qt.rect(m.x + m.width - colW - Theme.s3, colY, colW, hudH)]
    /** 0 = left column, 1 = right column (screen sides). */
    property int colIndex: 1
    /** The column covers the body (both places do): the ring turns compact and the coach translucent. */
    property bool colBlocked: false
    readonly property rect col: cols[colIndex]
    /** The coach stands large in the column (until the score first passes 0.6; back on a new side / move / slump). */
    property bool coachUp: true
    property double _lowSince: 0
    property string _lastSide: ""
    property string _lastGoal: ""

    /** Obstacles the HUD must not cover: the head, the goal pose and the arms (canvas units). */
    function obstacles() {
        return [Hud.grow(MirrorMap.headRect(0), Theme.s3), MirrorMap.ghostRect(0), Hud.armRegion(MirrorMap.bodyRect(0))]
    }
    /** Choose the column's side: opposite the side the move works; both / none: the one the goal leaves freer. A side
        that covers the body is left for the other one when that one is clearly freer (hysteresis: no flapping). */
    function relayout() {
        if (wide)
            return
        // The mirror glides from the intro's corner picture to zone B as the ready stage begins: measured mid-glide the
        // body looks small and the column free, and the coach went up into the column only to leave it again a moment
        // later. Decide once the picture is in place (until then the coach waits in zone C).
        const pr = MirrorMap.pictureRect
        if (Math.abs(pr.y - m.y) > 4 || Math.abs(pr.height - m.height) > 4 || Math.abs(pr.width - m.width) > 4)
            return
        const obs = obstacles()
        const side = runner.activeSide
        const want = side === "left" ? 1 : side === "right" ? 0 : -1  // the visitor's own left is the screen's left
        const cost0 = Hud.cost(cols[0], obs), cost1 = Hud.cost(cols[1], obs)
        let pick = want >= 0 ? want : (cost0 + 2000 < cost1 ? 0 : cost1 + 2000 < cost0 ? 1 : colIndex)
        const other = pick === 0 ? 1 : 0
        const costPick = pick === 0 ? cost0 : cost1, costOther = pick === 0 ? cost1 : cost0
        if (costPick > 4000 && costOther + 4000 < costPick)
            pick = other
        colIndex = pick
        const share = (pick === 0 ? cost0 : cost1) / Math.max(1, colW * hudH)
        // Hysteresis: a body swaying at a threshold must not toggle the coach between the column and zone C.
        colBlocked = colBlocked ? share > 0.04 : share > 0.08
        colFull = colFull ? share > 0.12 : share > 0.2
        hudReady = true
    }
    /** The column has been measured against the picture in place (reset when a stage begins). */
    property bool hudReady: false
    /** The column would cover much of the body: the coach stays in zone C (not even translucent over the arm). */
    property bool colFull: false
    Timer {
        interval: 250
        repeat: true
        running: screen.visible && (screen.ready || screen.live) && !screen.wide
        triggeredOnStart: true
        onTriggered: {
            screen.relayout()
            screen.coachStep()
        }
    }
    /** The coach's choreography (see the header). */
    function coachStep() {
        if (ready) {
            coachUp = true
            return
        }
        if (!live || !runner.active)
            return
        const now = Date.now()
        if (coachUp && runner.score >= 0.6 && seeing) {
            coachUp = false
            _lowSince = 0
        } else if (!coachUp) {
            if (runner.score < 0.35) {
                if (_lowSince === 0)
                    _lowSince = now
                else if (now - _lowSince >= 3000)
                    coachUp = true
            } else {
                _lowSince = 0
            }
        }
    }
    // A side change or a new move (a move toward a new goal pose) brings the coach back up.
    Connections {
        target: screen.runner
        function onSideChanged() {
            if (screen.live && screen._lastSide !== "" && screen.runner.side !== screen._lastSide)
                screen.coachUp = true
            screen._lastSide = screen.runner.side
        }
        function onLegChanged() {
            const goal = screen.runner.goal
            if (screen.live && screen.runner.kind === "move" && goal.length > 0 && goal !== "neutral"
                    && screen._lastGoal !== "" && goal !== screen._lastGoal)
                screen.coachUp = true
            if (goal.length > 0 && goal !== "neutral")
                screen._lastGoal = goal
        }
    }
    onStageChanged: {
        if (ready || intro) {
            coachUp = true
            _lastGoal = ""
            _lastSide = ""
            hudReady = false
        }
        // the coach changes zone: intro stage -> zone C / the column, or zone C -> the next move's intro stage
        if (ready || (intro && _prevStage === "result"))
            hopAnim.restart()
        _prevStage = stage
    }
    property string _prevStage: ""
    onCoachInHudChanged: if (!intro) hopAnim.restart()
    /** The coach hops between zones instead of gliding across the mirror (it slid over the visitor's body as the ready
        stage began): it fades out, moves while hidden, and fades in where it lands. */
    property real coachHop: 1
    SequentialAnimation {
        id: hopAnim
        NumberAnimation { target: screen; property: "coachHop"; to: 0; duration: 100 }
        PauseAnimation { duration: 600 }
        NumberAnimation { target: screen; property: "coachHop"; to: 1; duration: 280; easing.type: Theme.easing }
    }

    mirrorRect: intro ? pip : m
    showSkeleton: !intro
    showGhost: ready || live
    dimOutside: true
    // The tower keeps room above the head for the instruction band (the visitor sees their face at eye level).
    headroom: wide ? 0.12 : 0.3
    pointArea: actions.handReach ? actions.pointRect : Qt.rect(0, 0, 0, 0)

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    function tr(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function regionName(r) { return r ? (I18n.revision, I18n.t("part.region." + r)) : "" }

    // ------------------------------------------------------------------------------------------------ crown
    TopBar {
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: screen.pick(screen.ex.name)
        step: screen.index
        steps: Kiosk.session.exerciseCount
        subtitle: Kiosk.session.exerciseCount > 0
                  ? (I18n.revision, I18n.t("course.step", { "index": screen.index + 1, "count": Kiosk.session.exerciseCount }))
                  : ""
        PlayerBadge {
            visible: Kiosk.player0.present
            slot: 0
            nickname: Kiosk.player0.nickname
            textSize: Theme.textSm
        }
    }

    SessionUi.SessionActions {
        id: actions
        area: layout ? layout.crown : Qt.rect(0, 0, 1337, 460)
        // "건너뛰기" in the intro and ready stages, and for touch while a visitor is stuck (no hand pill in live: a
        // raised-hand cursor would collide with the stretches; walk-up courses move on by themselves).
        extra: screen.intro || screen.ready || screen.stuck ? "skip" : ""
    }

    // ------------------------------------------------------------------------------------------------ intro stage
    Item {
        id: introLayer
        x: screen.m.x
        y: screen.m.y
        width: screen.m.width
        height: screen.m.height
        opacity: screen.intro ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

        Panel {
            anchors.fill: parent
            padding: 0
            accent: Theme.aqua
            accentStrength: 0.35
            topColor: Theme.alpha(Theme.panel, 0.72)
            bottomColor: Theme.alpha(Theme.ink, 0.35)
        }
        Column {
            x: Theme.pad
            y: Theme.pad
            spacing: Theme.s2
            Label {
                key: "course.intro_label"
                color: Theme.aqua
                weight: Theme.semibold
            }
            // What it stretches, as a quiet pill.
            Rectangle {
                visible: regionText.text.length > 0
                width: regionText.implicitWidth + 2 * Theme.s4
                height: regionText.implicitHeight + Theme.s2
                radius: height / 2
                color: Theme.alpha(Theme.aqua, 0.10)
                border.width: Theme.hairline
                border.color: Theme.alpha(Theme.aqua, 0.45)
                Label {
                    id: regionText
                    anchors.centerIn: parent
                    text: !screen.ex.region ? ""
                          : (I18n.revision, I18n.has("course.region_line." + screen.ex.region))
                            ? I18n.t("course.region_line." + screen.ex.region)
                            : I18n.t("course.stretches", { "part": screen.regionName(screen.ex.region) })
                    weight: Theme.semibold
                    wrapMode: Text.NoWrap
                }
            }
        }
        // Before it starts: the move is best seen from the side (bottom left; the visitor's picture sits bottom right),
        // and a move that turns the visitor half-way says so.
        Column {
            id: introNotes
            x: Theme.pad
            anchors.bottom: parent.bottom
            anchors.bottomMargin: Theme.pad
            width: screen.pip.x - screen.m.x - Theme.pad - Theme.s4
            spacing: Theme.s3
            Repeater {
                model: [{ "key": screen.facingKey, "icon": "turn", "flip": screen.facingDeg > 0, "on": screen.facingKey.length > 0 },
                        { "key": "session.course.turn_halfway", "icon": "turn", "flip": screen.firstFacingDeg > 0, "on": screen.turnsHalfway }]
                Rectangle {
                    required property var modelData
                    objectName: modelData.key === "session.course.turn_halfway" ? "courseTurn" : ""
                    visible: modelData.on
                    width: Math.min(pillRow.implicitWidth + 2 * Theme.s5, parent.width)
                    height: Math.max(Theme.pillHeight, pillText.height + 2 * Theme.s3)
                    radius: Math.min(height / 2, Theme.radius)
                    color: Theme.alpha(Theme.amber, 0.14)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.amber, 0.6)
                    Row {
                        id: pillRow
                        anchors.centerIn: parent
                        spacing: Theme.s3
                        Icon { anchors.verticalCenter: parent.verticalCenter; name: modelData.icon; size: 72; color: Theme.amber; flipped: modelData.flip }
                        Label {
                            id: pillText
                            anchors.verticalCenter: parent.verticalCenter
                            width: Math.min(implicitWidth, introNotes.width - 2 * Theme.s5 - 72 - Theme.s3)
                            key: modelData.key
                            role: "instruction"
                            color: Theme.text
                            lineHeight: Theme.leadingTight
                        }
                    }
                }
            }
        }
    }

    // Zone C card behind the coach and its words while the visitor follows (ready / live).
    Panel {
        x: screen.cBody.x
        y: screen.cBody.y
        width: screen.cBody.width
        height: screen.cBody.height
        padding: 0
        accent: Theme.aqua
        accentStrength: 0.25
        opacity: screen.ready || screen.live ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    // ---------------------------------------------------------------------------------------- the coach (shared)
    // Intro: large on the stage. Ready / live on the tower: large at eye level in the HUD column while the visitor
    // finds the pose (a glass card; translucent when the column has to overlap the body), else small in zone C.
    // (Not while the visitor turns at a side change: then the turn instruction and its arrow are the one thing.)
    readonly property bool coachInHud: !wide && (ready || live) && coachUp && hudReady && !colFull && !turning
    Item {
        id: coachHolder
        width: screen.width
        height: screen.height
        opacity: screen.coachHop
        visible: opacity > 0.01
        Panel {
            id: coachCard
            readonly property rect r: Qt.rect(screen.col.x, screen.colY + Theme.pillHeight + Theme.s3, screen.colW,
                                              screen.colH - Theme.pillHeight - Theme.s3)
            x: r.x
            y: r.y
            width: r.width
            height: r.height
            padding: 0
            accent: Theme.aqua
            accentStrength: 0.4
            topColor: Theme.alpha(Theme.panel, 0.78)
            bottomColor: Theme.alpha(Theme.ink, 0.62)
            opacity: screen.coachInHud ? (screen.colBlocked ? 0.0 : 1) : 0
            visible: opacity > 0.01
            Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
            Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        }
        Coach {
            id: coach
            objectName: "courseCoach"
            readonly property rect r: screen.intro ? screen.coachBig : (screen.coachInHud ? coachCard.r : screen.coachSmall)
            x: r.x
            y: r.y
            width: r.width
            height: r.height
            Behavior on x { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
            Behavior on y { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
            Behavior on width { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
            Behavior on height { NumberAnimation { duration: 560; easing.type: Easing.InOutCubic } }
            exercise: screen.ex
            path: screen.demoPath
            accent: Theme.aqua
            // The figure (raised hands included) stays inside its card: overhead reaches need about 0.72 of stature above
            // the hips; the narrow HUD card frames a little wider still.
            zoom: screen.intro ? 0.92 : (screen.coachInHud ? 0.95 : 0.86)  // zone C: a side bend's raised arm ran past the card at 0.9
            // A move that turns the visitor half-way: the coach stands at the first side's facing in the intro.
            yaw: screen.intro && screen.turnsHalfway ? -screen.firstFacingDeg : 0
            floor: true
            opacity: screen.result ? 0 : (screen.coachInHud && screen.colBlocked ? 0.55 : 1)
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        }
    }

    // ------------------------------------------------------------------------------------------- ready: 준비… 시작!
    Rectangle {
        id: readyPill
        readonly property bool goNow: Kiosk.session.stageProgress >= 0.62
        x: screen.m.x + (screen.m.width - width) / 2
        y: screen.wide ? screen.m.y + screen.m.height * 0.6 : screen.m.y + Theme.s3 + (screen.bandH - Theme.s3 - height) / 2
        width: readyText.implicitWidth + 2 * Theme.s7
        height: readyText.implicitHeight + Theme.s5
        radius: height / 2
        color: Theme.alpha(Theme.ink, 0.62)
        border.width: Theme.hairline
        border.color: Theme.alpha(goNow ? Theme.aqua : Theme.text, 0.35)
        opacity: screen.ready ? 1 : 0
        visible: opacity > 0.01
        scale: 0.9 + 0.1 * opacity
        Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Label {
            id: readyText
            anchors.centerIn: parent
            key: readyPill.goNow ? "course.go" : "course.ready"
            size: screen.wide ? Theme.textXl : Theme.textLg + 40
            weight: Theme.black
            color: readyPill.goNow ? Theme.aqua : Theme.text
            wrapMode: Text.NoWrap
            lineHeight: Theme.leadingTight
        }
    }

    // --------------------------------------------------------------------------------- live: the score / hold ring
    // Tower: the full ring in the HUD column once the coach has gone to zone C; a compact pill at the column's top
    // while the coach stands there (or when the column has to make way). Landscape: the ring top right of the mirror.
    readonly property bool gaugeShown: live && runner.active && seeing && !turning
    readonly property bool facingShown: live && runner.active && seeing && (turning || !runner.facingOk) && !coachInHud
    readonly property bool ringCompact: !wide && (coachUp || colBlocked || facingShown)
    readonly property real ringD: wide ? Math.round(Math.min(400, m.width * 0.34)) : colW - Theme.s3
    Item {
        id: gauge
        objectName: "courseRing"
        // Placed by an edge, not by x: the compact pill grows and shrinks with its text ("92%" -> "99% · 3초"), and an
        // animated x lagged behind the new width (the pill ran past the mirror for a moment). `edge` is the anchor's
        // canvas x and `align` the share of the width left of it (0 = left edge, 0.5 = centre, 1 = right edge); both
        // ease when the gauge changes column or form, the width never moves the anchored edge.
        readonly property real edgeTo: screen.wide ? screen.m.x + screen.m.width - Theme.s3
                                                   : (screen.ringCompact ? (screen.colIndex === 0 ? screen.col.x : screen.col.x + screen.col.width)
                                                                         : screen.col.x + screen.col.width / 2)
        readonly property real alignTo: screen.wide ? 1 : (screen.ringCompact ? (screen.colIndex === 0 ? 0 : 1) : 0.5)
        property real edge: edgeTo
        property real align: alignTo
        Behavior on edge { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Behavior on align { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        x: edge - align * width
        y: screen.wide ? Math.max(screen.m.y + Theme.s4, screen.eye - 100) : screen.colY
        width: screen.ringCompact ? compactRing.implicitWidth : screen.ringD
        height: screen.ringCompact ? Theme.pillHeight : screen.ringD
        opacity: screen.gaugeShown ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

        ScoreRing {
            id: compactRing
            anchors.fill: parent
            compact: true
            visible: screen.ringCompact
            value: screen.runner.score
            known: screen.seeing && !screen.limited
            holdSeconds: screen.hold ? Math.max(0, screen.runner.holdNeedS - screen.runner.holdS) : -1
        }
        ScoreRing {
            id: scoreRing
            anchors.fill: parent
            visible: !screen.ringCompact && opacity > 0.01
            value: screen.runner.score
            known: screen.seeing && !screen.limited
            label: (I18n.revision, I18n.t("score.label"))
            opacity: screen.hold ? 0 : 1
            scale: 0.9 + 0.1 * opacity
            Behavior on opacity {
                id: scoreFade
                SequentialAnimation {
                    PauseAnimation { duration: scoreFade.targetValue > 0.5 ? Theme.fast + 40 : 0 }
                    NumberAnimation { duration: scoreFade.targetValue > 0.5 ? Theme.normal : Theme.fast; easing.type: Theme.easing }
                }
            }
        }
        HoldRing {
            anchors.fill: parent
            visible: !screen.ringCompact && opacity > 0.01
            // The hold credit, frozen while the visitor turns (it waits, 7.F); a partial or paused rate shows quieter.
            progress: screen.runner.holdNeedS > 0 ? screen.runner.holdS / screen.runner.holdNeedS : 0
            secondsLeft: Math.max(0, screen.runner.holdNeedS - screen.runner.holdS)
            totalSeconds: screen.runner.holdNeedS
            label: (I18n.revision, I18n.t("hold.label"))
            opacity: screen.hold ? (screen.runner.holdRate > 0 ? 1 : 0.6) : 0
            scale: 0.9 + 0.1 * (screen.hold ? 1 : 0)
            Behavior on opacity {
                id: holdFade
                SequentialAnimation {
                    PauseAnimation { duration: holdFade.targetValue > 0.5 ? Theme.fast + 40 : 0 }
                    NumberAnimation { duration: holdFade.targetValue > 0.5 ? Theme.normal : Theme.fast; easing.type: Theme.easing }
                }
            }
        }
    }

    // ------------------------------------------------------------------- live: the one instruction at eye level
    // One thing at a time, in the band above the head: the turn instruction while the visitor turns, the "can't see
    // your ..." pill (naming the part and how far to step), the cue, or the calm line for a visitor who is stuck.
    readonly property string bandKind: !live || !runner.active ? ""
                                       : turning ? "turn"
                                       : (!seeing || limited || visibilityCue) ? "visibility"
                                       : stuck && cueText.length === 0 ? "stuck"
                                       : cueText.length > 0 ? "cue" : ""
    CueBanner {
        id: cue
        objectName: "courseCue"
        x: screen.cueBand.x
        width: screen.cueBand.width
        y: screen.wide ? screen.cueBand.y : screen.cueBand.y + screen.cueBand.height - height
        height: 176
        maxLines: 2
        text: screen.bandKind === "cue" ? screen.cueText : ""
        direction: screen.runner.cueKey.length > 0 ? screen.runner.cueDir : ""
    }
    // The turn at a side change (7.F): "왼쪽으로 돌아 주세요" with the turn glyph, large; the facing hint shows the arrow.
    readonly property real turnDelta: Hud.wrapRad(runner.facingTarget - runner.heading)
    CueBanner {
        id: turnCue
        objectName: "courseTurnCue"
        x: screen.cueBand.x
        width: screen.cueBand.width
        y: cue.y
        height: 176
        maxLines: 2
        accent: Theme.violet
        text: screen.bandKind === "turn" ? screen.tr(screen.turnDelta >= 0 ? "facing.turn_left" : "facing.turn_right") : ""
        direction: screen.turnDelta >= 0 ? "turn_left" : "turn_right"
        minDuration: 0
    }
    // The camera cannot see well enough (or only part of what the leg moves): the engine's visibility cue names the
    // part and how far to step ("0.5m 뒤로 가 주세요 · 왼쪽 아래팔이 안 보여요", two lines, its step glyph); without one,
    // the calm pill. Never a score without evidence, never "try harder" for what the camera cannot see.
    CueBanner {
        id: visCue
        objectName: "courseVisibility"
        x: screen.cueBand.x
        width: screen.cueBand.width
        y: cue.y
        height: 176
        maxLines: 2
        accent: Theme.violet
        minDuration: 600
        text: screen.bandKind === "visibility" && screen.visibilityCue ? screen.visPhrase : ""
        direction: screen.runner.cueKey.length > 0 ? screen.runner.cueDir : ""
    }
    VisibilityHint {
        id: vis
        objectName: "courseVisibilityPill"
        compact: !screen.wide
        x: screen.wide ? screen.m.x + Theme.s4 : screen.cueBand.x + (screen.cueBand.width - width) / 2
        width: screen.wide ? screen.m.width - 2 * Theme.s4 : Math.min(screen.cueBand.width, implicitWidth)
        y: screen.wide ? Math.max(screen.m.y + Theme.s4, screen.eye - 100) + 200 : screen.cueBand.y + screen.cueBand.height - height
        height: screen.wide ? 400 : Theme.pillHeight
        reasonKey: Kiosk.session.visibility.length > 0 ? Kiosk.session.visibility : "visibility.step_back"
        visible: screen.bandKind === "visibility" && !screen.visibilityCue
    }
    // A visitor who cannot do the move is never stuck (V9): a calm line, and a walk-up course moves on by itself.
    Rectangle {
        id: stuckPill
        objectName: "courseStuck"
        x: screen.cueBand.x + (screen.cueBand.width - width) / 2
        y: screen.wide ? screen.cueBand.y : screen.cueBand.y + screen.cueBand.height - height
        width: Math.min(screen.cueBand.width, stuckText.implicitWidth + 2 * Theme.s5)
        height: Math.max(Theme.pillHeight, stuckText.height + 2 * Theme.s3)
        radius: Math.min(height / 2, Theme.radius)
        color: Theme.alpha(Theme.ink, 0.82)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.aqua, 0.6)
        opacity: screen.bandKind === "stuck" ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        Label {
            id: stuckText
            x: Theme.s5
            width: Math.min(implicitWidth, screen.cueBand.width - 2 * Theme.s5)
            anchors.verticalCenter: parent.verticalCenter
            horizontalAlignment: Text.AlignHCenter
            role: "instruction"
            key: Session.extra.movingOn ? "session.course.moving_on" : "session.course.move_on"
            color: Theme.text
            lineHeight: Theme.leadingTight
        }
    }

    // Facing: the move is best seen from another side, or the visitor is turning at a side change (toward the leg's
    // planned facing when the engine sends it, 7.F). In the HUD column under the score (tower), top left (landscape).
    FacingHint {
        objectName: "courseFacing"
        x: screen.wide ? screen.m.x + Theme.s4 : screen.col.x + (screen.col.width - width) / 2
        y: screen.wide ? Math.max(screen.m.y + Theme.s4, screen.eye - 100) : screen.colY + Theme.pillHeight + Theme.s3
        width: screen.wide ? Math.min(460, screen.m.width * 0.38) : screen.colW - Theme.s3
        height: width * 1.22
        Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        heading: screen.runner.heading
        radians: true
        target: screen.runner.hasFacingTarget ? screen.runner.facingTarget : 0
        opacity: screen.facingShown ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }

    // Side change ("이번엔 오른쪽"), in the instruction band for a few seconds.
    Toast {
        id: sideToast
        x: screen.cueBand.x
        y: screen.wide ? Math.max(screen.m.y + Theme.s4, screen.eye - 100) + Theme.s3 : screen.cueBand.y
        width: screen.wide ? screen.m.width - screen.ringD - 3 * Theme.s4 : screen.cueBand.width
        duration: 2600
        Connections {
            target: Kiosk
            function onEventRaised(kind, slot, data) {
                if (kind === "side_change" && slot === 0 && Kiosk.session.sideNotice.length > 0)
                    sideToast.show((I18n.revision, I18n.t(Kiosk.session.sideNotice)), "info")
            }
        }
    }

    // ----------------------------------------------------------------------------------- result card over the mirror
    Item {
        x: screen.m.x
        y: screen.m.y
        width: screen.m.width
        height: screen.m.height
        opacity: screen.result ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        Rectangle {
            anchors.fill: parent
            radius: Theme.radius
            color: Theme.alpha(Theme.ink, 0.72)
        }
        // a single expanding ring: success without confetti
        Rectangle {
            anchors.centerIn: card
            width: 320
            height: 320
            radius: 160
            color: "transparent"
            border.width: 6
            border.color: Theme.scoreColor(Kiosk.session.lastScore)
            opacity: 0
            SequentialAnimation on scale {
                running: screen.result
                NumberAnimation { from: 0.6; to: 3.4; duration: 1300; easing.type: Easing.OutCubic }
            }
            SequentialAnimation on opacity {
                running: screen.result
                NumberAnimation { from: 0.8; to: 0; duration: 1300; easing.type: Easing.OutQuad }
            }
        }
        Column {
            id: card
            anchors.horizontalCenter: parent.horizontalCenter
            y: Math.max(Theme.s6, screen.eye - screen.m.y)
            spacing: Theme.s4
            Label {
                anchors.horizontalCenter: parent.horizontalCenter
                key: "course.result_label"
                color: Theme.muted
                weight: Theme.semibold
            }
            StarRow {
                anchors.horizontalCenter: parent.horizontalCenter
                count: 3
                value: screen.result ? Kiosk.session.lastStars : 0
                starSize: 190
            }
            Label {
                anchors.horizontalCenter: parent.horizontalCenter
                property real shown: 0
                text: Math.round(shown * 100) + "%"
                size: Theme.numeral
                weight: Theme.black
                color: Theme.scoreColor(Kiosk.session.lastScore)
                font.features: Theme.tabular
                NumberAnimation on shown {
                    running: screen.result
                    from: 0; to: Kiosk.session.lastScore; duration: 900; easing.type: Easing.OutCubic
                }
            }
            Label {
                anchors.horizontalCenter: parent.horizontalCenter
                key: Kiosk.session.lastStars >= 3 ? "course.great" : Kiosk.session.lastStars === 2 ? "course.good" : "course.nice_try"
                size: Theme.textLg
                weight: Theme.black
            }
        }
    }

    // ------------------------------------------------------------------------------------------------- zone C
    // The phase bar, with the time left on the leg as a thin line (the engine's leg clock once scoring v2 sends it,
    // else the live stage's clock); dimmed and held while the visitor turns.
    PhaseBar {
        x: screen.c.x + Theme.margin
        width: screen.c.width - 2 * Theme.margin
        y: screen.c.y + Theme.s5
        height: screen.barH - Theme.s5
        legs: screen.ex.legs ? screen.ex.legs : 1
        current: screen.runner.leg
        phase: screen.runner.phase
        reps: screen.runner.reps
        repsTotal: screen.runner.repsTotal
        frozen: screen.turning
        timeProgress: !screen.live ? -1
                      : screen.runner.legTimeoutS > 0 ? Math.min(1, screen.runner.legTimeS / screen.runner.legTimeoutS)
                      : Kiosk.session.stageDuration > 0 ? Math.min(1, Kiosk.session.stageTime / Kiosk.session.stageDuration) : -1
        opacity: screen.live && screen.runner.active ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }

    // Beside the coach: what the move does and what comes next (the whole card while the coach is up in the HUD).
    Column {
        x: screen.coachInHud ? screen.cBody.x + Theme.s5 : screen.words.x
        width: screen.coachInHud ? screen.cBody.width - 2 * Theme.s5 : screen.words.width
        y: screen.words.y + Math.max(0, (screen.words.height - implicitHeight) / 2)
        spacing: Theme.s3
        opacity: screen.ready || screen.live ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        Label {
            width: parent.width
            key: "course.follow"
            color: Theme.aqua
            weight: Theme.semibold
        }
        Label {
            width: parent.width
            text: screen.aboutShort
            size: screen.fitSize(text, width, 3, [Theme.textMd, 62, Theme.textSm])
            weight: Theme.semibold
            maximumLineCount: 4
            elide: Text.ElideRight
            lineHeight: 1.1
        }
        Label {
            width: parent.width
            text: Kiosk.session.quizNext ? (I18n.revision, I18n.t("session.course.quiz_next"))
                  : screen.nextItem ? (I18n.revision, I18n.t("course.next_up", { "name": screen.pick(screen.nextItem.name) }))
                  : (I18n.revision, I18n.t("course.last"))
            color: Kiosk.session.quizNext ? Theme.violet : Theme.muted
            elide: Text.ElideRight
            maximumLineCount: 1
        }
    }

    // Result: the best moment, frozen (landmarks only - no photo), and one tip.
    Panel {
        id: bestPanel
        x: screen.coachSmall.x
        y: screen.coachSmall.y
        width: screen.coachSmall.width
        height: screen.coachSmall.height
        padding: 0
        accent: Theme.aqua
        accentStrength: 0.4
        opacity: screen.result && Kiosk.session.bestBox.length === 4 ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        Label {
            id: bestLabel
            x: Theme.s4
            y: Theme.s3
            width: parent.width - 2 * Theme.s4
            key: "course.best"
            color: Theme.aqua
            weight: Theme.semibold
            // the small card is narrow: "Best moment" takes two lines rather than an ellipsis
            wrapMode: Text.WordWrap
            elide: Text.ElideRight
            maximumLineCount: 2
            lineHeight: Theme.leadingTight
        }
        SkeletonItem {
            id: best
            // The best pose's box fitted at the area's own aspect, the figure 80 % of the card's height (head circle
            // and all; nothing is stretched).
            readonly property var box: Kiosk.session.bestBox
            readonly property real aspect: width / Math.max(1, height)
            readonly property real share: Math.min(0.8 * bestPanel.height / Math.max(1, height), 0.92)
            readonly property rect fitted: {
                if (!box || box.length !== 4)
                    return Qt.rect(0, 0, 0, 0)
                let h = box[3] / share, w = box[2] * 1.15
                if (w / h < aspect) w = h * aspect
                else h = w / aspect
                return Qt.rect(box[0] + box[2] / 2 - w / 2, box[1] + box[3] / 2 - h / 2, w, h)
            }
            x: Theme.s3
            y: bestLabel.y + bestLabel.height
            width: parent.width - 2 * Theme.s3
            height: parent.height - y - Theme.s2
            style: "live"
            mirrored: true
            sourceRect: fitted
            sourceWidth: Kiosk.sourceWidth
            sourceHeight: Kiosk.sourceHeight
            strokeWidth: 14
            baseColor: Theme.alpha(Theme.text, 0.85)
            goodColor: Theme.aqua
            warnColor: Theme.amber
            Component.onCompleted: Kiosk.registerSkeleton(best, 0, "best")
            Component.onDestruction: Kiosk.unregisterSkeleton(best)
        }
    }
    Column {
        x: screen.words.x
        width: screen.words.width
        y: screen.words.y + Math.max(0, (screen.words.height - implicitHeight) / 2)
        spacing: Theme.s3
        opacity: screen.result ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        Label {
            width: parent.width
            key: "course.tip_label"
            color: Theme.amber
            weight: Theme.semibold
        }
        Label {
            width: parent.width
            key: "course.tip"
            size: Theme.textMd
            weight: Theme.semibold
            lineHeight: 1.1
        }
        Label {
            width: parent.width
            text: Kiosk.session.quizNext ? (I18n.revision, I18n.t("session.course.quiz_next"))
                  : screen.nextItem ? (I18n.revision, I18n.t("course.next_up", { "name": screen.pick(screen.nextItem.name) }))
                  : (I18n.revision, I18n.t("course.last_done"))
            color: Kiosk.session.quizNext ? Theme.violet : Theme.muted
            elide: Text.ElideRight
            maximumLineCount: 1
        }
    }

    // Intro, zone C: one sentence on what the move does, then today's course in order (a window of at most four
    // rows around the current move; rows shrink to fit a short zone C on re-flowed screens).
    // A course item behind a gate (head-down folds in a staffed class): its caution replaces the sentence.
    readonly property var gate: Kiosk.session.gate
    readonly property bool gated: gate && gate.title !== undefined
    Label {
        id: introAbout
        x: screen.c.x + Theme.margin
        width: screen.c.width - 2 * Theme.margin
        y: screen.c.y + Theme.s4
        text: screen.gated ? screen.pick(screen.gate.notice) : screen.aboutShort
        size: screen.gated ? Theme.textSm : screen.fitSize(text, width, 3, [Theme.textMd, 62, Theme.textSm])
        weight: Theme.semibold
        lineHeight: 1.1
        maximumLineCount: screen.gated ? 4 : 3
        elide: Text.ElideRight
        topPadding: screen.gated ? gateTitle.height + Theme.s2 : 0
        opacity: screen.intro && text.length > 0 ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        Label {
            id: gateTitle
            visible: screen.gated
            width: parent.width
            text: screen.gated ? screen.pick(screen.gate.title) : ""
            size: Theme.textMd
            weight: Theme.black
            color: Theme.amber
            elide: Text.ElideRight
            maximumLineCount: 1
        }
    }
    Column {
        id: sequence
        readonly property int total: screen.items ? screen.items.length : 0
        readonly property int shown: Math.min(4, total)
        readonly property int first: Math.max(0, Math.min(screen.index - 1, total - shown))
        readonly property real topY: introAbout.text.length > 0 ? introAbout.y + introAbout.height + Theme.s5 : screen.c.y + Theme.s5
        readonly property real rowH: Math.max(60, Math.min(96, (screen.c.y + screen.c.height - topY - 70 - Theme.s4) / Math.max(1, shown) - spacing))
        x: screen.c.x + Theme.margin
        width: screen.c.width - 2 * Theme.margin
        y: topY
        spacing: Theme.s1
        opacity: screen.intro && shown > 0 ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        Label {
            key: "course.sequence"
            color: Theme.muted
            weight: Theme.semibold
        }
        Repeater {
            model: screen.items ? screen.items.slice(sequence.first, sequence.first + sequence.shown) : []
            Item {
                id: row
                required property var modelData
                required property int index
                readonly property int number: sequence.first + index
                readonly property bool done: number < screen.index
                readonly property bool current: number === screen.index
                width: parent.width
                height: sequence.rowH
                Rectangle {
                    id: disc
                    anchors.verticalCenter: parent.verticalCenter
                    width: Math.min(84, sequence.rowH - 12)
                    height: width
                    radius: width / 2
                    color: row.done ? Theme.alpha(Theme.aqua, 0.85) : row.current ? Theme.alpha(Theme.aqua, 0.14) : "transparent"
                    border.width: row.done ? 0 : 4
                    // a step still to come has a visible edge (Theme.edge carries meaning; line is decoration only)
                    border.color: row.current ? Theme.aqua : Theme.edge
                    Halo { visible: row.current; anchors.fill: parent; radius: parent.radius; color: Theme.aqua; spread: 26; strength: 0.9 }
                    Label {
                        anchors.centerIn: parent
                        visible: !row.done
                        text: row.number + 1
                        weight: Theme.black
                        color: row.current ? Theme.aqua : Theme.muted
                        font.features: Theme.tabular
                    }
                    Icon { anchors.centerIn: parent; visible: row.done; name: "check"; size: 54; color: Theme.ink; weight: 3.4 }
                }
                Label {
                    anchors.left: disc.right
                    anchors.leftMargin: Theme.s4
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    text: screen.pick(row.modelData.name)
                    size: row.current ? Theme.textMd : Theme.textSm
                    weight: row.current ? Theme.black : Theme.semibold
                    color: row.current ? Theme.text : Theme.muted
                    elide: Text.ElideRight
                    maximumLineCount: 1
                }
            }
        }
    }
}
