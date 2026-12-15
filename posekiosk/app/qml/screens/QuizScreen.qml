// QuizScreen - the body quiz between course exercises (UI_DESIGN 6.6), run by the games package (Games.quiz).
//
// A question about the body or about stretching safely, at eye level; below it two answer cards, each with a
// mannequin demonstrating its pose. The visitor answers by doing one of the poses (the engine identifies it and the
// card's ring fills while the pose is held) or by resting the hand cursor on a card (dwell; touch and mouse tap).
// O / X questions use two fixed gestures: O = both arms up, X = the star pose. Then the reveal: "정답이에요!" or
// "아쉬워요!", the right card glowing with a check, and one line on why - the cards step down to make room for it.
//
// Tower: crown = title, region and the time ring; zone B = question (eye level) and the two cards; zone C = the
// visitor's own mirror with the hints. Landscape: the mirror on the left half, everything else in the right column.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../games/qml"
import "../../session/qml" as SessionUi

ScreenBase {
    id: screen

    readonly property QtObject q: Games.quiz
    readonly property string phase: q.active ? q.phase : ""
    readonly property bool asking: phase === "ask"
    readonly property bool revealed: phase === "reveal" || phase === "done"
    readonly property var question: q.question || ({})
    readonly property bool ox: question.kind === "ox"
    readonly property var answers: q.answers || []
    readonly property bool wide: layout ? layout.landscape : false
    readonly property real k: layout ? layout.k : 1
    readonly property bool tight: !wide && k < 0.8
    readonly property rect m: layout ? layout.mirror : Qt.rect(60, 460, 1217, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property bool lockOn: q.lock.length > 1 && (Number(q.lock[0]) > 0 || Number(q.lock[1]) > 0)
    /** The card the visitor's pose resembles (a clear lead in the identification meters), or -1. */
    readonly property int nearest: {
        if (!asking || q.meter.length < 2)
            return -1
        if (lockOn)
            return Number(q.lock[0]) >= Number(q.lock[1]) ? 0 : 1
        const a = Number(q.meter[0]), b = Number(q.meter[1])
        return Math.max(a, b) < 0.5 || Math.abs(a - b) < 0.08 ? -1 : (a >= b ? 0 : 1)
    }

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    function tr(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function answer(i) { return answers.length > i ? answers[i] : ({}) }
    function letterColor(i) { return ox ? (i === 0 ? Theme.aqua : Theme.coral) : (i === 0 ? Theme.violet : Theme.amber) }

    // ---------------------------------------------------------------------------------------------- geometry
    // The question block sits at eye level; the cards fill the rest of zone B (or of the information column) and
    // step down at the reveal so the explanation fits under the verdict.
    readonly property rect column: wide ? Qt.rect(layout.infoX, 420, layout.infoW, layout.h - 420 - 300)
                                        : Qt.rect(m.x, m.y + Theme.s4, m.width, m.height - Theme.s4)
    readonly property real qShare: revealed ? 0.50 : 0.36
    readonly property real cardsTop: column.y + Math.round(column.height * qShare)
    readonly property rect cards: Qt.rect(column.x, cardsTop, column.width, column.y + column.height - cardsTop)
    readonly property rect qRect: Qt.rect(column.x, column.y, column.width, cardsTop - column.y - Theme.s4)
    // Zone C (tower): the visitor's own mirror on the left, hints on the right.
    readonly property rect cBody: Qt.rect(c.x + Theme.margin, c.y + Theme.s4, c.width - 2 * Theme.margin,
                                          Math.max(240, c.height - Theme.s6))
    readonly property rect mini: Qt.rect(cBody.x, cBody.y, Math.round(Math.min(cBody.width * 0.44, cBody.height * 0.78)),
                                         cBody.height)

    mirrorRect: wide ? m : mini
    showSkeleton: true
    showGhost: false
    dimOutside: true
    mirrorFocus: "players"
    // The hand cursor reaches the cards from above the question (arms raised in an answer pose rest the cursor on the
    // question, never on a card); while a pose is being confirmed the cards do not take dwell.
    pointArea: asking ? Qt.rect(column.x, qRect.y, column.width, cards.y + cards.height - qRect.y) : Qt.rect(0, 0, 0, 0)

    // =========================================================================================== crown
    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: screen.tr("games.quiz.title")
        accent: Theme.amber
        subtitle: screen.question.region ? screen.tr("games.quiz.region." + screen.question.region)
                                         : (screen.question.kind ? screen.tr("games.quiz.region.tips") : "")
        // Time left to answer.
        Item {
            width: 150
            height: 150
            opacity: screen.asking ? 1 : 0
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
            readonly property bool hurry: screen.asking && screen.q.timeLeft <= 5
            RingArc {
                anchors.fill: parent
                thickness: 14
                progress: screen.q.answerSeconds > 0 ? screen.q.timeLeft / screen.q.answerSeconds : 0
                color: parent.hurry ? Theme.amber : Theme.violet
                capDot: false
            }
            Text {
                id: secs
                anchors.centerIn: parent
                // Frozen once the question is answered (the ring fades out with the last second it showed).
                text: "" + Math.ceil(screen.q.answerSeconds)
                Connections {
                    target: screen.q
                    function onTimeLeftChanged() { if (screen.asking) secs.text = "" + Math.ceil(screen.q.timeLeft) }
                }
                color: parent.hurry ? Theme.amber : Theme.text
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textMd
                font.features: Theme.tabular
            }
        }
    }

    // The way out (touch and mouse; the hand cursor is kept on the cards while the question is asked).
    SessionUi.SessionActions {
        area: layout ? layout.crown : Qt.rect(0, 0, 1337, 460)
    }

    // =========================================================================================== question
    Item {
        id: qBlock
        x: screen.qRect.x
        y: screen.qRect.y
        width: screen.qRect.width
        height: screen.qRect.height

        // Asking: kicker, the question, how to answer.
        Column {
            id: askCol
            width: parent.width
            y: Math.max(0, (qBlock.height - height) / 2)
            spacing: Theme.s3
            opacity: screen.revealed || screen.phase === "" ? 0 : 1
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: kicker.implicitWidth + 2 * Theme.s4
                height: 96
                radius: height / 2
                color: Theme.alpha(Theme.amber, screen.phase === "intro" ? 0.18 : 0.08)
                border.width: Theme.hairline
                border.color: Theme.alpha(Theme.amber, screen.phase === "intro" ? 0.9 : 0.4)
                Behavior on color { ColorAnimation { duration: Theme.normal } }
                Text {
                    id: kicker
                    anchors.centerIn: parent
                    text: screen.phase === "intro" ? screen.tr("games.quiz.intro")
                          : (screen.ox ? screen.tr("games.quiz.kind_ox") : screen.tr("games.quiz.kind_which"))
                    color: Theme.amber
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textSm
                }
            }
            Text {
                id: questionText
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: screen.pick(screen.question.text)
                color: Theme.text
                wrapMode: Text.WordWrap
                readonly property int px: screen.tight || screen.wide ? Theme.textMd : Theme.textLg
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: px
                font.letterSpacing: Theme.tracking(px)
                lineHeight: 1.08
                renderType: Text.CurveRendering
                // The question rises in during the intro.
                property real rise: 0
                transform: Translate { y: questionText.rise }
            }
            Label {
                objectName: "quizHow"
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                role: "instruction"
                key: screen.ox ? "games.quiz.how_ox" : "games.quiz.how"
                opacity: screen.asking ? 1 : 0
                Behavior on opacity { NumberAnimation { duration: Theme.slow } }
            }
        }

        // Reveal: the verdict and why.
        Column {
            id: revealCol
            width: parent.width
            y: Math.max(0, (qBlock.height - height) / 2)
            spacing: Theme.s3
            opacity: screen.revealed ? 1 : 0
            visible: opacity > 0.01
            scale: 0.96 + 0.04 * opacity
            // Comes in after the question has gone (no two texts on top of each other).
            Behavior on opacity {
                SequentialAnimation {
                    PauseAnimation { duration: screen.revealed ? Theme.fast : 0 }
                    NumberAnimation { duration: Theme.slow; easing.type: Theme.easing }
                }
            }
            readonly property bool answered: screen.q.chosen >= 0
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: !revealCol.answered ? screen.tr("games.quiz.timeout")
                      : (screen.q.correct ? screen.tr("games.quiz.correct") : screen.tr("games.quiz.nice_try"))
                color: !revealCol.answered ? Theme.textSoft : (screen.q.correct ? Theme.aqua : Theme.amber)
                readonly property int px: revealCol.answered && !screen.tight ? Theme.textXl : Theme.textLg
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: px
                font.letterSpacing: Theme.tracking(px)
                renderType: Text.CurveRendering
            }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                visible: !screen.q.correct
                text: {
                    const a = screen.answer(screen.q.correctPosition)
                    return a.letter ? screen.tr("games.quiz.answer_is", { "label": a.letter + " · " + screen.pick(a.label) }) : ""
                }
                color: Theme.aqua
                wrapMode: Text.WordWrap
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.pixelSize: Theme.textMd
            }
            // Why: a glass card with the explanation.
            Item {
                width: parent.width
                height: whyCol.implicitHeight + 2 * Theme.s5
                Panel {
                    anchors.fill: parent
                    accent: Theme.amber
                    accentStrength: 0.5
                }
                Column {
                    id: whyCol
                    x: Theme.s5
                    y: Theme.s5
                    width: parent.width - 2 * Theme.s5
                    spacing: Theme.s2
                    Text {
                        text: screen.tr("games.quiz.why")
                        color: Theme.amber
                        font.family: Theme.fontFamily
                        font.weight: Theme.black
                        font.pixelSize: Theme.textSm
                    }
                    Text {
                        width: parent.width
                        text: screen.pick(screen.question.explain)
                        color: Theme.text
                        wrapMode: Text.WordWrap
                        font.family: Theme.fontFamily
                        font.weight: Theme.semibold
                        font.pixelSize: screen.tight || screen.wide ? Theme.textSm : Theme.textMd
                        lineHeight: 1.12
                    }
                }
            }
        }
    }
    Connections {
        target: screen.q
        function onPhaseChanged() {
            if (screen.q.phase === "intro")
                riseIn.restart()
        }
    }
    NumberAnimation { id: riseIn; target: questionText; property: "rise"; from: 60; to: 0; duration: 700; easing.type: Easing.OutCubic }

    // =========================================================================================== cards
    Item {
        id: cardRow
        x: screen.cards.x
        y: screen.cards.y
        width: screen.cards.width
        height: screen.cards.height
        Behavior on y { NumberAnimation { duration: Theme.slow + 140; easing.type: Theme.easingInOut } }
        Behavior on height { NumberAnimation { duration: Theme.slow + 140; easing.type: Theme.easingInOut } }
        readonly property real gap: Theme.s4
        readonly property real cardW: (width - gap) / 2

        Repeater {
            model: 2
            QuizCard {
                id: card
                required property int index
                readonly property var a: screen.answer(index)
                x: index * (cardRow.cardW + cardRow.gap)
                width: cardRow.cardW
                height: cardRow.height
                // Cards rise in one after the other when the question appears.
                enter: 0
                letter: a.letter || (screen.ox ? "OX"[index] : "AB"[index])
                label: screen.pick(a.label)
                spec: a.spec || ({})
                accent: screen.letterColor(index)
                phase: screen.phase === "done" ? "reveal" : screen.phase
                meter: screen.q.meter.length > index ? Number(screen.q.meter[index]) : 0
                lock: screen.q.lock.length > index ? Number(screen.q.lock[index]) : 0
                isCorrect: screen.q.correctPosition === index
                chosen: screen.q.chosen === index
                dwellEnabled: screen.asking && !screen.lockOn
                demoDelay: 80 + index * 650
                compact: screen.tight || screen.wide
                onPicked: Games.chooseAnswer(index)
                NumberAnimation on enter { id: enterAnim; running: false; to: 1; duration: Theme.slow + 200; easing.type: Easing.OutCubic }
                function show() {
                    enterTimer.interval = 60 + index * 140
                    enterTimer.restart()
                }
                Timer { id: enterTimer; onTriggered: { card.enter = 0; enterAnim.restart() } }
                Component.onCompleted: if (screen.phase !== "") show()
                Connections {
                    target: screen
                    function onPhaseChanged() {
                        if (screen.phase === "intro")
                            card.show()
                        else if (screen.phase === "")
                            card.enter = 0
                    }
                }
            }
        }
    }

    // =========================================================================================== zone C (tower)
    Column {
        id: hints
        visible: !screen.wide
        x: screen.mini.x + screen.mini.width + Theme.s5
        width: screen.cBody.x + screen.cBody.width - x
        y: screen.mini.y + Theme.s4
        spacing: Theme.s4
        opacity: screen.asking ? 1 : (screen.revealed ? 0 : 0.6)
        Behavior on opacity { NumberAnimation { duration: screen.revealed ? Theme.fast : Theme.slow } }
        // What the engine sees: the card the visitor's pose resembles, then "hold it" while it confirms.
        Row {
            spacing: Theme.s3
            readonly property int near: screen.nearest
            Icon {
                name: "person"; size: 72; anchors.verticalCenter: parent.verticalCenter
                color: parent.near >= 0 ? screen.letterColor(parent.near) : Theme.amber
            }
            Label {
                objectName: "quizHowPose"
                width: hints.width - 72 - Theme.s3
                anchors.verticalCenter: parent.verticalCenter
                role: "instruction"
                text: parent.near < 0 ? screen.tr("games.quiz.how_pose")
                      : screen.tr(screen.lockOn ? "games.quiz.hold_it" : "games.quiz.near",
                                  { "letter": screen.answer(parent.near).letter || "" })
                color: parent.near >= 0 ? screen.letterColor(parent.near) : Theme.text
                weight: Theme.black
                maximumLineCount: 3
            }
        }
        Row {
            spacing: Theme.s3
            Icon { name: "hand_raised"; size: 72; color: Theme.aqua; anchors.verticalCenter: parent.verticalCenter }
            Label {
                objectName: "quizHowPoint"
                width: hints.width - 72 - Theme.s3
                anchors.verticalCenter: parent.verticalCenter
                role: "instruction"
                key: "games.quiz.how_point"
                maximumLineCount: 3
            }
        }
        // While the engine reads the pose: a slow breathing line.
        Text {
            id: matching
            width: hints.width
            text: screen.tr("games.quiz.matching")
            color: Theme.muted
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
            property real breath: 1
            opacity: screen.asking && screen.q.identifying && screen.nearest < 0 ? breath : 0
            SequentialAnimation on breath {
                loops: Animation.Infinite
                running: screen.asking && screen.q.identifying
                NumberAnimation { to: 0.45; duration: 1000; easing.type: Easing.InOutSine }
                NumberAnimation { to: 1.0; duration: 1000; easing.type: Easing.InOutSine }
            }
        }
    }
    // At the reveal zone C says what comes next.
    Text {
        visible: !screen.wide
        x: hints.x
        width: hints.width
        y: screen.mini.y + (screen.mini.height - height) / 2
        text: screen.tr("games.quiz.back_to_course")
        color: Theme.textSoft
        wrapMode: Text.WordWrap
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textMd
        opacity: screen.revealed ? 1 : 0
        Behavior on opacity {
            SequentialAnimation {
                PauseAnimation { duration: screen.revealed ? Theme.fast + 60 : 0 }
                NumberAnimation { duration: Theme.slow }
            }
        }
    }
}
