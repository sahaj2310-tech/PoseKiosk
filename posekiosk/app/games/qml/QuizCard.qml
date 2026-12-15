// QuizCard - one answer of the body quiz: its letter (A / B, or O / X), a mannequin showing the answer pose, the
// pose's name, how closely the visitor's own pose matches it (a meter filling in the letter's colour) and the
// confirmation ring around the letter (the pose held for a second, or the hand cursor resting on the card).
// The figure demonstrates the move once when the question appears (standing -> the answer pose, 1.4 s) and then stays
// in the pose with a slow turn, so the card always shows what its label says (visitors answer by copying it).
// At the reveal the right answer lifts and glows aqua with a check; the other card steps back. The visitor's own
// choice wears a small "내 답" tag.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property string letter: "A"
    property string label: ""
    /** Anatomical pose spec of the answer (from the exercise library). */
    property var spec: ({})
    property color accent: Theme.violet
    /** "" | "intro" | "ask" | "reveal". */
    property string phase: "ask"
    /** Smoothed identification score of this answer, 0..1. */
    property real meter: 0
    /** Confirmation of this answer by pose, 0..1. */
    property real lock: 0
    property bool isCorrect: false
    property bool chosen: false
    /** The hand cursor / touch / mouse may pick this card. */
    property bool dwellEnabled: false
    /** Delay of the mannequin's slow turn (ms), so two cards do not move in lockstep. */
    property int demoDelay: 0
    property bool compact: false

    signal picked()

    /** Entrance 0..1 (the screen animates it: the card rises and fades in). */
    property real enter: 1

    readonly property bool revealed: phase === "reveal"
    readonly property real confirm: Math.max(lock, dwell.progress)
    readonly property real badgeD: compact ? 116 : 150

    property real _dim: revealed && !isCorrect ? 0.42 : 1
    Behavior on _dim { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    opacity: enter * _dim
    scale: revealed ? (isCorrect ? 1.0 : 0.96) : 1
    Behavior on scale { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    transform: Translate { y: (1 - root.enter) * 90 }
    // A dimmed card fades as one picture (the mannequin's overlapping parts must not show through each other).
    layer.enabled: opacity < 0.999 && visible
    layer.smooth: true

    Halo {
        anchors.fill: parent
        radius: Theme.radius
        color: root.revealed ? Theme.aqua : root.accent
        spread: 34
        strength: root.revealed ? (root.isCorrect ? 1.0 : 0) : 0.9 * root.confirm
        Behavior on strength { NumberAnimation { duration: Theme.normal } }
    }
    Panel {
        anchors.fill: parent
        padding: 0
        accent: root.revealed ? (root.isCorrect ? Theme.aqua : "transparent") : Theme.alpha(root.accent, 0.35 + 0.65 * root.confirm)
        accentStrength: root.revealed ? 1.0 : 0.25 + 0.75 * root.confirm
    }

    // The visitor's pose matching this answer: a soft wash of the letter's colour rising from the floor of the card
    // (scores of a pose that merely shares the stance with this one stay below the floor of the wash).
    readonly property real _match: Theme.smoothstep(0.38, 0.92, meter)
    Rectangle {
        x: Theme.hairline
        width: parent.width - 2 * Theme.hairline
        height: (parent.height - 2 * Theme.hairline) * root._match * 0.85
        y: parent.height - Theme.hairline - height
        radius: Theme.radius
        visible: !root.revealed && root._match > 0.02
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.alpha(root.accent, 0.0) }
            GradientStop { position: 1.0; color: Theme.alpha(root.accent, 0.20) }
        }
        Behavior on height { NumberAnimation { duration: 200 } }
    }

    // The mannequin showing the answer pose: once per question it moves from standing into the pose along an
    // anatomically plausible path (MannequinItem: anatomical angles inside the joint limits, arms that never cross on
    // the way), then it stays in the pose (no loop back to standing: a standing figure would contradict the card's
    // label) and turns slowly from side to side so the pose reads in depth. A finished path stops the item's timer, so
    // a held question costs no ticks; the turn only re-projects the same pose.
    MannequinItem {
        id: man
        objectName: "quizCardFigure"
        x: Theme.s3
        width: parent.width - 2 * Theme.s3
        y: badge.y + badge.height * 0.45
        height: labelText.y - y - Theme.s2
        mirrored: true
        accent: root.revealed && root.isCorrect ? Theme.aqua : root.accent
        loop: false
        pitch: 6
        zoom: root.zoom
        showFloor: true
        property real sway: 0
        yaw: sway
        SequentialAnimation on sway {
            id: swayAnim
            loops: Animation.Infinite
            running: false
            NumberAnimation { from: 0; to: 14; duration: 1700; easing.type: Easing.OutSine }
            NumberAnimation { from: 14; to: -14; duration: 3400; easing.type: Easing.InOutSine }
            NumberAnimation { from: -14; to: 0; duration: 1700; easing.type: Easing.InSine }
        }
    }
    /** Framing of the mannequin (1 = the default coach framing). */
    property real zoom: 1.12
    /** Seconds of the move from standing into the answer pose (played once per question). */
    property real moveSeconds: 1.4
    /** false: just hold the pose (no move). */
    property bool demonstrate: true
    readonly property string _key: JSON.stringify(spec || {})
    /** The pose (spec key) the figure has demonstrated: a question demonstrates its answer once, then holds it. */
    property string _shown: ""
    function showPose() {
        if (root.demonstrate && !root.revealed && root.visible && root.phase !== "" && root._shown !== root._key) {
            root._shown = root._key
            man.playPath({}, root.spec || {}, root.moveSeconds)
        } else if (root._shown !== root._key || man.playing) {
            // Hidden, revealed, or no demonstration: show the pose at once (a finished demonstration already holds it).
            root._shown = root._key
            man.setPoseSpec(root.spec || {})
        }
    }
    // A new question (new answer pose): demonstrate it once, the two cards a little apart (demoDelay).
    on_KeyChanged: demoStart.restart()
    onRevealedChanged: if (revealed) showPose()
    Component.onCompleted: demoStart.restart()
    // The two cards start their moves (and turns) a little apart, so they never move in lockstep.
    Timer {
        id: demoStart
        interval: Math.max(1, root.demoDelay)
        onTriggered: root.showPose()
    }
    Timer {
        interval: Math.max(1, root.demoDelay)
        running: root.visible && root.phase !== ""
        onTriggered: swayAnim.restart()
    }
    onVisibleChanged: {
        if (!visible) {
            swayAnim.stop(); man.sway = 0
            if (man.playing)
                man.setPoseSpec(spec || {})
        } else if (_shown !== _key) {
            demoStart.restart()
        }
    }
    // The question shows up (intro): demonstrate its pose once more, even if an earlier question had the same one.
    onPhaseChanged: {
        if (phase === "intro") {
            _shown = ""
            demoStart.restart()
        } else if (phase !== "" && !revealed && _shown !== _key) {
            demoStart.restart()
        }
    }

    // Letter badge with the confirmation ring; a check at the reveal of the right answer.
    Item {
        id: badge
        x: Theme.s4
        y: Theme.s4
        width: root.badgeD
        height: root.badgeD
        Rectangle {
            anchors.fill: parent
            anchors.margins: 14
            radius: width / 2
            color: root.revealed && root.isCorrect ? Theme.alpha(Theme.aqua, 0.22) : Theme.alpha(root.accent, 0.16)
            border.width: Theme.hairline + 1
            border.color: root.revealed && root.isCorrect ? Theme.aqua : Theme.alpha(root.accent, 0.8)
        }
        RingArc {
            anchors.fill: parent
            thickness: 12
            progress: root.revealed ? 0 : root.confirm
            color: root.accent
            trackColor: "transparent"
            capDot: false
            visible: !root.revealed && root.confirm > 0.01
        }
        Text {
            anchors.centerIn: parent
            visible: !(root.revealed && root.isCorrect)
            text: root.letter
            color: root.accent
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: root.compact ? Theme.textMd : Theme.textLg
            renderType: Text.CurveRendering
        }
        // A check built from two rounded bars (renders the same on every backend).
        Item {
            id: check
            anchors.centerIn: parent
            width: root.badgeD * 0.5
            height: width
            visible: root.revealed && root.isCorrect
            readonly property real t: Math.max(6, root.badgeD * 0.075)
            readonly property real vx: width * 0.42  // the vertex of the check
            readonly property real vy: height * 0.74
            Rectangle {  // short stroke, from the vertex up to the left
                x: check.vx - width + check.t / 2; y: check.vy - check.t / 2
                width: check.width * 0.34; height: check.t; radius: height / 2
                color: Theme.aqua; antialiasing: true
                transformOrigin: Item.Right
                rotation: 45
            }
            Rectangle {  // long stroke, from the vertex up to the right
                x: check.vx - check.t / 2; y: check.vy - check.t / 2
                width: check.width * 0.66; height: check.t; radius: height / 2
                color: Theme.aqua; antialiasing: true
                transformOrigin: Item.Left
                rotation: -50
            }
        }
    }

    // "내 답" - the visitor's choice.
    Rectangle {
        anchors.right: parent.right
        anchors.rightMargin: Theme.s4
        anchors.verticalCenter: badge.verticalCenter
        visible: root.revealed && root.chosen
        width: mineText.implicitWidth + 2 * Theme.s3
        height: 84
        radius: height / 2
        color: Theme.alpha(root.isCorrect ? Theme.aqua : Theme.amber, 0.18)
        border.width: Theme.hairline
        border.color: root.isCorrect ? Theme.aqua : Theme.amber
        Text {
            id: mineText
            anchors.centerIn: parent
            text: (I18n.revision, I18n.t("games.quiz.mine"))
            color: root.isCorrect ? Theme.aqua : Theme.amber
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: Theme.textSm
        }
    }

    Text {
        id: labelText
        x: Theme.s4
        width: parent.width - 2 * Theme.s4
        y: parent.height - Theme.s4 - height
        horizontalAlignment: Text.AlignHCenter
        text: root.label
        color: Theme.text
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        elide: Text.ElideRight
        font.family: Theme.fontFamily
        font.weight: Theme.black
        font.pixelSize: root.compact ? Theme.textSm : Theme.textMd
        lineHeight: 1.05
    }

    DwellArea {
        id: dwell
        anchors.fill: parent
        enabled: root.dwellEnabled
        dwellMs: 1600
        onChosen: root.picked()
    }
}
