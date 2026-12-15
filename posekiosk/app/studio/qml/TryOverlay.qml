// TryOverlay - "try it": the exercise being edited runs on the live mirror with the full visitor overlays (score /
// hold ring, cue banner, facing and visibility hints) and, for the author, a debug panel: score, reach, form, coverage
// and facing as numbers, the step and round, how close each moving part is, and the pose the current step aims at.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property rect mirror: Qt.rect(60, 460, 1217, 2060)
    property rect panel: Qt.rect(60, 2520, 1217, 1280)

    readonly property QtObject runner: Kiosk.runner0
    readonly property var info: Studio.tryInfo
    readonly property bool running: Studio.tryState === "running" || Studio.tryState === "done"
    readonly property bool seeing: runner.canSee
    readonly property bool hold: running && runner.active && runner.kind === "hold" && runner.holdNeedS > 0
    readonly property real ringD: Math.round(Math.min(380, mirror.width * 0.31))

    opacity: Studio.trying ? 1 : 0
    visible: opacity > 0.01
    Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function pct(v) { return Math.round(Math.max(0, Math.min(1, v)) * 100) + "%" }
    function statusText() {
        if (Studio.tryState === "done")
            return Studio.tryInfo.result !== undefined && Studio.tryInfo.result >= 0
                   ? t("studio.try.done", { "score": Math.round(Studio.tryInfo.result * 100) }) : t("studio.try.done_plain")
        if (Studio.tryState === "running")
            return t("studio.try.running")
        if (Studio.tryState === "starting")
            return t("studio.try.starting")
        if (Studio.tryState === "error")
            return t(Studio.tryMessage || "studio.try.failed")
        return t(Studio.tryMessage || "studio.try.stand")
    }

    // ---------------------------------------------------------------- over the mirror
    Rectangle {
        x: root.mirror.x + (root.mirror.width - width) / 2
        y: root.mirror.y + 36
        width: statusRow.implicitWidth + 64
        height: 100
        radius: 50
        color: Theme.alpha(Theme.ink, 0.8)
        border.width: Theme.hairline
        border.color: Theme.alpha(Studio.tryState === "done" ? Theme.aqua : Theme.violet, 0.8)
        Row {
            id: statusRow
            anchors.centerIn: parent
            spacing: 18
            SIcon {
                anchors.verticalCenter: parent.verticalCenter
                name: Studio.tryState === "done" ? "check" : (root.running ? "try" : "person")
                size: 54
                color: Studio.tryState === "done" ? Theme.aqua : Theme.violet
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: root.statusText()
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: 54
                font.weight: Theme.black
            }
        }
    }

    Item {
        id: gauge
        x: root.mirror.x + root.mirror.width - width - 30
        y: root.mirror.y + 180
        width: root.ringD
        height: root.ringD
        opacity: root.running && root.runner.active && root.seeing ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        ScoreRing {
            anchors.fill: parent
            value: root.runner.score
            known: root.seeing
            label: root.t("score.label")
            opacity: root.hold ? 0 : 1
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        }
        HoldRing {
            anchors.fill: parent
            progress: root.runner.holdNeedS > 0 ? root.runner.holdS / root.runner.holdNeedS : 0
            secondsLeft: Math.max(0, root.runner.holdNeedS - root.runner.holdS)
            totalSeconds: root.runner.holdNeedS
            label: root.t("hold.label")
            opacity: root.hold ? 1 : 0
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        }
    }
    FacingHint {
        x: root.mirror.x + 30
        y: root.mirror.y + 180
        width: Math.min(420, root.mirror.width * 0.34)
        height: width * 1.22
        heading: root.runner.heading
        radians: true
        target: 0
        opacity: root.running && root.runner.active && root.seeing && !root.runner.facingOk ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }
    VisibilityHint {
        x: root.mirror.x + 30
        width: root.mirror.width - 60
        y: root.mirror.y + 220
        height: 380
        reasonKey: "visibility.step_back"
        visible: root.running && root.runner.active && !root.seeing
    }
    CueBanner {
        x: root.mirror.x + 30
        width: root.mirror.width - 60
        y: root.mirror.y + root.mirror.height - height - 40
        text: root.running && root.seeing ? (I18n.revision, I18n.cue(root.runner.cueKey)) : ""
        direction: root.runner.cueKey.length > 0 ? root.runner.cueDir : ""
    }

    // ---------------------------------------------------------------- the author's panel
    Panel {
        x: root.panel.x
        y: root.panel.y
        width: root.panel.width
        height: root.panel.height
        padding: 40
        accent: Theme.violet
        accentStrength: 0.35

        Column {
            id: dbg
            width: parent.width
            spacing: 22

            Item {
                width: parent.width
                height: 104
                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    Text {
                        text: root.t("studio.try.title")
                        color: Theme.text
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: 52
                        font.weight: Theme.black
                    }
                    Text {
                        text: root.t("studio.try.debug")
                        color: Theme.muted
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                        font.weight: Theme.semibold
                    }
                }
                // "Back to editing" is the one button of the action row above the mirror (StudioRoot)
                ToolButton {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    icon: "reset"
                    kind: "ghost"
                    textSize: 38
                    text: root.t("studio.try.again")
                    onClicked: Studio.retryTry()
                }
            }

            // Numbers.
            Row {
                width: parent.width
                Repeater {
                    model: [
                        { "key": "studio.try.score", "value": root.pct(root.info.score || 0), "tone": Theme.scoreColor(root.info.score || 0) },
                        { "key": "studio.try.achievement", "value": root.pct(root.info.achievement || 0), "tone": Theme.text },
                        { "key": "studio.try.compliance", "value": root.pct(root.info.compliance !== undefined ? root.info.compliance : 1), "tone": Theme.text },
                        { "key": "studio.try.coverage", "value": root.pct(root.info.coverage || 0), "tone": (root.info.coverage || 0) < 0.35 ? Theme.amber : Theme.text },
                        { "key": "studio.try.heading", "value": Math.round(root.info.headingDeg || 0) + "°", "tone": root.info.facingOk === false ? Theme.amber : Theme.text }
                    ]
                    Column {
                        required property var modelData
                        width: dbg.width / 5
                        spacing: 2
                        Text {
                            width: parent.width - 12
                            text: (I18n.revision, I18n.t(modelData.key))
                            color: Theme.muted
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.caption
                            font.weight: Theme.semibold
                        }
                        Text {
                            width: parent.width - 12
                            text: root.running ? modelData.value : "–"
                            color: modelData.tone
                            textFormat: Text.PlainText
                            fontSizeMode: Text.HorizontalFit
                            minimumPixelSize: 48
                            font.family: Theme.fontFamily
                            font.pixelSize: 76
                            font.weight: Theme.black
                            font.features: Theme.tabular
                        }
                    }
                }
            }

            // The phase bar draws its hold marker under the track: it gets a row of its own (the item is taller than
            // the bar) so the step and round text below never runs into it.
            Item {
                width: parent.width
                height: 90 + 56
                PhaseBar {
                    width: parent.width
                    height: 90
                    legs: Math.max(1, root.runner.legCount)
                    current: root.runner.leg
                    phase: root.runner.phase
                    reps: root.runner.reps
                    repsTotal: root.runner.repsTotal
                    opacity: root.running ? 1 : 0.3
                }
            }
            Text {
                text: root.running
                      ? root.t("studio.try.leg", { "i": root.runner.leg + 1, "n": Math.max(1, root.runner.legCount) }) + "  ·  "
                        + root.t("studio.try.reps", { "r": root.runner.reps, "t": root.runner.repsTotal })
                        + (root.runner.side === "left" ? "  ·  " + root.t("studio.hint.side_left")
                           : root.runner.side === "right" ? "  ·  " + root.t("studio.hint.side_right") : "")
                      : " "
                color: Theme.textSoft
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.body
                font.features: Theme.tabular
            }

            // Closeness per moving part, and the pose this step aims at.
            Item {
                width: parent.width
                height: Math.max(closeCol.implicitHeight, goalCard.height)
                Column {
                    id: closeCol
                    width: parent.width - goalCard.width - 40
                    spacing: 14
                    Text {
                        text: root.t("studio.try.closeness")
                        color: Theme.muted
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                        font.weight: Theme.semibold
                    }
                    Repeater {
                        model: root.info.elements || []
                        Item {
                            required property var modelData
                            width: closeCol.width
                            height: 54
                            Text {
                                id: en
                                width: parent.width * 0.46
                                anchors.verticalCenter: parent.verticalCenter
                                text: (I18n.revision, I18n.t("studio.segment." + modelData.name))
                                color: Theme.text
                                textFormat: Text.PlainText
                                elide: Text.ElideRight
                                font.family: Theme.fontFamily
                                font.pixelSize: 38
                            }
                            Rectangle {
                                anchors.left: en.right
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                height: 18
                                radius: 9
                                color: Theme.track
                                Rectangle {
                                    width: Math.max(parent.height, parent.width * Math.max(0, Math.min(1, modelData.value)))
                                    height: parent.height
                                    radius: parent.radius
                                    color: Theme.scoreColor(modelData.value)
                                    Behavior on width { NumberAnimation { duration: Theme.normal } }
                                }
                            }
                        }
                    }
                }
                Item {
                    id: goalCard
                    anchors.right: parent.right
                    width: Math.min(380, dbg.width * 0.34)
                    height: width * 1.3
                    Rectangle {
                        anchors.fill: parent
                        radius: 34
                        color: Theme.alpha(Theme.ink, 0.6)
                        border.width: Theme.hairline
                        border.color: Theme.alpha(Theme.violet, 0.55)
                    }
                    MannequinItem {
                        id: goalFigure
                        anchors.fill: parent
                        anchors.margins: 10
                        anchors.bottomMargin: 64
                        drawStyle: "thumbnail"
                        mirrored: true
                        showFloor: true
                        accent: Theme.violet
                        zoom: 0.95
                        pitch: 6
                        readonly property string goal: root.info.goal || ""
                        onGoalChanged: {
                            const bytes = Studio.goalPose(goal)
                            if (bytes.byteLength > 0)
                                setQuaternions(bytes)
                        }
                    }
                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.bottom: parent.bottom
                        anchors.bottomMargin: 14
                        text: root.t("studio.try.goal")
                        color: Theme.violet
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                        font.weight: Theme.semibold
                    }
                }
            }
        }
    }
}
