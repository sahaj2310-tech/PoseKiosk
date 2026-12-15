// PhaseBar - progress through the current repetition: one track segment per leg (move / hold), the visitor's phase
// as a glowing dot moving along the current leg, repetitions as ticks underneath and a rep counter on the right.
// `legs` is a count or a list of {kind: "move"|"hold"} (hold legs are drawn as taller segments). Unfilled track is
// drawn in Theme.edge (it must read as "still to do", not disappear on the ink).
//
// timeProgress (0..1; < 0 hides it) adds a thin time underline (the leg clock: RunnerState.legTimeS / legTimeoutS);
// frozen dims the bar and holds the dot and the clock where they are (the visitor is turning: RunnerState.turning).
import QtQuick

Item {
    id: root

    property var legs: 1
    /** Index of the current leg, 0-based. */
    property int current: 0
    /** Progress through the current leg, 0..1. */
    property real phase: 0
    property int reps: 0
    property int repsTotal: 0
    property color color: Theme.aqua
    property bool showCounter: true
    /** Elapsed share of the leg's time, 0..1, drawn as a thin underline; -1 (default) hides it. */
    property real timeProgress: -1
    /** Dim and pause the bar (a planned turn is in progress: the leg clock and the hold wait). */
    property bool frozen: false

    opacity: frozen ? 0.45 : 1
    Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
    property real _heldPos: 0
    property real _heldTime: 0
    onFrozenChanged: if (frozen) { _heldPos = pos.value; _heldTime = Math.max(0, Math.min(1, timeProgress)) }

    // A list of legs may arrive as a JS array or as a converted QVariantList (array-like, not Array.isArray).
    readonly property bool _isList: legs !== null && legs !== undefined && typeof legs === "object" && legs.length !== undefined
    readonly property int legCount: _isList ? Math.max(1, legs.length) : Math.max(1, Math.floor(Number(legs) || 1))

    implicitWidth: 1217
    implicitHeight: 176

    function _isHold(i) { return _isList && legs[i] && legs[i].kind === "hold" }

    // A single repetition needs no counter and no ticks.
    readonly property real _counterW: showCounter && repsTotal > 1 ? counter.implicitWidth + Theme.s6 : 0
    readonly property real _gapW: Theme.s3
    readonly property real _trackW: Math.max(0, width - _counterW)
    readonly property real _segW: Math.max(1, (_trackW - (legCount - 1) * _gapW) / legCount)
    readonly property real _trackY: 46
    readonly property real _phase: Math.max(0, Math.min(1, phase))
    // Continuous position along the bar (leg index + phase), smoothed; a new repetition jumps back at once.
    readonly property real _pos: pos.value
    Smoother {
        id: pos
        target: root.frozen ? root._heldPos : Math.min(root.legCount, Math.max(0, root.current) + root._phase)
        tau: 0.08
        onTargetChanged: if (target < value - 0.5) snap()
    }

    Item {
        id: track
        width: root._trackW
        height: 40
        y: root._trackY - height / 2

        Repeater {
            model: root.legCount
            Item {
                id: seg
                required property int index
                readonly property bool hold: root._isHold(index)
                readonly property real fill: Math.max(0, Math.min(1, root._pos - index))
                x: index * (root._segW + root._gapW)
                width: root._segW
                height: track.height

                Rectangle {
                    id: bed
                    anchors.verticalCenter: parent.verticalCenter
                    width: parent.width
                    height: seg.hold ? 34 : 22
                    radius: height / 2
                    color: Theme.edge
                    border.width: seg.hold ? Theme.hairline : 0
                    border.color: Theme.alpha(root.color, 0.55)
                }
                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    height: bed.height
                    radius: height / 2
                    width: Math.max(seg.fill > 0 ? height : 0, parent.width * seg.fill)
                    color: seg.fill >= 1 ? Theme.alpha(root.color, 0.75) : root.color
                }
            }
        }

        // The visitor's phase.
        Item {
            id: dot
            readonly property int leg: Math.min(Math.floor(root._pos), root.legCount - 1)
            x: leg * (root._segW + root._gapW) + root._segW * Math.min(1, root._pos - leg)
            y: track.height / 2
            Halo {
                anchors.centerIn: parent
                width: 52
                height: 52
                radius: 26
                color: root.color
                spread: 30
                strength: root.frozen ? 0 : 1.2
            }
            Rectangle {
                anchors.centerIn: parent
                width: 52
                height: 52
                radius: 26
                color: Theme.text
                border.width: 9
                border.color: root.color
            }
        }
    }

    // Leg clock: a thin underline under the track (elapsed share of the leg's time).
    Item {
        id: clock
        visible: root.timeProgress >= 0
        width: root._trackW
        height: 8
        y: root._trackY + 28
        readonly property real shown: root.frozen ? root._heldTime : Math.max(0, Math.min(1, root.timeProgress))
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: Theme.alpha(Theme.edge, 0.6)
        }
        Rectangle {
            height: parent.height
            radius: height / 2
            width: Math.max(clock.shown > 0 ? height : 0, parent.width * clock.shown)
            color: Theme.muted
            Behavior on width { NumberAnimation { duration: Theme.normal } }
        }
    }

    // Repetition ticks.
    Row {
        id: ticks
        visible: root.repsTotal > 1 && root.repsTotal <= 24
        y: root._trackY + 52
        spacing: 14
        Repeater {
            model: ticks.visible ? root.repsTotal : 0
            Rectangle {
                required property int index
                width: 14
                height: 40
                radius: 7
                color: index < root.reps ? root.color : Theme.edge
                Behavior on color { ColorAnimation { duration: Theme.normal } }
            }
        }
    }

    Row {
        id: counter
        visible: root._counterW > 0
        anchors.right: parent.right
        anchors.verticalCenter: track.verticalCenter
        anchors.verticalCenterOffset: 16
        spacing: Theme.s1
        Text {
            id: repsDone
            text: Math.min(root.reps, root.repsTotal)
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.features: Theme.tabular
            font.pixelSize: Theme.textLg
            renderType: Text.CurveRendering
        }
        Text {
            anchors.baseline: repsDone.baseline
            text: "/" + root.repsTotal
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.features: Theme.tabular
            font.pixelSize: Theme.textMd
        }
        Text {
            anchors.baseline: repsDone.baseline
            leftPadding: Theme.s2
            text: Theme.tr("unit.reps")
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.regular
            font.pixelSize: Theme.textSm
        }
    }
}
