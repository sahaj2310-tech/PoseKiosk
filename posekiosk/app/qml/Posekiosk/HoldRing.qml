// HoldRing - hold timer: the ring fills clockwise with hold credit, the seconds still needed count down inside.
// Optional tick marks (one per second of the hold) light up as they pass. Reaching 1 swaps the number for a check,
// sends one expanding ring and plays `completeTone` once (re-armed when progress drops below 0.5).
import QtQuick
import "Geometry.js" as Geometry

Item {
    id: root

    /** Hold credit 0..1. */
    property real progress: 0
    /** Seconds still to hold (shown rounded up). */
    property real secondsLeft: 0
    /** Total hold length in seconds; 2..40 draws one tick per second around the ring. */
    property real totalSeconds: 0
    property string label: Theme.tr("hold.label")
    property color color: Theme.aqua
    property string completeTone: "hold_complete"
    property real thickness: Math.max(20, Math.min(width, height) * 0.07)

    implicitWidth: 600
    implicitHeight: 600

    readonly property real shown: smoother.value
    // Short smoothing hides the engine's 15-30 Hz steps without lagging behind.
    Smoother {
        id: smoother
        target: Math.max(0, Math.min(1, root.progress))
        tau: 0.06
    }

    readonly property bool complete: progress >= 0.999
    property bool _armed: true
    onProgressChanged: {
        if (complete && _armed) {
            _armed = false
            pulseAnim.restart()
            Theme.tone(completeTone)
        } else if (progress < 0.5) {
            _armed = true
        }
    }

    readonly property real _d: Math.min(width, height) - (_ticks > 0 ? thickness * 1.3 : 0)
    readonly property real _inner: _d - 2 * thickness
    readonly property int _ticks: totalSeconds >= 2 && totalSeconds <= 40 ? Math.round(totalSeconds) : 0

    Rectangle {
        anchors.centerIn: parent
        width: root._inner - 4
        height: width
        radius: width / 2
        color: Theme.alpha(Theme.ink, 0.62)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.text, 0.05)
    }

    RingArc {
        anchors.centerIn: parent
        width: root._d
        height: root._d
        thickness: root.thickness
        progress: root.shown
        color: root.color
    }

    // Tick marks just outside the ring.
    Repeater {
        model: root._ticks
        Rectangle {
            required property int index
            readonly property real angle: -90 + 360 * index / root._ticks
            readonly property point at: Geometry.polar(root.width / 2, root.height / 2, root._d / 2 + root.thickness * 0.45, angle)
            readonly property bool lit: index / root._ticks < root.shown + 1e-6
            width: root.thickness * 0.16
            height: root.thickness * 0.42
            radius: width / 2
            x: at.x - width / 2
            y: at.y - height / 2
            rotation: angle + 90
            color: lit ? root.color : Theme.alpha(Theme.muted, 0.45)
            Behavior on color { ColorAnimation { duration: Theme.normal } }
        }
    }

    Rectangle {
        id: pulseRing
        anchors.centerIn: parent
        width: root._d
        height: width
        radius: width / 2
        color: "transparent"
        border.width: root.thickness * 0.5
        border.color: root.color
        opacity: 0
    }
    ParallelAnimation {
        id: pulseAnim
        NumberAnimation { target: pulseRing; property: "scale"; from: 1.0; to: 1.4; duration: 800; easing.type: Easing.OutCubic }
        NumberAnimation { target: pulseRing; property: "opacity"; from: 0.9; to: 0.0; duration: 800; easing.type: Easing.OutQuad }
    }

    Column {
        anchors.centerIn: parent
        spacing: 0
        opacity: root.complete ? 0 : 1
        scale: root.complete ? 0.8 : 1
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        Behavior on scale { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            visible: root.label.length > 0
            text: root.label
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
        }
        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s1
            Text {
                id: secs
                text: Math.max(0, Math.ceil(root.secondsLeft - 1e-6))
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.features: Theme.tabular
                readonly property real px: Math.min(Theme.numeral, root._inner * (text.length > 1 ? 0.5 : 0.56))
                font.pixelSize: px
                font.letterSpacing: -0.03 * px
                renderType: Text.CurveRendering
            }
            Text {
                anchors.baseline: secs.baseline
                text: Theme.tr("unit.seconds")
                color: root.color
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.semibold
                font.pixelSize: Math.max(Theme.textSm, secs.font.pixelSize * 0.26)
            }
        }
    }

    Icon {
        anchors.centerIn: parent
        size: root._inner * 0.5
        name: "check"
        color: root.color
        weight: 3.2
        opacity: root.complete ? 1 : 0
        scale: root.complete ? 1 : 0.6
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        Behavior on scale { NumberAnimation { duration: Theme.slow; easing.type: Easing.OutBack } }
    }
}
