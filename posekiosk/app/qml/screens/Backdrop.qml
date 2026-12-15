// Backdrop - the Aurora Night sky: a deep indigo gradient (ink at the top to sky at the bottom), three soft aurora
// pools (cyan high up, violet in the middle, pink low down) and a sprinkle of faint stars in the crown, with a faint
// vertical sheen at the edges of the totem. On the attract screen (`animate`) the pools drift slowly - a 40 s loop, far
// below any flicker threshold - stepped at 12 Hz by a timer (the motion is a few units a second: 12 steps are smooth,
// and the window does not redraw at the display rate for it). Everywhere else they stand still, so a static screen
// (results, survey, goodbye, admin, studio) renders nothing while nothing moves. High contrast keeps the plain sky.
import QtQuick
import QtQuick.Shapes
import Posekiosk

Item {
    id: root

    /** Calm screens (attract, offline) let the light show a little more. */
    property bool calm: false
    /** Let the pools drift (the attract screen). */
    property bool animate: false
    property real drift: 0

    Timer {
        interval: 83  // 12 Hz
        repeat: true
        running: root.animate && root.visible
        onTriggered: root.drift = (root.drift + interval / 40000) % 1
    }

    Rectangle {
        anchors.fill: parent
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.ink }
            GradientStop { position: 0.55; color: Theme.mix(Theme.ink, Theme.sky, 0.55) }
            GradientStop { position: 1.0; color: Theme.sky }
        }
    }

    // Aurora pools: large, very soft radial light, all well under 25 % alpha at their centre.
    Repeater {
        model: [
            { "c": Theme.auroraA, "fx": 0.84, "fy": 0.11, "r": 0.95, "a": 0.17, "ph": 0.0 },
            { "c": Theme.auroraB, "fx": 0.08, "fy": 0.46, "r": 1.05, "a": 0.24, "ph": 0.33 },
            { "c": Theme.auroraC, "fx": 0.92, "fy": 0.86, "r": 0.90, "a": 0.15, "ph": 0.66 }
        ]
        Shape {
            id: pool
            required property var modelData
            readonly property real t: (root.drift + modelData.ph) * 2 * Math.PI
            readonly property real rad: root.width * modelData.r
            width: rad * 2
            height: rad * 2
            x: root.width * (modelData.fx + 0.05 * Math.sin(t)) - rad
            y: root.height * (modelData.fy + 0.025 * Math.cos(t * 1.3)) - rad
            preferredRendererType: Shape.CurveRenderer
            visible: Theme.haloScale > 0
            opacity: root.calm ? 1.0 : 0.8
            Behavior on opacity { NumberAnimation { duration: 1200 } }
            ShapePath {
                strokeColor: "transparent"
                fillGradient: RadialGradient {
                    centerX: pool.rad; centerY: pool.rad; centerRadius: pool.rad
                    focalX: pool.rad; focalY: pool.rad
                    GradientStop { position: 0.0; color: Theme.alpha(pool.modelData.c, pool.modelData.a) }
                    GradientStop { position: 0.4; color: Theme.alpha(pool.modelData.c, pool.modelData.a * 0.42) }
                    GradientStop { position: 0.7; color: Theme.alpha(pool.modelData.c, pool.modelData.a * 0.12) }
                    GradientStop { position: 1.0; color: Theme.alpha(pool.modelData.c, 0) }
                }
                PathAngleArc { centerX: pool.rad; centerY: pool.rad; radiusX: pool.rad; radiusY: pool.rad; startAngle: 0; sweepAngle: 360 }
            }
        }
    }

    // A few faint stars in the night sky above the mirror (static: nothing to redraw).
    Repeater {
        model: Theme.haloScale > 0 ? [
            [0.07, 0.020, 5, 0.55], [0.23, 0.052, 3, 0.40], [0.41, 0.014, 4, 0.45], [0.58, 0.040, 3, 0.35],
            [0.74, 0.024, 5, 0.50], [0.93, 0.060, 3, 0.40], [0.15, 0.100, 3, 0.30], [0.86, 0.112, 4, 0.35],
            [0.33, 0.128, 3, 0.25], [0.66, 0.090, 3, 0.30], [0.04, 0.170, 4, 0.25], [0.96, 0.190, 3, 0.25]
        ] : []
        Rectangle {
            required property var modelData
            x: root.width * modelData[0] - width / 2
            y: root.height * modelData[1]
            width: modelData[2]
            height: width
            radius: width / 2
            color: Theme.alpha(Theme.text, modelData[3])
        }
    }

    // Edge sheen: the totem's glass catches a little light along both long edges.
    Rectangle {
        width: 3
        height: parent.height
        gradient: Gradient {
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.35; color: Theme.alpha(Theme.muted, 0.08) }
            GradientStop { position: 0.7; color: Theme.alpha(Theme.muted, 0.03) }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }
    Rectangle {
        x: parent.width - width
        width: 3
        height: parent.height
        gradient: Gradient {
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.3; color: Theme.alpha(Theme.muted, 0.04) }
            GradientStop { position: 0.65; color: Theme.alpha(Theme.muted, 0.08) }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }
}
