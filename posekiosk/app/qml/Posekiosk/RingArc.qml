// RingArc - the shared luminous arc used by ScoreRing, HoldRing, Countdown and HandCursor.
// A track circle, a clockwise arc with a comet-like stroke gradient (dim tail -> bright head), two translucent halo
// strokes that read as a soft glow on any backend, and a bright cap dot at the head.
import QtQuick
import QtQuick.Shapes

Item {
    id: ring

    /** Fill fraction 0..1, clockwise from startAngle. */
    property real progress: 0
    property color color: Theme.aqua
    /** Colour at the tail of the arc. */
    property color tailColor: Theme.mix(color, Theme.ink, 0.42)
    property color trackColor: Theme.track
    property real thickness: 40
    /** Start angle in degrees, screen convention (0 = east, clockwise positive): -90 starts at 12 o'clock. */
    property real startAngle: -90
    property bool glow: true
    property real glowStrength: 1.0
    property bool capDot: true
    property bool trackVisible: true

    readonly property real cx: width / 2
    readonly property real cy: height / 2
    readonly property real r: Math.max(1, Math.min(width, height) / 2 - thickness / 2)
    readonly property real p: Math.max(0, Math.min(1, progress))
    readonly property real sweep: 360 * p
    readonly property bool shown: p > 0.0015
    // Angle covered by the round cap behind the start, so the gradient seam hides under the tail cap.
    readonly property real capDeg: Math.min(30, (thickness * 0.75) / r * 180 / Math.PI)

    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        visible: ring.trackVisible
        ShapePath {
            strokeColor: ring.trackColor
            strokeWidth: ring.thickness
            fillColor: "transparent"
            PathAngleArc { centerX: ring.cx; centerY: ring.cy; radiusX: ring.r; radiusY: ring.r; startAngle: 0; sweepAngle: 360 }
        }
    }

    Shape {
        id: arcShape
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        visible: ring.shown

        ShapePath {
            strokeColor: ring.glow ? Theme.alpha(ring.color, 0.055 * ring.glowStrength) : "transparent"
            strokeWidth: ring.thickness * 3.0
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            PathAngleArc { centerX: ring.cx; centerY: ring.cy; radiusX: ring.r; radiusY: ring.r; startAngle: ring.startAngle; sweepAngle: ring.sweep }
        }
        ShapePath {
            strokeColor: ring.glow ? Theme.alpha(ring.color, 0.13 * ring.glowStrength) : "transparent"
            strokeWidth: ring.thickness * 1.8
            fillColor: "transparent"
            capStyle: ShapePath.FlatCap
            PathAngleArc { centerX: ring.cx; centerY: ring.cy; radiusX: ring.r; radiusY: ring.r; startAngle: ring.startAngle; sweepAngle: ring.sweep }
        }
        ShapePath {
            strokeWidth: ring.thickness
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            // ConicalGradient runs counter-clockwise from `angle` (y up); our arc runs clockwise on screen.
            strokeGradient: ConicalGradient {
                centerX: ring.cx
                centerY: ring.cy
                angle: -ring.startAngle + ring.capDeg
                GradientStop { position: 0.0; color: ring.color }
                GradientStop { position: Math.max(0, 1 - (ring.capDeg + ring.sweep) / 360); color: ring.color }
                GradientStop { position: Math.max(0, 1 - ring.capDeg / 360); color: ring.tailColor }
                GradientStop { position: 1.0; color: ring.tailColor }
            }
            PathAngleArc { centerX: ring.cx; centerY: ring.cy; radiusX: ring.r; radiusY: ring.r; startAngle: ring.startAngle; sweepAngle: ring.sweep }
        }
    }

    Rectangle {
        id: cap
        readonly property real a: (ring.startAngle + ring.sweep) * Math.PI / 180
        visible: ring.capDot && ring.p > 0.02
        width: ring.thickness * 0.42
        height: width
        radius: width / 2
        x: ring.cx + ring.r * Math.cos(a) - width / 2
        y: ring.cy + ring.r * Math.sin(a) - height / 2
        color: Theme.alpha(Theme.text, 0.92)
    }
}
