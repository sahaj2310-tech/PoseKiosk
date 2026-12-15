// FacingHint - "turn a little to your right": a top view of the floor with the kiosk at the top edge, the visitor as
// a figure seen from above (facing up = facing the kiosk), the goal direction as a violet ghost figure and an amber
// floor arrow sweeping from the current to the goal heading. One line of text below names the turn.
//
// Heading convention (docs/ARCHITECTURE.md section 4): 0 = facing the kiosk, positive = turned toward the visitor's
// own left. Seen from above with the kiosk at the top, the visitor's left is the screen's left, so a positive heading
// turns the figure counter-clockwise.
import QtQuick
import QtQuick.Shapes
import "Geometry.js" as Geometry

Item {
    id: root

    /** Current heading. Radians by default, like RunnerState.heading from the engine; set radians: false for degrees. */
    property real heading: 0
    /** Recommended heading (same unit). */
    property real target: 0
    property bool radians: true
    /** Within this many degrees the facing counts as good. */
    property real tolerance: 15
    property bool showText: true
    property color color: Theme.aqua

    readonly property real headingDeg: radians ? heading * 180 / Math.PI : heading
    readonly property real targetDeg: radians ? target * 180 / Math.PI : target
    readonly property real delta: Geometry.wrapDeg(targetDeg - headingDeg)
    readonly property bool good: Math.abs(delta) <= tolerance
    readonly property string textKey: good ? "facing.good"
        : delta > 0 ? (Math.abs(delta) < 45 ? "facing.turn_left_slight" : "facing.turn_left")
                    : (Math.abs(delta) < 45 ? "facing.turn_right_slight" : "facing.turn_right")

    implicitWidth: 1000
    implicitHeight: 900

    // Smoothed display angles.
    // Smoothed display angles; the goal is unwrapped next to the current value so a turn never spins the long way.
    readonly property real _h: hSmooth.value
    readonly property real _t: tSmooth.value
    Smoother { id: hSmooth; target: value + Geometry.wrapDeg(root.headingDeg - value); tau: 0.14 }
    Smoother { id: tSmooth; target: value + Geometry.wrapDeg(root.targetDeg - value); tau: 0.2 }

    readonly property real _textH: showText ? Theme.textMd * 1.6 : 0
    readonly property real _s: Math.max(10, Math.min(width, height - _textH))

    Item {
        id: stage
        width: root._s
        height: root._s
        anchors.horizontalCenter: parent.horizontalCenter
        readonly property real c: width / 2

        // Floor disc.
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: Theme.alpha(Theme.muted, 0.22)
                strokeWidth: 3
                fillGradient: RadialGradient {
                    centerX: stage.c; centerY: stage.c; centerRadius: stage.c * 0.92; focalX: stage.c; focalY: stage.c
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.line, 0.95) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.line, 0.15) }
                }
                PathAngleArc { centerX: stage.c; centerY: stage.c; radiusX: stage.c * 0.92; radiusY: stage.c * 0.92; startAngle: 0; sweepAngle: 360 }
            }
            // Inner guide ring for the arrow.
            ShapePath {
                strokeColor: Theme.alpha(Theme.muted, 0.12)
                strokeWidth: 2
                fillColor: "transparent"
                PathAngleArc { centerX: stage.c; centerY: stage.c; radiusX: stage.c * 0.66; radiusY: stage.c * 0.66; startAngle: 0; sweepAngle: 360 }
            }
        }

        // The kiosk (screen + camera) at the top edge.
        Rectangle {
            id: kiosk
            width: stage.width * 0.34
            height: Math.max(14, stage.width * 0.03)
            radius: height / 2
            anchors.horizontalCenter: parent.horizontalCenter
            y: stage.width * 0.015
            color: Theme.text
            Halo { anchors.fill: parent; radius: parent.radius; color: Theme.text; strength: 0.5; spread: 22 }
        }

        // Turn arrow on the floor.
        Shape {
            id: arrowShape
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            readonly property real r: stage.c * 0.66
            readonly property real start: -90 - root._h
            readonly property real sweep: -Geometry.wrapDeg(root._t - root._h)
            readonly property real sgn: sweep >= 0 ? 1 : -1
            // Leave room for the arrowhead at the end.
            readonly property real headDeg: Math.min(Math.abs(sweep) * 0.5, 34 / r * 180 / Math.PI * 1.4)
            opacity: root.good ? 0 : 1
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
            visible: opacity > 0.01
            ShapePath {
                strokeColor: Theme.alpha(Theme.amber, 0.16)
                strokeWidth: 44
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                PathAngleArc { centerX: stage.c; centerY: stage.c; radiusX: arrowShape.r; radiusY: arrowShape.r; startAngle: arrowShape.start; sweepAngle: arrowShape.sweep - arrowShape.sgn * arrowShape.headDeg }
            }
            ShapePath {
                strokeColor: Theme.amber
                strokeWidth: 16
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                PathAngleArc { centerX: stage.c; centerY: stage.c; radiusX: arrowShape.r; radiusY: arrowShape.r; startAngle: arrowShape.start; sweepAngle: arrowShape.sweep - arrowShape.sgn * arrowShape.headDeg }
            }
        }
        // Arrowhead.
        Shape {
            id: head
            readonly property real endDeg: arrowShape.start + arrowShape.sweep - arrowShape.sgn * arrowShape.headDeg * 0.9
            readonly property point at: Geometry.polar(stage.c, stage.c, arrowShape.r, endDeg)
            width: 60
            height: 60
            x: at.x - 30
            y: at.y - 30
            rotation: endDeg + 90 * arrowShape.sgn
            opacity: arrowShape.opacity
            visible: arrowShape.visible && Math.abs(arrowShape.sweep) > 4
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: Theme.amber
                strokeWidth: 8
                joinStyle: ShapePath.RoundJoin
                fillColor: Theme.amber
                startX: 54; startY: 30
                PathLine { x: 14; y: 6 }
                PathLine { x: 22; y: 30 }
                PathLine { x: 14; y: 54 }
                PathLine { x: 54; y: 30 }
            }
        }

        // Goal figure (violet ghost, breathing).
        Figure {
            anchors.centerIn: parent
            size: stage.width * 0.5
            rotation: -root._t
            tint: Theme.violet
            ghost: true
            visible: !root.good
            SequentialAnimation on opacity {
                loops: Animation.Infinite
                running: root.visible && !root.good
                NumberAnimation { from: 0.55; to: 0.8; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                NumberAnimation { from: 0.8; to: 0.55; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
            }
        }
        // The visitor.
        Figure {
            anchors.centerIn: parent
            size: stage.width * 0.5
            rotation: -root._h
            tint: root.color
            ghost: false
        }
    }

    // The line that names the turn wraps inside the hint, at the largest size up to textMd at which it fits the box of
    // three textMd lines (Text.Fit; no maximumLineCount, which elides before Fit shrinks the font). The hint is narrow
    // beside the mirror (356 px in the tower's HUD column, at most 420 in the studio's try-it), and as one line -
    // HorizontalFit never wraps - "Turn slightly to your right" stayed wider than the hint even at its smallest size
    // and ran past the screen's edge (post-merge check, 2026-11-15).
    Text {
        visible: root.showText
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.top: stage.bottom
        anchors.topMargin: Theme.s3
        width: root.width
        height: Math.ceil(Theme.textMd * 1.25) * 3
        text: Theme.tr(root.textKey)
        color: root.good ? root.color : Theme.text
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textMd
        font.letterSpacing: Theme.tracking(Theme.textMd)
        wrapMode: Text.WordWrap
        fontSizeMode: Text.Fit
        minimumPixelSize: Math.round(Theme.textSm * 0.8)
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignTop
        Behavior on color { ColorAnimation { duration: Theme.normal } }
    }

    // A person seen from above, facing up at rotation 0.
    component Figure: Item {
        id: fig
        property real size: 300
        property color tint: Theme.aqua
        property bool ghost: false
        width: size
        height: size

        // Gaze wedge in front of the head.
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            visible: !fig.ghost
            ShapePath {
                strokeColor: "transparent"
                fillGradient: LinearGradient {
                    x1: fig.size / 2; y1: fig.size * 0.40; x2: fig.size / 2; y2: -fig.size * 0.02
                    GradientStop { position: 0.0; color: Theme.alpha(fig.tint, 0.38) }
                    GradientStop { position: 1.0; color: Theme.alpha(fig.tint, 0.0) }
                }
                startX: fig.size * 0.5; startY: fig.size * 0.40
                PathLine { x: fig.size * 0.22; y: -fig.size * 0.02 }
                PathLine { x: fig.size * 0.78; y: -fig.size * 0.02 }
                PathLine { x: fig.size * 0.5; y: fig.size * 0.40 }
            }
        }
        // Shoulders.
        Rectangle {
            anchors.centerIn: parent
            width: fig.size * 0.86
            height: fig.size * 0.27
            radius: height / 2
            color: fig.ghost ? Theme.alpha(fig.tint, 0.22) : Theme.mix(fig.tint, Theme.ink, 0.25)
            border.width: fig.ghost ? 4 : 0
            border.color: fig.tint
        }
        // Head.
        Rectangle {
            anchors.centerIn: parent
            width: fig.size * 0.30
            height: width
            radius: width / 2
            color: fig.ghost ? Theme.alpha(fig.tint, 0.30) : Theme.mix(fig.tint, Theme.text, 0.35)
            border.width: fig.ghost ? 4 : 6
            border.color: fig.ghost ? fig.tint : Theme.mix(fig.tint, Theme.text, 0.6)
        }
        // Nose: a wedge pointing the way the person faces (reads at a glance, where a dot did not).
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                readonly property real top: fig.size / 2 - fig.size * 0.15
                strokeColor: fig.ghost ? fig.tint : Theme.text
                strokeWidth: Math.max(2, fig.size * 0.012)
                joinStyle: ShapePath.RoundJoin
                fillColor: fig.ghost ? fig.tint : Theme.text
                startX: fig.size * 0.455; startY: top + fig.size * 0.01
                PathLine { x: fig.size * 0.5; y: fig.size / 2 - fig.size * 0.15 - fig.size * 0.085 }
                PathLine { x: fig.size * 0.545; y: fig.size / 2 - fig.size * 0.15 + fig.size * 0.01 }
                PathLine { x: fig.size * 0.455; y: fig.size / 2 - fig.size * 0.15 + fig.size * 0.01 }
            }
        }
    }
}
