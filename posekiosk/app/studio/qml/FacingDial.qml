// FacingDial - the compile report's top view: the kiosk (screen + camera) at the top edge, the floor as a disc, how
// well the camera can score the exercise from every heading as a soft aqua petal (longer = better), the acceptable
// range as a wedge, and the visitor seen from above turned to the recommended facing, with an amber arrow from
// "facing the screen" when a turn is needed.
// Heading convention (ARCHITECTURE 4): 0 = facing the kiosk; positive = turned toward the visitor's own left, which
// seen from above with the kiosk at the top is counter-clockwise.
import QtQuick
import QtQuick.Shapes
import Posekiosk

Item {
    id: root

    property real facingDeg: 0
    property real rangeLo: -30
    property real rangeHi: 30
    property var headingsDeg: []
    property var omega: []
    property bool ready: false

    readonly property real s: Math.min(width, height)
    readonly property real c: s / 2
    readonly property real rOuter: c * 0.94
    readonly property real rPetal: c * 0.88
    readonly property real rWedge: c * 0.80

    // Screen angle (degrees, 0 = east, clockwise) of a heading: facing the kiosk points up.
    function screenDeg(h) { return -90 - h }

    readonly property var petal: {
        const pts = []
        const n = headingsDeg ? headingsDeg.length : 0
        if (!ready || n < 3 || !omega || omega.length !== n)
            return pts
        // sort by heading so the outline is a simple loop
        const idx = []
        for (let i = 0; i < n; i++) idx.push(i)
        idx.sort((a, b) => headingsDeg[a] - headingsDeg[b])
        for (let k = 0; k <= n; k++) {
            const i = idx[k % n]
            const a = screenDeg(headingsDeg[i]) * Math.PI / 180
            const r = rPetal * (0.12 + 0.88 * Math.max(0, Math.min(1, omega[i])))
            pts.push(Qt.point(c + r * Math.cos(a), c + r * Math.sin(a)))
        }
        return pts
    }
    readonly property real span: Math.max(0, Math.min(360, rangeHi - rangeLo))

    Smoother { id: face; target: value + (((root.facingDeg - value) % 360 + 540) % 360 - 180); tau: 0.25 }

    Item {
        width: root.s
        height: root.s
        anchors.centerIn: parent

        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            // floor disc
            ShapePath {
                strokeColor: Theme.alpha(Theme.muted, 0.28)
                strokeWidth: 3
                fillGradient: RadialGradient {
                    centerX: root.c; centerY: root.c; centerRadius: root.rOuter; focalX: root.c; focalY: root.c
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.line, 0.95) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.line, 0.22) }
                }
                PathAngleArc { centerX: root.c; centerY: root.c; radiusX: root.rOuter; radiusY: root.rOuter; startAngle: 0; sweepAngle: 360 }
            }
            // acceptable range: a wedge from the centre
            ShapePath {
                strokeColor: "transparent"
                fillColor: Theme.alpha(Theme.aqua, root.ready && root.span < 359 ? 0.20 : 0)
                startX: root.c; startY: root.c
                PathAngleArc {
                    centerX: root.c; centerY: root.c; radiusX: root.rWedge; radiusY: root.rWedge
                    startAngle: root.screenDeg(root.rangeHi)
                    sweepAngle: root.span
                    moveToStart: false
                }
                PathLine { x: root.c; y: root.c }
            }
            // observability petal
            ShapePath {
                strokeColor: Theme.alpha(Theme.aqua, root.ready ? 0.85 : 0)
                strokeWidth: 3.5
                joinStyle: ShapePath.RoundJoin
                fillColor: Theme.alpha(Theme.aqua, root.ready ? 0.10 : 0)
                PathPolyline { path: root.petal }
            }
        }

        // The kiosk at the top edge.
        Rectangle {
            width: root.s * 0.34
            height: Math.max(12, root.s * 0.032)
            radius: height / 2
            anchors.horizontalCenter: parent.horizontalCenter
            y: root.s * 0.01
            color: Theme.text
            Halo { anchors.fill: parent; radius: parent.radius; color: Theme.text; strength: 0.45; spread: 16 }
        }

        // Turn arrow from "facing the screen" to the recommendation.
        Shape {
            id: arrow
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            readonly property real sweep: -face.value
            readonly property real r: root.rWedge * 0.62
            visible: root.ready && Math.abs(face.value) > 6
            ShapePath {
                strokeColor: Theme.amber
                strokeWidth: 8
                fillColor: "transparent"
                capStyle: ShapePath.RoundCap
                PathAngleArc { centerX: root.c; centerY: root.c; radiusX: arrow.r; radiusY: arrow.r; startAngle: -90; sweepAngle: arrow.sweep }
            }
        }

        // The visitor from above, turned to the recommended facing.
        Item {
            width: root.s * 0.42
            height: width
            anchors.centerIn: parent
            rotation: -face.value
            opacity: root.ready ? 1 : 0.35
            Rectangle {  // gaze wedge
                anchors.horizontalCenter: parent.horizontalCenter
                y: -parent.height * 0.16
                width: parent.width * 0.16
                height: parent.height * 0.46
                radius: width / 2
                gradient: Gradient {
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.amber, 0.0) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.amber, 0.6) }
                }
            }
            Rectangle {  // shoulders
                anchors.centerIn: parent
                width: parent.width * 0.88
                height: parent.height * 0.30
                radius: height / 2
                color: Theme.mix(Theme.aqua, Theme.ink, 0.3)
                border.width: 3
                border.color: Theme.alpha(Theme.aqua, 0.9)
            }
            Rectangle {  // head
                anchors.centerIn: parent
                width: parent.width * 0.34
                height: width
                radius: width / 2
                color: Theme.mix(Theme.aqua, Theme.text, 0.45)
                border.width: 4
                border.color: Theme.text
            }
            Rectangle {  // nose
                anchors.horizontalCenter: parent.horizontalCenter
                y: parent.height / 2 - parent.height * 0.17 - height * 0.6
                width: parent.width * 0.09
                height: parent.height * 0.11
                radius: width / 2
                color: Theme.text
            }
        }
    }
}
