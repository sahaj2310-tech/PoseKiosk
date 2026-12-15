// ProgressOutline - a rounded-rectangle border that draws itself clockwise from the top centre as `progress` goes
// 0 -> 1 (dwell feedback on tiles and pills), over a thin track in Theme.edge that shows how much is left. Fill the
// target item with it: anchors.fill: target.
import QtQuick
import QtQuick.Shapes
import "Geometry.js" as Geometry

Shape {
    id: outline

    property real progress: 0
    property real radius: Theme.radius
    property color color: Theme.aqua
    property real lineWidth: 8
    property bool glow: true
    /** The rest of the outline while progress runs; transparent = none. */
    property color trackColor: Theme.edge

    readonly property var points: Geometry.roundedRectPoints(lineWidth / 2, lineWidth / 2, width - lineWidth, height - lineWidth,
                                                             Math.max(0, radius - lineWidth / 2), progress, 5)

    visible: progress > 0.002 && width > 0 && height > 0
    preferredRendererType: Shape.CurveRenderer

    ShapePath {
        strokeColor: outline.trackColor
        strokeWidth: Math.max(Theme.hairline, outline.lineWidth * 0.35)
        fillColor: "transparent"
        PathSvg {
            path: Geometry.roundedRectSvg(outline.lineWidth / 2, outline.lineWidth / 2, outline.width - outline.lineWidth,
                                          outline.height - outline.lineWidth, Math.max(0, outline.radius - outline.lineWidth / 2))
        }
    }
    ShapePath {
        strokeColor: outline.glow && Theme.haloScale > 0 ? Theme.alpha(outline.color, 0.16) : "transparent"
        strokeWidth: outline.lineWidth * 3.2
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathPolyline { path: outline.points }
    }
    ShapePath {
        strokeColor: outline.color
        strokeWidth: outline.lineWidth
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        joinStyle: ShapePath.RoundJoin
        PathPolyline { path: outline.points }
    }
}
