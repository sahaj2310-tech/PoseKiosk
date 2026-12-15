// SIcon - one of the Pose Studio's line icons (sicons.js), a vector Shape in any Theme colour, crisp at any scale.
import QtQuick
import QtQuick.Shapes
import Posekiosk
import "sicons.js" as Icons

Item {
    id: root

    property string name: ""
    property color color: Theme.text
    property real size: 56
    /** Stroke width in 48-grid units. */
    property real weight: 3
    property bool flipped: false
    property real angle: 0

    readonly property string pathData: Icons.paths[name] !== undefined ? Icons.paths[name] : ""

    implicitWidth: size
    implicitHeight: size

    Shape {
        width: 48
        height: 48
        anchors.centerIn: parent
        preferredRendererType: Shape.CurveRenderer
        visible: root.pathData.length > 0
        transform: [
            Scale { origin.x: 24; origin.y: 24; xScale: (root.flipped ? -1 : 1) * Math.min(root.width, root.height) / 48; yScale: Math.min(root.width, root.height) / 48 },
            Rotation { origin.x: 24; origin.y: 24; angle: root.angle }
        ]
        ShapePath {
            strokeColor: root.color
            strokeWidth: root.weight
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathSvg { path: root.pathData }
        }
    }
}
