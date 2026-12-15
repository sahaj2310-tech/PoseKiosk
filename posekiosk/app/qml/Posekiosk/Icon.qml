// Icon - one of the bundled line icons (Icons.js; same paths as assets/icons/*.svg), drawn as a vector Shape so it
// can take any Theme colour and stays crisp at any canvas scale. Directional icons point right at rotation 0;
// use `angle` to turn the glyph without rotating the item's layout box.
import QtQuick
import QtQuick.Shapes
import "Icons.js" as Icons

Item {
    id: root

    /** Icon name, e.g. "hand_raised", "arrow", "turn", "step_back", "eye_off", "star", "check", "language",
        "exit", "camera", "person", "persons", "game", "step_forward", "footprints", "stretch", "duel", "wall". */
    property string name: ""
    property color color: Theme.text
    /** Edge length in canvas units. */
    property real size: 96
    /** Stroke width in 48-grid units: by default Theme.iconStroke(size) - about 5 canvas units on screen, between
        2.5 and 4 grid units, so small glyphs do not thin out to hairlines. */
    property real weight: Theme.iconStroke(Math.min(width, height) > 0 ? Math.min(width, height) : size)
    /** Glyph rotation in degrees (clockwise), about the centre. */
    property real angle: 0
    /** Horizontal flip (e.g. a turn arrow toward the other side). */
    property bool flipped: false

    readonly property string pathData: Icons.paths[name] !== undefined ? Icons.paths[name] : ""

    implicitWidth: size
    implicitHeight: size

    Shape {
        id: shape
        width: 48
        height: 48
        anchors.centerIn: parent
        preferredRendererType: Shape.CurveRenderer
        transform: [
            Scale { origin.x: 24; origin.y: 24; xScale: (root.flipped ? -1 : 1) * Math.min(root.width, root.height) / 48; yScale: Math.min(root.width, root.height) / 48 },
            Rotation { origin.x: 24; origin.y: 24; angle: root.angle }
        ]
        visible: root.pathData.length > 0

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
