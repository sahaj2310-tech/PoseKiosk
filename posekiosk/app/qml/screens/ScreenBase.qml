// ScreenBase - what every screen tells the Stage: where the shared mirror should be, what it shows, and where the
// hand cursor points. Screens are transparent overlays on top of the persistent mirror; they hold no logic beyond
// presentation (the flow lives in Python, Kiosk / Kiosk.session).
//
// docs/APP_CONTRACT.md 6.3 and 8.1 list every property; docs/UI_DESIGN.md 4 the rendering rules (cells, ghost, HUD).
import QtQuick
import Posekiosk

Item {
    id: screen

    /** Zone rectangles of the current surface (Layout.qml), set by the ScreenHost. */
    property QtObject layout: null
    /** Where the shared mirror should be, canvas units; an empty rect hides it. */
    property rect mirrorRect: Qt.rect(0, 0, 0, 0)
    property real mirrorOpacity: 1
    property bool showSkeleton: true
    property bool showGhost: false
    property bool dimOutside: true
    /** Draw the join ring around the heads of people in the zone. */
    property bool joinRing: false
    /** "players" frames the joined players; "zone" also people standing in the zone; "all" the whole image. */
    property string mirrorFocus: "players"
    /** Rectangle onto which hand-cursor coordinates (0..1) are mapped; empty = no cursor on this screen. */
    property rect pointArea: Qt.rect(0, 0, 0, 0)
    /** Show the plinth chrome (brand, privacy mark, language). */
    property bool chrome: true
    /** Stroke width of the ghost (goal pose) in canvas units (at least 20: thinner ghosts do not read from 3 m). */
    property real ghostStroke: 20
    /** Scale of the ghost about the players' centre (1 = in place; the Pose Wall grows it as the wall approaches). */
    property real ghostScale: 1
    /** Pose Wall: approach of the wall 0..1, or < 0 for no wall. Drawn between the video and the ghost. */
    property real wall: -1
    property color wallTint: Theme.grape

    // ---------------------------------------------------------------------------------------- per-player cells
    /** Split the shared mirror into one picture per player: "" (one shared picture), "columns" (side by side) or
        "rows" (one above the other). The MirrorStage glides between the two layouts. */
    property string mirrorSplit: ""
    /** Gap between the two cells, canvas units. */
    property real cellGap: Theme.s3
    /** Fraction of the body height kept free above the head when a cell (or the course) frames a player. */
    property real headroom: 0.12
    /** While the ghost is shown, frame the union of the player and the ghost (the goal pose stays in the picture). */
    property bool ghostFraming: true
    /** Alpha of the inactive goal segments drawn under the ghost's active limbs (the faint "context body"). */
    property real ghostContext: 0.15
    /** Player slot shown in each cell: left to right ("columns") or top to bottom ("rows"). MirrorStage writes it
        when a split starts (the order is then fixed until the split ends). */
    property var cellSlots: [0, 1]

    /** Optional layer drawn inside the shared mirror, registered with the camera image, between the video and the
        skeletons (the Pose Wall's body-shaped opening). The loaded item's parent offers `mirrorView` (sourceRect,
        mirrored, mapFromSource ...), `mirrorStage` (focusPoint), `cellSlot` (-1 in the shared picture, else the
        player slot of that cell) and `cellFocus` (the point the cell scales the wall about, overlay coordinates).
        With a split, one instance is created per cell. */
    property Component mirrorOverlay: null

    readonly property real lw: layout ? layout.w : Theme.canvasWidth
    readonly property real lh: layout ? layout.h : Theme.canvasHeight

    width: lw
    height: lh
}
