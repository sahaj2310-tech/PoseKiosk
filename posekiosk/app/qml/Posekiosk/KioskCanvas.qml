// KioskCanvas - the logical design surface. Content is authored in canvas units on a 1337 x 3840 surface that is
// scaled uniformly to fit the parent and centred, with black letterbox bars (docs/UI_DESIGN.md section 2).
//
// aspectClass of the available area (after rotation), by height / width:  > 2.2 "tower" (the product),
// 1 / 1.3 .. 2.2 "portrait", wider than 1.3 : 1 "landscape".
//
// reflow: false (default, the contract's fixed surface): always 1337 x 3840, letterboxed.
// reflow: true: in the "portrait" and "landscape" classes the surface takes the shape of the screen instead, keeping
// the type scale legible: portrait keeps the 1337 column width (surface 1337 x H), landscape is 2160 units tall
// (surface W x 2160). Screens read surfaceWidth / surfaceHeight / aspectClass and re-flow (landscape: mirror left,
// information column right). The tower class is always the fixed 1337 x 3840 surface.
//
// rotationDeg 0 / 90 / 180 / 270 rotates the whole canvas for panels that Windows reports unrotated; autoRotate picks
// 0 or 90, whichever makes the canvas tallest. Input (touch, mouse, hand cursor) inside the surface is in canvas units.
import QtQuick

Item {
    id: root

    property int rotationDeg: 0
    property bool autoRotate: false
    property bool reflow: false
    /** Height of the reflowed landscape surface, canvas units. */
    property real landscapeHeight: 2160
    property color letterboxColor: "black"
    property color backgroundColor: Theme.ink

    default property alias content: surface.data
    readonly property alias surface: surface

    readonly property int effectiveRotation: autoRotate ? (width > height * 1.05 ? 90 : 0) : (((Math.round(rotationDeg / 90) * 90) % 360) + 360) % 360
    readonly property bool sideways: effectiveRotation === 90 || effectiveRotation === 270
    readonly property real availableWidth: sideways ? height : width
    readonly property real availableHeight: sideways ? width : height
    readonly property real aspectRatio: availableWidth > 0 ? availableHeight / availableWidth : 0
    readonly property string aspectClass: aspectRatio > 2.2 ? "tower" : (aspectRatio >= 1 / 1.3 ? "portrait" : "landscape")
    readonly property bool reflowed: reflow && aspectClass !== "tower"

    readonly property real scaleFactor: {
        if (availableWidth <= 0 || availableHeight <= 0)
            return 1
        if (!reflowed)
            return Math.min(availableWidth / Theme.canvasWidth, availableHeight / Theme.canvasHeight)
        if (aspectClass === "portrait")
            return availableWidth / Theme.canvasWidth
        return availableHeight / landscapeHeight
    }
    readonly property real surfaceWidth: reflowed ? availableWidth / scaleFactor : Theme.canvasWidth
    readonly property real surfaceHeight: reflowed ? availableHeight / scaleFactor : Theme.canvasHeight

    width: parent ? parent.width : Theme.canvasWidth
    height: parent ? parent.height : Theme.canvasHeight

    /** Map a point in this item's (screen) coordinates to canvas units. */
    function toCanvas(px, py) { return root.mapToItem(surface, px, py) }
    /** Map a point in canvas units to this item's (screen) coordinates. */
    function fromCanvas(cx, cy) { return surface.mapToItem(root, cx, cy) }

    Rectangle {
        anchors.fill: parent
        color: root.letterboxColor
    }

    Item {
        id: frame
        width: root.availableWidth
        height: root.availableHeight
        anchors.centerIn: parent
        rotation: root.effectiveRotation

        Rectangle {
            x: surface.x
            y: surface.y
            width: surface.width * root.scaleFactor
            height: surface.height * root.scaleFactor
            color: root.backgroundColor
        }

        Item {
            id: surface
            width: root.surfaceWidth
            height: root.surfaceHeight
            x: (frame.width - width * root.scaleFactor) / 2
            y: (frame.height - height * root.scaleFactor) / 2
            scale: root.scaleFactor
            transformOrigin: Item.TopLeft
            clip: true
        }
    }
}
