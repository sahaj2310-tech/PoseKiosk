// HandCursor - the glowing dot that follows a visitor's raised hand.
//
// The item has zero size: (x, y) IS the hotspot, in its parent's coordinates (map PlayerState.cursorX/Y, which are
// 0..1 of the active layout rectangle, onto that rectangle). It registers itself in CursorHub so that every
// DwellArea / DwellTile hit-tests it by position. The ring around the dot shows dwell progress: the larger of the
// `dwell` property and the progress reported by the tile under the cursor.
import QtQuick
import QtQuick.Shapes
import QtQuick.Effects

Item {
    id: root

    property bool active: true
    /** Externally driven dwell progress 0..1 (optional; tiles report their own progress automatically). */
    property real dwell: 0
    property int slot: 0
    property color color: Theme.playerColor(slot)
    /** Diameter of the core dot, canvas units. */
    property real size: 68

    /** Written by DwellArea while this cursor hovers it. */
    property real hubDwell: 0
    readonly property real shownDwell: Math.max(dwell, hubDwell)

    width: 0
    height: 0
    z: 1000

    opacity: active ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    onXChanged: CursorHub.moved()
    onYChanged: CursorHub.moved()
    onActiveChanged: CursorHub.moved()
    Component.onCompleted: CursorHub.register(root)
    Component.onDestruction: CursorHub.unregister(root)

    Item {
        id: visual
        anchors.centerIn: parent
        width: root.size * 4
        height: root.size * 4
        scale: root.active ? 1 : 0.6
        Behavior on scale { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

        // Soft halo, breathing gently (0.5 Hz).
        Shape {
            id: halo
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            SequentialAnimation on scale {
                loops: Animation.Infinite
                running: root.active && root.visible
                NumberAnimation { from: 0.92; to: 1.06; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                NumberAnimation { from: 1.06; to: 0.92; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
            }
            ShapePath {
                strokeColor: "transparent"
                fillGradient: RadialGradient {
                    centerX: halo.width / 2; centerY: halo.height / 2; centerRadius: halo.width / 2
                    focalX: centerX; focalY: centerY
                    GradientStop { position: 0.0; color: Theme.alpha(root.color, 0.42) }
                    GradientStop { position: 0.30; color: Theme.alpha(root.color, 0.16) }
                    GradientStop { position: 1.0; color: Theme.alpha(root.color, 0.0) }
                }
                PathAngleArc { centerX: halo.width / 2; centerY: halo.height / 2; radiusX: halo.width / 2; radiusY: halo.height / 2; startAngle: 0; sweepAngle: 360 }
            }
        }

        RingArc {
            anchors.centerIn: parent
            width: root.size * 2.35
            height: width
            thickness: root.size * 0.16
            progress: root.shownDwell
            color: root.color
            trackColor: Theme.alpha(Theme.text, 0.16)
            glowStrength: 1.4
            capDot: false
        }

        Rectangle {
            id: core
            anchors.centerIn: parent
            width: root.size
            height: width
            radius: width / 2
            color: Theme.mix(root.color, Theme.text, 0.55)
            border.width: root.size * 0.14
            border.color: root.color
        }
        // Glow on the small core only (MultiEffect is reserved for small items).
        MultiEffect {
            source: core
            anchors.fill: core
            autoPaddingEnabled: true
            shadowEnabled: true
            shadowColor: root.color
            shadowBlur: 1.0
            shadowScale: 1.25
            blurMax: 48
        }
    }
}
