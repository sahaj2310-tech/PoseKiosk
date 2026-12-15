// Halo - a soft outer glow around a rounded rectangle, built from concentric translucent rings with an exponential
// fall-off, so it renders the same on every scene-graph backend (no offscreen layer, no shader). Place it under the
// element it glows around with the same geometry (anchors.fill).
import QtQuick

Item {
    id: halo

    property color color: Theme.aqua
    property real radius: Theme.radius
    /** 0..1+ - multiplies the ring alphas. */
    property real strength: 1.0
    /** How far the glow reaches outside the shape, canvas units. */
    property real spread: 30
    /** Number of rings (more = smoother, 6 is plenty). */
    property int rings: 6

    // High contrast switches glows off (Theme.haloScale 0): they soften the edge of what they surround.
    readonly property real _strength: strength * Theme.haloScale
    visible: _strength > 0.01

    Repeater {
        model: halo.rings
        Rectangle {
            required property int index
            readonly property real step: halo.spread / halo.rings
            anchors.fill: parent
            anchors.margins: -(index + 1) * step + 1
            radius: halo.radius + (index + 1) * step
            color: "transparent"
            border.width: step + 1
            border.color: Theme.alpha(halo.color, Math.min(1, 0.15 * Math.exp(-index * 3.2 / halo.rings) * halo._strength))
        }
    }
}
