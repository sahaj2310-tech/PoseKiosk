// Heart - one life of the Pose Wall: a filled glowing heart, or a dim empty one once it is lost (it pops and fades
// when lost, a calm single motion). Built from two round lobes and a rotated square, so it renders identically on
// every scene-graph backend.
import QtQuick
import Posekiosk

Item {
    id: root

    property bool alive: true
    property color color: Theme.coral
    property real size: 64

    implicitWidth: size
    implicitHeight: size

    property real _fill: alive ? 1 : 0
    Behavior on _fill { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    onAliveChanged: if (!alive) pop.restart()

    readonly property color _tone: Theme.mix(Theme.alpha(Theme.line, 1), root.color, _fill)

    component Glyph: Item {
        id: g
        property color tone: root._tone
        property real a: root.size * 0.50  // side of the rotated square = diameter of the lobes
        readonly property real cx: root.size / 2
        readonly property real cy: root.size * 0.60
        readonly property real d: a / (2 * Math.SQRT2)
        width: root.size
        height: root.size
        Rectangle {
            x: g.cx - g.a / 2; y: g.cy - g.a / 2; width: g.a; height: g.a
            rotation: 45; antialiasing: true; color: g.tone; radius: g.a * 0.08
        }
        Rectangle {
            x: g.cx - g.d - g.a / 2; y: g.cy - g.d - g.a / 2; width: g.a; height: g.a
            radius: g.a / 2; antialiasing: true; color: g.tone
        }
        Rectangle {
            x: g.cx + g.d - g.a / 2; y: g.cy - g.d - g.a / 2; width: g.a; height: g.a
            radius: g.a / 2; antialiasing: true; color: g.tone
        }
    }

    // Soft glow while alive.
    Glyph {
        anchors.centerIn: parent
        tone: Theme.alpha(root.color, 0.22 * root._fill)
        scale: 1.28
    }
    Glyph {
        anchors.centerIn: parent
        opacity: 0.55 + 0.45 * root._fill
    }
    // The lost life floats up and fades.
    Glyph {
        id: ghost
        anchors.centerIn: parent
        tone: root.color
        opacity: 0
    }
    ParallelAnimation {
        id: pop
        NumberAnimation { target: ghost; property: "opacity"; from: 0.8; to: 0; duration: 700; easing.type: Easing.OutQuad }
        NumberAnimation { target: ghost; property: "scale"; from: 1.0; to: 1.8; duration: 700; easing.type: Easing.OutCubic }
    }
}
