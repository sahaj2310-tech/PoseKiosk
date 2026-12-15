// PoseThumb - a small glass card with a mannequin holding one pose (anatomical spec), mirrored like the visitor.
// Used for the Pose Wall's "coming up" strip and wherever a pose needs showing at a glance.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    /** Anatomical pose spec ({joint: {angle: deg}}), as in exercise files. */
    property var spec: ({})
    property color accent: Theme.violet
    property bool glow: false
    property string drawStyle: "thumbnail"
    property real zoom: 1.0

    implicitWidth: 240
    implicitHeight: 300

    Panel {
        anchors.fill: parent
        padding: 0
        radius: Math.min(Theme.radius, width * 0.16)
        accent: root.glow ? root.accent : "transparent"
        accentStrength: root.glow ? 0.6 : 0
    }
    MannequinItem {
        id: man
        anchors.fill: parent
        anchors.margins: 6
        mirrored: true
        drawStyle: root.drawStyle
        accent: root.accent
        zoom: root.zoom
        showFloor: true
        pitch: 6
    }
    readonly property string _key: JSON.stringify(spec || {})
    on_KeyChanged: man.setPoseSpec(spec || {})
    Component.onCompleted: man.setPoseSpec(spec || {})
}
