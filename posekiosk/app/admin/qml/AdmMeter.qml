// AdmMeter - a horizontal gauge: `fraction` (0..1, < 0 = nothing measured) fills the bar in `tone`; the target sits
// at `targetAt` (default 75 %) as a bright tick so "how far from the goal" reads at a glance.
import QtQuick
import Posekiosk

Item {
    id: root

    property real fraction: -1
    property real targetAt: 0.75
    property string tone: "neutral"
    readonly property color tint: tone === "neutral" ? Theme.muted : Adm.tone(tone)

    implicitHeight: 22
    implicitWidth: 400

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.alpha(Theme.text, 0.08)
    }
    Rectangle {
        visible: root.fraction >= 0
        height: parent.height
        radius: height / 2
        width: Math.max(height, parent.width * Math.max(0, Math.min(1, root.fraction)))
        color: Theme.alpha(root.tint, 0.85)
        Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }
    // striped "no data" track
    Row {
        visible: root.fraction < 0
        anchors.fill: parent
        clip: true
        spacing: 14
        Repeater {
            model: Math.ceil(root.width / 28)
            Rectangle { width: 14; height: root.height; color: Theme.alpha(Theme.text, 0.06); radius: 3 }
        }
    }
    Rectangle {
        x: root.width * root.targetAt - 2
        y: -8
        width: 4
        height: root.height + 16
        radius: 2
        color: Theme.text
        opacity: 0.85
    }
}
