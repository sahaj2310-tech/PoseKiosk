// SliderRow - a labelled value with a slider (numbers panel). `moved(value)` while dragging or tapping the track,
// `released()` when the gesture ends; `warn` paints the value amber (an angle resting on its limit); `auto` shows the
// value as automatic (dimmed) until the slider is touched; a zero mark shows where neutral is.
import QtQuick
import Posekiosk
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property string label: ""
    property string sublabel: ""
    property real value: 0
    property real from: 0
    property real to: 1
    property int decimals: 0
    property string unit: ""
    property bool warn: false
    property bool auto: false
    property real zero: 0
    property bool showZero: true
    property color accent: Theme.aqua

    signal moved(real value)
    signal released()

    implicitHeight: 150
    readonly property real t: to > from ? Math.max(0, Math.min(1, (value - from) / (to - from))) : 0

    Text {
        id: name
        y: 4
        text: root.label
        color: Theme.text
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.pixelSize: 38
        font.weight: Theme.semibold
    }
    Text {
        anchors.left: name.right
        anchors.leftMargin: 12
        anchors.baseline: name.baseline
        text: root.sublabel
        color: Theme.muted
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.pixelSize: A.Adm.caption
    }
    Text {
        anchors.right: parent.right
        anchors.baseline: name.baseline
        text: root.value.toFixed(root.decimals) + root.unit
        color: root.warn ? Theme.amber : (root.auto ? Theme.muted : Theme.text)
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.pixelSize: A.Adm.body
        font.weight: Theme.black
        font.features: Theme.tabular
    }
    Item {
        id: track
        x: 24
        width: parent.width - 48
        y: 76
        height: 64
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: parent.width
            height: 12
            radius: 6
            color: Theme.track
        }
        Rectangle {
            visible: root.showZero && root.zero > root.from && root.zero < root.to
            x: (root.zero - root.from) / (root.to - root.from) * parent.width - 2
            anchors.verticalCenter: parent.verticalCenter
            width: 4
            height: 34
            radius: 2
            color: Theme.alpha(Theme.muted, 0.7)
        }
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            readonly property real t0: root.showZero ? Math.max(0, Math.min(1, (root.zero - root.from) / Math.max(1e-9, root.to - root.from))) : 0
            x: Math.min(t0, root.t) * parent.width
            width: Math.abs(root.t - t0) * parent.width
            height: 12
            radius: 6
            color: root.warn ? Theme.amber : (root.auto ? Theme.alpha(root.accent, 0.35) : root.accent)
        }
        Rectangle {
            x: root.t * parent.width - width / 2
            anchors.verticalCenter: parent.verticalCenter
            width: 52
            height: 52
            radius: 26
            color: Theme.text
            border.width: 6
            border.color: root.warn ? Theme.amber : (root.auto ? Theme.muted : root.accent)
        }
        MouseArea {
            anchors.fill: parent
            anchors.margins: -16
            cursorShape: Qt.PointingHandCursor
            preventStealing: true
            function emitAt(mx) {
                const tt = Math.max(0, Math.min(1, (mx - 16) / track.width))
                root.moved(root.from + tt * (root.to - root.from))
            }
            onPressed: (mouse) => emitAt(mouse.x)
            onPositionChanged: (mouse) => { if (pressed) emitAt(mouse.x) }
            onReleased: root.released()
            onCanceled: root.released()
        }
    }
}
