// AdmSlider - a horizontal slider for mouse, touch and keyboard. `value` is shown; while dragging, `live` follows
// the pointer and the owner is told once on release (committed(value)), so a setting is saved once, not per pixel.
// `reversed` puts `to` at the left (e.g. strictness: strict on the right). Arrow keys step, PageUp/Down step x5.
import QtQuick
import Posekiosk

Item {
    id: root

    property real from: 0
    property real to: 1
    property real step: 0.1
    property real value: 0
    property bool reversed: false
    property color accent: Theme.aqua
    /** Function (number) -> text for the value bubble; default: two decimals. */
    property var format: null
    property string leftText: ""
    property string rightText: ""
    /** A marker on the track (e.g. the default value); NaN = none. */
    property real mark: NaN

    readonly property bool dragging: drag.active || tapDrag.pressed
    property real live: value
    readonly property real shown: dragging ? live : value

    signal committed(real value)

    implicitHeight: 150
    implicitWidth: 700
    opacity: enabled ? 1 : 0.38
    activeFocusOnTab: enabled

    function snap(v) {
        const s = step > 0 ? Math.round((v - from) / step) * step + from : v
        return Math.max(Math.min(from, to), Math.min(Math.max(from, to), Number(s.toFixed(4))))
    }
    function fraction(v) { const f = (v - from) / (to - from); return reversed ? 1 - f : f }
    function valueAt(x) {
        let f = Math.max(0, Math.min(1, (x - track.x) / track.width))
        if (reversed)
            f = 1 - f
        return snap(from + f * (to - from))
    }
    function text(v) { return format ? format(v) : Number(v).toFixed(2) }
    function nudge(n) {
        const v = snap(value + n * step * (reversed ? -1 : 1))
        if (v !== value)
            committed(v)
    }

    Keys.onLeftPressed: nudge(-1)
    Keys.onRightPressed: nudge(1)
    Keys.onPressed: (e) => {
        if (e.key === Qt.Key_PageUp) { nudge(5); e.accepted = true }
        else if (e.key === Qt.Key_PageDown) { nudge(-5); e.accepted = true }
    }

    // value bubble
    AdmText {
        id: bubble
        role: "label"
        tabular: true
        text: root.text(root.shown)
        color: root.dragging ? root.accent : Theme.text
        x: Math.max(0, Math.min(root.width - width, knob.x + knob.width / 2 - width / 2))
        y: 0
    }

    Rectangle {
        id: track
        x: 30
        width: root.width - 60
        y: 82
        height: 14
        radius: 7
        color: Theme.alpha(Theme.text, 0.10)
        Rectangle {
            x: root.reversed ? parent.width * root.fraction(root.shown) : 0
            width: root.reversed ? parent.width - x : parent.width * root.fraction(root.shown)
            height: parent.height
            radius: parent.radius
            color: Theme.alpha(root.accent, 0.75)
        }
        Rectangle {
            visible: !isNaN(root.mark)
            x: parent.width * root.fraction(isNaN(root.mark) ? root.from : root.mark) - width / 2
            y: -10
            width: 4
            height: parent.height + 20
            radius: 2
            color: Theme.alpha(Theme.text, 0.45)
        }
    }
    Rectangle {
        id: knob
        width: 56
        height: 56
        radius: 28
        x: track.x + track.width * root.fraction(root.shown) - width / 2
        y: track.y + track.height / 2 - height / 2
        color: Theme.text
        border.width: 6
        border.color: root.accent
        scale: root.dragging ? 1.12 : 1
        Behavior on scale { NumberAnimation { duration: Theme.fast } }
        Rectangle {
            anchors.fill: parent
            anchors.margins: -10
            radius: width / 2
            color: "transparent"
            border.width: 3
            border.color: Theme.alpha(Theme.aqua, 0.8)
            visible: root.activeFocus
        }
    }
    AdmText {
        visible: root.leftText.length > 0
        role: "caption"
        text: root.leftText
        x: 0
        y: track.y + 32
    }
    AdmText {
        visible: root.rightText.length > 0
        role: "caption"
        text: root.rightText
        anchors.right: parent.right
        y: track.y + 32
    }

    // pointer: press anywhere on the track to jump, drag to slide
    Item {
        id: hit
        x: 0
        y: track.y - 40
        width: root.width
        height: 96
        DragHandler {
            id: drag
            target: null
            enabled: root.enabled
            xAxis.enabled: true
            yAxis.enabled: false
            onCentroidChanged: if (active) root.live = root.valueAt(centroid.position.x)
            onActiveChanged: {
                if (active) {
                    root.live = root.valueAt(centroid.position.x)
                } else if (root.live !== root.value) {
                    root.committed(root.live)
                }
            }
        }
        TapHandler {
            id: tapDrag
            enabled: root.enabled
            onTapped: (point) => {
                const v = root.valueAt(point.position.x)
                root.live = v
                if (v !== root.value)
                    root.committed(v)
            }
        }
        HoverHandler { cursorShape: Qt.PointingHandCursor; enabled: root.enabled }
    }
    onValueChanged: if (!dragging) live = value
}
