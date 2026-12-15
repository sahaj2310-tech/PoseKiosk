// Countdown - "3 - 2 - 1 - 시작!" with a ring that sweeps once per second. Each number lands with a scale-down and
// fade-in and leaves with a short fade; a tick tone per second and a "go" tone at the end, then finished().
// start() begins (also automatically when autoStart and the item becomes visible); stop() cancels.
import QtQuick

Item {
    id: root

    property int seconds: 3
    property bool autoStart: false
    property color color: Theme.aqua
    property string tickTone: "tick"
    property string goTone: "go"
    readonly property bool running: _running
    /** Number on screen (0 = the go word). */
    readonly property int remaining: _remaining

    signal finished()

    implicitWidth: 520
    implicitHeight: 520

    property bool _running: false
    property int _remaining: 0

    function start() {
        _remaining = Math.max(1, seconds)
        _running = true
        _beat()
        timer.restart()
    }
    function stop() {
        timer.stop()
        _running = false
        beatAnim.stop()
        sweep.stop()
        face.opacity = 0
    }
    function _beat() {
        Theme.tone(_remaining > 0 ? tickTone : goTone)
        beatAnim.restart()
        if (_remaining > 0)
            sweep.restart()
    }

    onVisibleChanged: if (visible && autoStart && !_running) start()
    Component.onCompleted: if (visible && autoStart) start()

    Timer {
        id: timer
        interval: 1000
        repeat: true
        onTriggered: {
            if (root._remaining > 0) {
                root._remaining -= 1
                root._beat()
                if (root._remaining === 0) {
                    timer.stop()
                    doneTimer.restart()
                }
            }
        }
    }
    Timer {
        id: doneTimer
        interval: 700
        onTriggered: {
            root._running = false
            fadeOut.restart()
            root.finished()
        }
    }

    RingArc {
        id: ring
        anchors.fill: parent
        thickness: Math.max(16, Math.min(width, height) * 0.045)
        color: root.color
        opacity: root._running && root._remaining > 0 ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        property real p: 0
        progress: p
        NumberAnimation { id: sweep; target: ring; property: "p"; from: 0; to: 1; duration: 1000; easing.type: Easing.Linear }
    }

    Item {
        id: face
        anchors.fill: parent
        opacity: 0
        Text {
            anchors.centerIn: parent
            text: root._remaining > 0 ? root._remaining : Theme.tr("countdown.go")
            color: root._remaining > 0 ? Theme.text : root.color
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.features: Theme.tabular
            readonly property real px: root._remaining > 0 ? Math.min(Theme.numeral * 1.3, Math.min(root.width, root.height) * 0.62) : Math.min(Theme.textXl, root.width * 0.3)
            font.pixelSize: px
            font.letterSpacing: -0.02 * px
            renderType: Text.CurveRendering
            width: Math.min(implicitWidth, root.width * 1.4)
            fontSizeMode: Text.HorizontalFit
            horizontalAlignment: Text.AlignHCenter
        }
    }

    SequentialAnimation {
        id: beatAnim
        ParallelAnimation {
            NumberAnimation { target: face; property: "opacity"; from: 0; to: 1; duration: Theme.normal; easing.type: Theme.easing }
            NumberAnimation { target: face; property: "scale"; from: 1.45; to: 1.0; duration: Theme.slow; easing.type: Theme.easing }
        }
        PauseAnimation { duration: 340 }
        ParallelAnimation {
            NumberAnimation { target: face; property: "opacity"; to: root._remaining > 0 ? 0.0 : 1.0; duration: Theme.normal; easing.type: Theme.easingIn }
            NumberAnimation { target: face; property: "scale"; to: root._remaining > 0 ? 0.86 : 1.0; duration: Theme.normal; easing.type: Theme.easingIn }
        }
    }
    NumberAnimation { id: fadeOut; target: face; property: "opacity"; to: 0; duration: Theme.normal; easing.type: Theme.easingIn }
}
