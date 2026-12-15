// PauseVeil - the visitor stepped out of the play zone (UI_DESIGN 5: 4 s pauses, 10 s ends the session). The whole
// surface dims and a calm card at eye level says what happened and how to carry on; a ring runs down the seconds
// until the session ends by itself. Never an error tone, never a red X.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../qml/screens"

Item {
    id: root

    property QtObject layout: null
    /** Show it at all (the host passes whether the current mode belongs to a session). */
    property bool enabledHere: true
    readonly property bool shown: enabledHere && Kiosk.session.paused
    readonly property int secondsLeft: Kiosk.session.leaving
    readonly property rect body: layout ? layout.body : Qt.rect(60, 460, 1217, 2060)
    readonly property real eye: layout ? layout.eyeTop : 620

    opacity: shown ? 1 : 0
    visible: opacity > 0.01
    Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

    // swallow touches while the veil is up (the screen underneath is frozen anyway)
    MouseArea { anchors.fill: parent; enabled: root.shown }

    Rectangle {
        anchors.fill: parent
        color: Theme.alpha(Theme.ink, 0.74)
    }

    Panel {
        id: card
        // tower / portrait: zone B at eye level; landscape: the middle of the whole screen
        x: root.layout && root.layout.landscape ? (root.width - width) / 2 : root.body.x + (root.body.width - width) / 2
        y: root.layout && root.layout.landscape ? (root.height - height) / 2 : root.eye
        width: Math.min(root.body.width, 1100)
        height: col.implicitHeight + 2 * padding
        accent: Theme.amber
        accentStrength: 0.55
        scale: 0.96 + 0.04 * root.opacity
        Column {
            id: col
            width: parent.width
            spacing: Theme.s4
            Item {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 260
                height: 260
                RingArc {
                    anchors.fill: parent
                    progress: Math.max(0, Math.min(1, root.secondsLeft / 6))
                    thickness: 18
                    color: Theme.amber
                    trackColor: Theme.alpha(Theme.amber, 0.16)
                    Behavior on progress { NumberAnimation { duration: 900; easing.type: Easing.Linear } }
                }
                Icon {
                    anchors.centerIn: parent
                    size: 128
                    name: "step_forward"
                    color: Theme.amber
                    weight: 3
                    SequentialAnimation on anchors.verticalCenterOffset {
                        loops: Animation.Infinite
                        running: root.shown
                        NumberAnimation { from: -10; to: 10; duration: 1100; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 10; to: -10; duration: 1100; easing.type: Easing.InOutSine }
                    }
                }
            }
            Label {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                key: "session.paused.title"
                size: Theme.textLg
                weight: Theme.black
            }
            Label {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                key: "session.paused.sub"
                size: Theme.textMd
                weight: Theme.semibold
                color: Theme.textSoft
            }
            Label {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                visible: root.secondsLeft > 0
                key: "session.paused.ends"
                args: ({ "seconds": root.secondsLeft })
                color: Theme.muted
            }
        }
    }
}
