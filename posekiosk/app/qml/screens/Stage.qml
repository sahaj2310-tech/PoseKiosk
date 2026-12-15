// Stage - everything on the canvas surface, back to front: ambient backdrop, the persistent mirror (it glides between
// the positions the screens ask for instead of popping in and out), the cross-fading screens, the plinth chrome and
// the hand cursors.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: stage

    property QtObject layout: null
    readonly property Item screen: host.current

    Backdrop {
        anchors.fill: parent
        calm: Kiosk.mode === "attract" || Kiosk.mode === "offline"
        animate: Kiosk.mode === "attract"
    }

    MirrorStage {
        id: mirror
        objectName: "mirrorStage"
        screen: stage.screen
    }

    ScreenHost {
        id: host
        anchors.fill: parent
        layout: stage.layout
    }

    Plinth {
        layout: stage.layout
        opacity: stage.screen && stage.screen.chrome ? 1 : 0
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    // One hand cursor per player; DwellTile / StarRow hit-test them by position (CursorHub).
    Repeater {
        model: [Kiosk.player0, Kiosk.player1]
        HandCursor {
            required property var modelData
            readonly property rect area: stage.screen ? stage.screen.pointArea : Qt.rect(0, 0, 0, 0)
            slot: modelData.slot
            active: modelData.present && modelData.cursorActive && area.width > 0
            x: area.x + modelData.cursorX * area.width
            y: area.y + modelData.cursorY * area.height
            Behavior on x { SmoothedAnimation { velocity: 6000; reversingMode: SmoothedAnimation.Immediate } }
            Behavior on y { SmoothedAnimation { velocity: 6000; reversingMode: SmoothedAnimation.Immediate } }
        }
    }
}
