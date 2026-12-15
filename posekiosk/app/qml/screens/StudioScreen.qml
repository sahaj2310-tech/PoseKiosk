// StudioScreen - Kiosk mode "studio": the Pose Studio (UI_DESIGN 8). A thin wrapper (APP_CONTRACT 7): the studio
// package owns its QML under posekiosk/app/studio/qml; this screen only tells the shared stage what it needs - the live
// mirror only while the author tries the exercise or captures a pose, no plinth chrome.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../studio/qml" as StudioUi

ScreenBase {
    id: screen

    chrome: false
    dimOutside: false
    mirrorFocus: "players"
    mirrorRect: studio.mirrorRect
    showSkeleton: studio.showSkeleton
    showGhost: studio.showGhost
    ghostStroke: 12

    StudioUi.StudioRoot {
        id: studio
        anchors.fill: parent
        layout: screen.layout
    }
}
