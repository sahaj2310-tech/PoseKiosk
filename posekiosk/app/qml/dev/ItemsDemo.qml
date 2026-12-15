// Development demo of the native items (VideoFeed, SkeletonItem, MannequinItem).
// Driven by tests/app/items_demo.py; not part of the visitor flow, so it carries no catalogue text:
// every caption is supplied by the driver through the `captions` property.
import QtQuick
import QtMultimedia
import Posekiosk.Native 1.0

Rectangle {
    id: root
    color: "#05070A"
    width: 1337 * 0.5
    height: 2200 * 0.5

    // Logical canvas, scaled uniformly into whatever window size the driver chooses.
    readonly property real canvasW: 1337
    readonly property real canvasH: 2200
    readonly property real s: Math.min(width / canvasW, height / canvasH)
    property var captions: ({ mirror: "", coach: "", studio: "", stats: "" })
    property int sourceWidth: 1280
    property int sourceHeight: 720

    FontLoader { id: semibold; source: Qt.resolvedUrl("../../assets/fonts/Pretendard-SemiBold.otf") }
    FontLoader { id: regular; source: Qt.resolvedUrl("../../assets/fonts/Pretendard-Regular.otf") }

    Item {
        id: canvas
        objectName: "canvas"
        width: root.canvasW
        height: root.canvasH
        scale: root.s
        transformOrigin: Item.TopLeft
        x: (root.width - width * root.s) / 2

        // ---------------------------------------------------------------- mirror panel: video + skeleton + ghost
        Rectangle {
            id: mirrorPanel
            x: 60; y: 60
            width: canvas.width - 120
            height: 1000
            radius: 48
            color: "#0D1218"
            border.color: "#1E2A36"
            border.width: 2
            clip: true

            Item {
                id: mirror
                objectName: "mirror"
                anchors.fill: parent
                anchors.margins: 2
                // The part of the camera image shown (PreserveAspectCrop, centred) - what MirrorView exposes.
                readonly property real cropScale: Math.max(width / root.sourceWidth, height / root.sourceHeight)
                readonly property rect sourceRect: Qt.rect((root.sourceWidth - width / cropScale) / 2,
                                                           (root.sourceHeight - height / cropScale) / 2,
                                                           width / cropScale, height / cropScale)

                VideoOutput {
                    id: video
                    objectName: "video"
                    anchors.fill: parent
                    fillMode: VideoOutput.PreserveAspectCrop
                    mirrored: true
                }
                VideoFeed {
                    id: feed
                    objectName: "feed"
                    videoSink: video.videoSink
                }
                SkeletonItem {
                    id: ghost
                    objectName: "ghost"
                    anchors.fill: parent
                    style: "ghost"
                    mirrored: true
                    sourceWidth: root.sourceWidth
                    sourceHeight: root.sourceHeight
                    sourceRect: mirror.sourceRect
                    strokeWidth: 9
                    // The ghost breathes (UI_DESIGN 3: opacity 0.55-0.75 at 0.5 Hz) on the render thread.
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite
                        NumberAnimation { from: 0.55; to: 0.75; duration: 1000; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 0.75; to: 0.55; duration: 1000; easing.type: Easing.InOutSine }
                    }
                }
                SkeletonItem {
                    id: live
                    objectName: "live"
                    anchors.fill: parent
                    style: "live"
                    mirrored: true
                    sourceWidth: root.sourceWidth
                    sourceHeight: root.sourceHeight
                    sourceRect: mirror.sourceRect
                    strokeWidth: 7
                }
            }
        }
        Text {
            x: 100; y: 1080
            text: root.captions.mirror || ""
            color: "#8FA1B3"
            font.family: regular.name
            font.pixelSize: 40
        }

        // ---------------------------------------------------------------- coach (rotating, cycling) and studio
        Rectangle {
            id: coachPanel
            x: 60; y: 1160
            width: (canvas.width - 120 - 40) / 2
            height: 920
            radius: 48
            color: "#0D1218"
            border.color: "#1E2A36"
            border.width: 2
            MannequinItem {
                id: coach
                objectName: "coach"
                anchors.fill: parent
                anchors.margins: 24
                mirrored: true
                pitch: 7
                NumberAnimation on yaw {
                    running: root.captions.spin !== false
                    loops: Animation.Infinite
                    from: -40; to: 320; duration: 24000
                }
            }
        }
        Rectangle {
            id: studioPanel
            x: coachPanel.x + coachPanel.width + 40; y: 1160
            width: coachPanel.width
            height: 920
            radius: 48
            color: "#0D1218"
            border.color: "#1E2A36"
            border.width: 2
            MannequinItem {
                id: studio
                objectName: "studio"
                anchors.fill: parent
                anchors.margins: 24
                drawStyle: "studio"
                showCamera: true
                clip: true  // the floor grid and camera marker may extend past the figure's frame
                interactive: true
                yaw: 28
                pitch: 12
            }
        }
        Text {
            x: 100; y: 2100
            text: (root.captions.coach || "") + "      " + (root.captions.studio || "")
            color: "#8FA1B3"
            font.family: regular.name
            font.pixelSize: 40
        }
        Text {
            anchors.right: parent.right; anchors.rightMargin: 100; y: 1080
            text: root.captions.stats || ""
            color: "#19E3C2"
            font.family: semibold.name
            font.pixelSize: 40
        }
    }
}
