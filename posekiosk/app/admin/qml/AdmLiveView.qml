// AdmLiveView - the live picture for the admin pages: the whole camera frame (never cropped, letterboxed when the
// panel has another shape), mirrored like the visitor mirror, every person's skeleton, and optionally the floor
// grid and play zone projected through the camera model. Its own VideoFeed registers with Kiosk, so it shows the
// same frames, in lock-step with the overlays, as the visitor mirror would.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property bool showGrid: false
    property bool showZone: false
    property var grid: ({})
    property bool showSkeletons: true
    property real radius: Adm.radius
    readonly property alias view: liveView
    readonly property real imageW: Kiosk.sourceWidth > 0 ? Kiosk.sourceWidth : 1920
    readonly property real imageH: Kiosk.sourceHeight > 0 ? Kiosk.sourceHeight : 1080
    /** Height that shows the whole frame at this width. */
    readonly property real naturalHeight: width * imageH / imageW

    VideoFeed {
        id: liveFeed
        active: root.visible
        Component.onCompleted: Kiosk.registerVideoFeed(liveFeed)
        Component.onDestruction: Kiosk.unregisterVideoFeed(liveFeed)
    }

    MirrorView {
        id: liveView
        anchors.fill: parent
        feed: liveFeed
        mirrored: true
        radius: root.radius
        vignette: 0.25
        margin: 0
        minCropFraction: 0
        backgroundColor: Theme.ink
        letterboxColor: Theme.ink
        targetRect: Qt.rect(0, 0, root.imageW, root.imageH)
        fallbackSourceSize: Qt.size(root.imageW, root.imageH)

        Repeater {
            model: root.showSkeletons ? 4 : 0
            SkeletonItem {
                id: sk
                required property int index
                anchors.fill: parent
                style: "live"
                mirrored: liveView.mirrored
                sourceRect: liveView.sourceRect
                sourceWidth: Kiosk.sourceWidth
                sourceHeight: Kiosk.sourceHeight
                strokeWidth: 5
                baseColor: Theme.alpha(Theme.text, 0.85)
                goodColor: Theme.aqua
                warnColor: Theme.amber
                Component.onCompleted: Kiosk.registerSkeleton(sk, index, "person")
                Component.onDestruction: Kiosk.unregisterSkeleton(sk)
            }
        }
        FloorOverlay {
            view: liveView
            grid: root.grid
            showGrid: root.showGrid
            showZone: root.showZone
            visible: root.showGrid || root.showZone
        }
    }
}
