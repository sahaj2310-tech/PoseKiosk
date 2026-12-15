// AttractScreen - black glass at rest: the wordmark, one inviting line at eye level, and the coach cycling slowly
// through three stretches full height. When someone is in view their faint silhouette-skeleton appears (no video)
// and the line greets them (UI_DESIGN 6.1). Nobody has chosen a language yet: the line and the one under it are in
// both languages (the current one first, the other under it, smaller).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi

ScreenBase {
    id: screen

    mirrorRect: Qt.rect(0, 0, 0, 0)
    showSkeleton: false
    chrome: true

    readonly property bool someone: Kiosk.people.length > 0
    readonly property var coachMoves: {
        const out = []
        const ex = Kiosk.exercises
        for (let i = 0; i < ex.length && out.length < 3; i++)
            if (ex[i].roles && ex[i].roles.indexOf("course") >= 0)
                out.push(ex[i])
        return out
    }

    // ------------------------------------------------------------------ crown
    Wordmark {
        y: layout ? layout.crown.y + layout.crown.height * 0.36 : 160
        x: layout && layout.landscape ? layout.crown.x + (layout.crown.width - width) / 2 : (parent.width - width) / 2
        size: Theme.textLg + 16
        showTagline: true
        onAdminRequested: Kiosk.go("admin")
    }

    // ------------------------------------------------------------------ the line, at eye level
    Column {
        id: line
        x: layout ? (layout.landscape ? layout.infoX : Theme.margin) : Theme.margin
        width: layout ? (layout.landscape ? layout.infoW : layout.w - 2 * Theme.margin) : 1217
        y: layout ? layout.eyeTop : 620
        spacing: Theme.s4

        SessionUi.BiLine {
            objectName: "attractLine"
            width: parent.width
            key: screen.someone ? "attract.someone_there" : "attract.line"
            size: Theme.textLg
            minimumSize: Theme.textMd
        }
        SessionUi.BiLine {
            objectName: "attractSub"
            width: parent.width
            key: "attract.sub"
            size: Theme.textMd
            weight: Theme.semibold
            color: Theme.textSoft
            otherColor: Theme.muted
        }
    }

    // ------------------------------------------------------------------ coach, full height, plus faint silhouettes
    Item {
        id: hero
        // Under the invitation (and its breathing line) down to the plinth.
        readonly property real heroTop: line.y + line.height + Theme.s7
        readonly property rect r: layout ? (layout.landscape ? layout.mirror
                                                              : Qt.rect(0, heroTop, layout.w, layout.plinth.y - heroTop - Theme.s4))
                                        : Qt.rect(0, 1040, 1337, 2240)
        x: r.x
        y: r.y
        width: r.width
        height: r.height

        Coach {
            anchors.fill: parent
            anchors.margins: Theme.s4
            exercises: screen.coachMoves
            accent: Theme.aqua
            // Full height on the tower: the walk-up moves stay within one stature wide, so the figure may be zoomed.
            zoom: layout && layout.landscape ? 1.0 : 1.28
            seconds: 2.8
            holdSeconds: 1.4
            opacity: screen.someone ? 0.55 : 1.0
            Behavior on opacity { NumberAnimation { duration: Theme.slow * 2 } }
        }

        // Passers-by as faint silhouettes over the whole camera picture (no video at rest).
        Item {
            id: ghosts
            anchors.fill: parent
            opacity: screen.someone ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: Theme.slow * 2; easing.type: Theme.easing } }
            readonly property real sw: Kiosk.sourceWidth > 0 ? Kiosk.sourceWidth : 1920
            readonly property real sh: Kiosk.sourceHeight > 0 ? Kiosk.sourceHeight : 1080
            // cover-crop the camera frame into this area, centred
            readonly property real cropW: Math.min(sw, sh * width / Math.max(1, height))
            readonly property rect crop: Qt.rect((sw - cropW) / 2, 0, cropW, sh)
            Repeater {
                model: 3
                SkeletonItem {
                    id: sil
                    required property int index
                    anchors.fill: parent
                    style: "silhouette"
                    mirrored: true
                    sourceRect: ghosts.crop
                    sourceWidth: Kiosk.sourceWidth
                    sourceHeight: Kiosk.sourceHeight
                    strokeWidth: 30
                    baseColor: Theme.alpha(Theme.text, 0.16)
                    // No video under the silhouettes: drawn latency-compensated (registered = false).
                    Component.onCompleted: Kiosk.registerSkeleton(sil, index, "person", false)
                    Component.onDestruction: Kiosk.unregisterSkeleton(sil)
                }
            }
        }
    }

    // A thin luminous line under the invitation breathes slowly (0.25 Hz).
    Rectangle {
        anchors.horizontalCenter: line.horizontalCenter
        y: line.y + line.height + Theme.s5
        width: 360
        height: 4
        radius: 2
        color: Theme.aqua
        SequentialAnimation on opacity {
            loops: Animation.Infinite
            running: screen.visible  // nothing to animate while the screen is not on show
            NumberAnimation { from: 0.25; to: 0.9; duration: 2000; easing.type: Easing.InOutSine }
            NumberAnimation { from: 0.9; to: 0.25; duration: 2000; easing.type: Easing.InOutSine }
        }
    }
}
