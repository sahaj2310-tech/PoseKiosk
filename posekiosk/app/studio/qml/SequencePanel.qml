// SequencePanel - the exercise as a sequence (UI_DESIGN 8 "Keyframes & timeline"): the title with the durations and the
// play preview, the strip of key poses (cards with little mannequins, moves as arrows, holds as badges) and the
// timing of the selected pose and of the whole exercise.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property var popover: null
    signal renameRequested()
    signal photoRequested()

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function secs(v) { return (+v).toFixed(1).replace(/\.0$/, "") }

    Item {
        id: head
        width: parent.width
        height: 96
        Text {
            id: title
            anchors.verticalCenter: parent.verticalCenter
            text: root.t("studio.strip.title")
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 50
            font.weight: Theme.black
        }
        Text {
            anchors.left: title.right
            anchors.leftMargin: 22
            anchors.right: playBtn.left
            anchors.rightMargin: 16
            anchors.baseline: title.baseline
            text: root.t("studio.strip.totals", { "once": root.secs(Studio.cycleSeconds), "total": Math.round(Studio.totalSeconds) })
            color: Theme.muted
            textFormat: Text.PlainText
            elide: Text.ElideRight
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.caption
            font.features: Theme.tabular
        }
        ToolButton {
            id: playBtn
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            height: 96
            icon: Studio.playing ? "stop" : "play"
            accent: Theme.violet
            checked: Studio.playing
            textSize: 36
            text: root.t(Studio.playing ? "studio.timing.stop" : "studio.timing.play")
            onClicked: Studio.togglePlay()
        }
    }

    BeatStrip {
        id: strip
        y: head.height + 12
        width: parent.width
        height: 300
        cardW: 256  // (a three-line beat name at 34 fits: "Wide stance, hands on hips again")
        onPhotoRequested: root.photoRequested()
    }

    TimingBar {
        y: strip.y + strip.height + 20
        width: parent.width
        popover: root.popover
        onRenameRequested: root.renameRequested()
    }
}
