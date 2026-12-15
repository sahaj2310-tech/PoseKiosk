// CaptureOverlay - "capture my pose": over the live mirror, the instruction, a 3-2-1 countdown beside the person (it
// must never hide the pose being struck), then a one-second ring while the engine averages the pose ("hold still");
// the result lands on the mannequin, ready to refine by hand.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property rect area: Qt.rect(60, 460, 1217, 2060)
    readonly property string stage_: Studio.captureState
    readonly property bool shown: stage_ === "countdown" || stage_ === "capturing"
    readonly property real dialD: Math.round(Math.min(380, area.width * 0.32))

    opacity: shown ? 1 : 0
    visible: opacity > 0.01
    Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    function t(key) { return (I18n.revision, I18n.t(key)) }

    onStage_Changed: {
        if (stage_ === "countdown") {
            sweep.stop()
            ring.p = 0
            countdown.start()
        } else if (stage_ === "capturing") {
            sweep.duration = Math.round(Studio.captureSeconds * 1000)
            sweep.restart()
        } else {
            countdown.stop()
            sweep.stop()
        }
    }

    // Instruction banner at the top of the mirror.
    Rectangle {
        id: banner
        x: root.area.x + 30
        y: root.area.y + 30
        width: root.area.width - 60
        height: Math.max(130, bannerText.implicitHeight + 50)
        radius: 40
        color: Theme.alpha(Theme.ink, 0.8)
        border.width: Theme.hairline
        border.color: Theme.alpha(root.stage_ === "capturing" ? Theme.violet : Theme.aqua, 0.7)
        Row {
            anchors.centerIn: parent
            spacing: 22
            SIcon { anchors.verticalCenter: parent.verticalCenter; name: "camera"; size: 60; color: root.stage_ === "capturing" ? Theme.violet : Theme.aqua }
            Text {
                id: bannerText
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, banner.width - 160)
                text: root.stage_ === "capturing" ? root.t("studio.capture.hold_still") : root.t("studio.capture.instructions")
                color: Theme.text
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                font.family: Theme.fontFamily
                font.pixelSize: 52
                font.weight: Theme.black
            }
        }
    }

    Countdown {
        id: countdown
        width: root.dialD
        height: width
        x: root.area.x + root.area.width - width - 40
        y: banner.y + banner.height + 40
        seconds: 3
        color: Theme.aqua
        onFinished: Studio.capture()
    }

    // The capture window: a ring that fills once while the pose is read.
    Item {
        x: countdown.x
        y: countdown.y
        width: countdown.width
        height: width
        visible: root.stage_ === "capturing"
        Rectangle {  // keeps the label readable over whatever pose is behind it
            anchors.fill: parent
            anchors.margins: 14
            radius: width / 2
            color: Theme.alpha(Theme.ink, 0.72)
        }
        RingArc {
            id: ring
            anchors.fill: parent
            thickness: 28
            color: Theme.violet
            property real p: 0
            progress: p
        }
        NumberAnimation { id: sweep; target: ring; property: "p"; from: 0; to: 1; duration: 1000; easing.type: Easing.Linear }
        Text {
            anchors.centerIn: parent
            width: parent.width * 0.62
            horizontalAlignment: Text.AlignHCenter
            text: root.t("studio.capture.capturing")
            color: Theme.text
            textFormat: Text.PlainText
            wrapMode: Text.WordWrap
            lineHeight: 1.05
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.body
            font.weight: Theme.black
        }
    }

    ToolButton {
        x: root.area.x + (root.area.width - width) / 2
        y: root.area.y + root.area.height - height - 50
        icon: "close"
        textSize: 40
        text: root.t("studio.capture.cancel")
        onClicked: Studio.cancelCapture()
    }
}
