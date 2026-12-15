// OfflineScreen - the engine has been unreachable for more than 2 s: a calm card and a breathing dot while the link
// reconnects with back-off. Never an error message on a visitor screen. The coach keeps demonstrating its stretches
// (it runs locally, no engine needed), half-transparent, so the totem reads as "getting ready", not "switched off".
import QtQuick
import Posekiosk
import Posekiosk.Native

ScreenBase {
    id: screen

    readonly property rect b: layout ? layout.body : Qt.rect(56, 460, 1225, 2060)
    readonly property var coachMoves: {
        const out = []
        const ex = Kiosk.exercises
        for (let i = 0; i < ex.length && out.length < 3; i++)
            if (ex[i].roles && ex[i].roles.indexOf("course") >= 0)
                out.push(ex[i])
        for (let j = 0; j < ex.length && out.length < 3; j++)
            if (out.indexOf(ex[j]) < 0)
                out.push(ex[j])
        return out
    }

    Wordmark {
        x: (layout ? layout.crown.x + (layout.crown.width - width) / 2 : (1337 - width) / 2)
        y: layout ? layout.crown.y + layout.crown.height * 0.4 : 180
        size: Theme.textLg
    }

    Column {
        id: card
        x: screen.b.x
        width: screen.b.width
        y: layout ? layout.eyeTop + 120 : 740
        spacing: Theme.s5
        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            width: 56; height: 56; radius: 28
            color: Theme.aqua
            SequentialAnimation on opacity {
                loops: Animation.Infinite
                running: screen.visible  // nothing to animate while the screen is not on show
                NumberAnimation { from: 0.25; to: 1; duration: 1000; easing.type: Easing.InOutSine }
                NumberAnimation { from: 1; to: 0.25; duration: 1000; easing.type: Easing.InOutSine }
            }
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "offline.title"
            size: Theme.textLg
            weight: Theme.black
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "offline.sub"
            role: "instruction"
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "offline.detail"
            color: Theme.muted
        }
    }

    // The local coach loop, at half strength under the card.
    Coach {
        objectName: "offlineCoach"
        readonly property rect r: layout && layout.landscape ? layout.mirror
                                  : Qt.rect(0, card.y + card.height + Theme.s6, screen.lw,
                                            (layout ? layout.plinth.y : 3320) - card.y - card.height - Theme.s6 - Theme.s4)
        x: r.x
        y: r.y
        width: r.width
        height: Math.max(200, r.height)
        exercises: screen.coachMoves
        accent: Theme.aqua
        seconds: 2.8
        holdSeconds: 1.4
        opacity: 0.5
        visible: screen.coachMoves.length > 0
    }
}
