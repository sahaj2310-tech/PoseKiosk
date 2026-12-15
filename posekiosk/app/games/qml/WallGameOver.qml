// WallGameOver - the end of a Pose Wall run: the score counting up, best streak and walls passed, today's rank (or
// "today's best!") and today's top five with the anonymous nicknames (this run highlighted).
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property int score: 0
    property int bestStreak: 0
    property int passes: 0
    property int rank: 0
    property bool newBest: false
    property var board: []
    property bool running: false

    implicitWidth: 1100
    implicitHeight: col.implicitHeight + 2 * Theme.pad

    property real shown: 0
    onRunningChanged: if (running) countUp.restart()

    /** A board entry's nickname: stored adjective / animal indices rendered in the current language (or a text). */
    function nickName(nick) {
        if (nick === undefined || nick === null)
            return ""
        if (typeof nick === "string")
            return nick
        if (nick.length < 2)
            return ""
        return (I18n.revision, I18n.t("nick.format", { "adj": I18n.t("nick.adj." + nick[0]),
                                                       "animal": I18n.t("nick.animal." + nick[1]) }))
    }
    NumberAnimation { id: countUp; target: root; property: "shown"; from: 0; to: root.score; duration: 1400; easing.type: Easing.OutCubic }

    Panel {
        anchors.fill: parent
        accent: Theme.violet
        accentStrength: 0.8
        topColor: Theme.alpha(Theme.panel, 0.94)
        bottomColor: Theme.alpha(Theme.ink, 0.92)
    }

    Column {
        id: col
        x: Theme.pad
        y: Theme.pad
        width: parent.width - 2 * Theme.pad
        spacing: Theme.s3

        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: (I18n.revision, I18n.t("games.wall.game_over"))
            color: Theme.text
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: Theme.textLg
            renderType: Text.CurveRendering
        }
        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: Math.round(root.shown)
            color: Theme.violet
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: Theme.numeral
            font.features: Theme.tabular
            font.letterSpacing: -0.03 * Theme.numeral
            renderType: Text.CurveRendering
        }
        // Today's best, or the rank, as a pill.
        Item {
            width: parent.width
            height: Theme.pillHeight
            visible: root.newBest || root.rank > 0
            Rectangle {
                anchors.centerIn: parent
                width: pillText.implicitWidth + 2 * Theme.s5
                height: parent.height
                radius: height / 2
                color: Theme.alpha(root.newBest ? Theme.amber : Theme.violet, 0.16)
                border.width: Theme.hairline + 1
                border.color: Theme.alpha(root.newBest ? Theme.amber : Theme.violet, 0.7)
                Halo { anchors.fill: parent; radius: parent.radius; color: root.newBest ? Theme.amber : Theme.violet; spread: 26; strength: 0.7 }
                Text {
                    id: pillText
                    anchors.centerIn: parent
                    text: root.newBest ? (I18n.revision, I18n.t("games.wall.new_best"))
                                       : (I18n.revision, I18n.t("games.wall.rank", { "n": root.rank }))
                    color: root.newBest ? Theme.amber : Theme.text
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textMd
                }
            }
        }
        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: (I18n.revision, I18n.t("games.wall.walls_passed", { "n": root.passes })) + "  ·  "
                  + I18n.t("games.wall.best_streak", { "n": root.bestStreak })
            color: Theme.textSoft
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
            wrapMode: Text.WordWrap
        }
        Item { width: 1; height: Theme.s2 }
        Text {
            visible: root.board.length > 0
            text: (I18n.revision, I18n.t("games.wall.board"))
            color: Theme.muted
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
        }
        Repeater {
            model: root.board.length > 0 ? root.board.slice(0, 5) : []
            Item {
                id: entry
                required property var modelData
                required property int index
                // This run's own row (the service marks it; an equal score of an earlier run stays ahead of it).
                readonly property bool mine: modelData.mine !== undefined ? !!modelData.mine
                                                                          : root.rank > 0 && index + 1 === root.rank
                width: col.width
                height: 84
                Rectangle {
                    anchors.fill: parent
                    radius: height / 2
                    color: entry.mine ? Theme.alpha(Theme.violet, 0.20) : Theme.alpha(Theme.text, 0.03)
                    border.width: entry.mine ? Theme.hairline + 1 : 0
                    border.color: Theme.alpha(Theme.violet, 0.6)
                }
                Text {
                    x: Theme.s4
                    anchors.verticalCenter: parent.verticalCenter
                    width: 70
                    text: entry.index + 1
                    color: entry.index === 0 ? Theme.amber : Theme.muted
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textSm
                    font.features: Theme.tabular
                }
                Text {
                    x: Theme.s4 + 80
                    anchors.verticalCenter: parent.verticalCenter
                    width: parent.width - x - 260
                    // a nickname already higher on today's board gets "#2", "#3" (session/board.py tag_repeats)
                    text: root.nickName(entry.modelData.nick)
                          + ((entry.modelData.tag || 0) > 1 ? " #" + entry.modelData.tag : "")
                    color: Theme.text
                    elide: Text.ElideRight
                    font.family: Theme.fontFamily
                    font.weight: entry.mine ? Theme.black : Theme.semibold
                    font.pixelSize: Theme.textSm
                }
                Text {
                    anchors.right: parent.right
                    anchors.rightMargin: Theme.s4
                    anchors.verticalCenter: parent.verticalCenter
                    text: entry.modelData.score
                    color: entry.mine ? Theme.violet : Theme.textSoft
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textSm
                    font.features: Theme.tabular
                }
            }
        }
    }
}
