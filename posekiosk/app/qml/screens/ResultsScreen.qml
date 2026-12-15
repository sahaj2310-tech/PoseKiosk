// ResultsScreen - course: total, stars, per-move scores and a body-region profile as bars in zone B, the coach
// celebrating with today's stretched regions glowing and one encouraging line in zone C. Duel: the winner card.
// Wall: score, best streak and today's top five (UI_DESIGN 6.9). Data: Kiosk.session.results.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi

ScreenBase {
    id: screen

    pointArea: actions.handReach ? actions.pointRect : Qt.rect(0, 0, 0, 0)

    readonly property var r: Kiosk.session.results
    readonly property string kind: r && r.kind ? r.kind : "course"
    readonly property rect b: layout ? layout.body : Qt.rect(60, 460, 1217, 2060)
    readonly property rect c: layout ? layout.coach : Qt.rect(0, 2520, 1337, 800)
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property bool wide: layout ? layout.landscape : false
    /** A short zone B (re-flowed portrait) or a long course gets a smaller headline so the record fits above zone C. */
    readonly property int rowsCourse: (r && r.exercises ? r.exercises.length : 0) + (r && r.regions ? r.regions.length : 0)
    readonly property bool shortB: !wide && b.height < 1700
    readonly property bool tight: shortB || (!wide && rowsCourse > 8)
    /** Landscape: the mirror half is free on this screen - the headline number and the coach go there. */
    readonly property rect leftHalf: layout ? layout.mirror : Qt.rect(60, 460, 1217, 2060)
    readonly property int duelWinner: r && r.winner !== undefined ? r.winner : 2
    readonly property color accent: kind === "duel" ? (duelWinner === 1 ? Theme.coral : duelWinner === 0 ? Theme.aqua : Theme.amber)
                                   : kind === "wall" ? Theme.violet : Theme.aqua

    function pick(v) { return (I18n.revision, I18n.pick(v)) }
    /** A nickname from its stored adjective / animal indices, in the current language. */
    function nickName(parts) {
        if (!parts || parts.length !== 2)
            return ""
        return (I18n.revision, I18n.t("nick.format", { "adj": I18n.t("nick.adj." + parts[0]),
                                                       "animal": I18n.t("nick.animal." + parts[1]) }))
    }
    function playerName(slot) {
        const nicks = screen.r && screen.r.nicks ? screen.r.nicks : []
        const fromNick = nickName(nicks[slot])
        if (fromNick.length > 0)
            return fromNick
        const names = screen.r && screen.r.names ? screen.r.names : []
        const n = names[slot]
        return n && n.length > 0 ? n : (I18n.revision, I18n.t("player.short")).arg(slot + 1)
    }

    TopBar {
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: (I18n.revision, I18n.t("results.title"))
    }

    SessionUi.SessionActions {
        id: actions
        area: layout ? layout.crown : Qt.rect(0, 0, 1337, 460)
        extra: "next"
        // the results move on by themselves: the time left runs down on "다음"
        countdown: Kiosk.session.stageDuration > 0 ? 1 - Kiosk.session.stageProgress : -1
    }

    // ------------------------------------------------------------------ course
    Column {
        id: totalBlock
        visible: screen.kind === "course"
        x: screen.wide ? screen.leftHalf.x : screen.b.x
        width: screen.wide ? screen.leftHalf.width : screen.b.width
        y: screen.wide ? screen.leftHalf.y + Theme.s6 : screen.b.y + Theme.s5

        Column {
            width: parent.width
            spacing: Theme.s2
            Label {
                anchors.horizontalCenter: parent.horizontalCenter
                key: "results.total"
                color: Theme.muted
                weight: Theme.semibold
            }
            Label {
                anchors.horizontalCenter: parent.horizontalCenter
                property real shown: 0
                text: (I18n.revision, I18n.t("results.percent", { "n": Math.round(shown * 100) }))
                size: screen.tight ? Theme.textXl + 40 : Theme.numeral
                weight: Theme.black
                color: Theme.scoreColor(shown)
                font.features: Theme.tabular
                NumberAnimation on shown {
                    running: screen.kind === "course"
                    from: 0; to: screen.r.total || 0; duration: 1400; easing.type: Easing.OutCubic
                }
            }
            StarRow {
                anchors.horizontalCenter: parent.horizontalCenter
                count: 3
                value: screen.r.stars || 0
                starSize: screen.tight ? 120 : 170
            }
            // what was done today: moves completed, the body quiz
            Row {
                anchors.horizontalCenter: parent.horizontalCenter
                topPadding: Theme.s3
                spacing: Theme.s3
                Repeater {
                    model: {
                        const out = []
                        const r = screen.r || {}
                        if (r.count > 0)
                            out.push({ "icon": "check", "c": Theme.aqua, "t": (I18n.revision, I18n.t("session.results.moves", { "count": r.count })) })
                        if (r.quiz && r.quiz.total > 0)
                            out.push({ "icon": "star", "c": Theme.violet, "t": (I18n.revision, I18n.t("session.results.quiz", { "correct": r.quiz.correct, "total": r.quiz.total })) })
                        return out
                    }
                    Rectangle {
                        required property var modelData
                        height: 100
                        width: chipRow.implicitWidth + 2 * Theme.s4
                        radius: height / 2
                        color: Theme.alpha(modelData.c, 0.10)
                        border.width: Theme.hairline
                        border.color: Theme.alpha(modelData.c, 0.5)
                        Row {
                            id: chipRow
                            anchors.centerIn: parent
                            spacing: Theme.s2
                            Icon { anchors.verticalCenter: parent.verticalCenter; name: modelData.icon; size: 54; color: modelData.c; weight: 3 }
                            Label { anchors.verticalCenter: parent.verticalCenter; text: modelData.t; weight: Theme.semibold; wrapMode: Text.NoWrap }
                        }
                    }
                }
            }
        }
    }
    Column {
        visible: screen.kind === "course"
        x: screen.b.x
        width: screen.b.width
        y: screen.wide ? screen.b.y + Theme.s3 : totalBlock.y + totalBlock.height + (screen.tight ? Theme.s3 : Theme.s6)
        spacing: screen.wide || screen.tight ? Theme.s3 : Theme.s5

        Panel {
            width: parent.width
            height: exCol.implicitHeight + 2 * padding
            padding: screen.tight ? Theme.s4 : Theme.pad
            Column {
                id: exCol
                width: parent.width
                spacing: screen.tight ? Theme.s1 : Theme.s3
                Label { key: "results.exercises"; color: Theme.muted; weight: Theme.semibold }
                Repeater {
                    model: screen.r.exercises || []
                    Item {
                        required property var modelData
                        width: exCol.width
                        // A long name (English "Cross-body shoulder stretch") takes a second line instead of an ellipsis.
                        height: Math.max(screen.tight ? 68 : 80, exName.implicitHeight + Theme.s1)
                        Label {
                            id: exName
                            anchors.verticalCenter: parent.verticalCenter
                            width: parent.width - 420
                            text: screen.pick(modelData.name)
                            weight: Theme.semibold
                            wrapMode: Text.WordWrap
                            elide: Text.ElideRight
                            maximumLineCount: 2
                            lineHeight: Theme.leadingTight
                        }
                        StarRow {
                            visible: !modelData.skipped
                            anchors.right: pct.left
                            anchors.rightMargin: Theme.s4
                            anchors.verticalCenter: parent.verticalCenter
                            count: 3
                            value: modelData.stars
                            starSize: 56
                            spacing: Theme.s1
                        }
                        Label {
                            id: pct
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            text: modelData.skipped ? (I18n.revision, I18n.t("session.course.skipped"))
                                  : (I18n.revision, I18n.t("results.percent", { "n": Math.round(modelData.score * 100) }))
                            weight: modelData.skipped ? Theme.semibold : Theme.black
                            color: modelData.skipped ? Theme.muted : Theme.scoreColor(modelData.score)
                            font.features: Theme.tabular
                        }
                    }
                }
            }
        }

        Panel {
            width: parent.width
            height: regCol.implicitHeight + 2 * padding
            padding: screen.tight ? Theme.s4 : Theme.pad
            visible: (screen.r.regions || []).length > 0
            Column {
                id: regCol
                width: parent.width
                spacing: screen.tight ? Theme.s1 : Theme.s3
                /** Width of the names: the longest name in this language (English "Shoulders" ran into its bar). */
                property real nameW: 260
                Label { key: "results.regions"; color: Theme.muted; weight: Theme.semibold }
                Repeater {
                    model: screen.r.regions || []
                    Item {
                        required property var modelData
                        width: regCol.width
                        height: screen.tight ? 62 : 70
                        Label {
                            id: regName
                            width: regCol.nameW
                            anchors.verticalCenter: parent.verticalCenter
                            key: "part.region." + modelData.key
                            weight: Theme.semibold
                            wrapMode: Text.NoWrap
                            onImplicitWidthChanged: regCol.nameW = Math.min(regCol.width * 0.45,
                                                                            Math.max(regCol.nameW, implicitWidth + Theme.s4))
                            Component.onCompleted: regCol.nameW = Math.min(regCol.width * 0.45,
                                                                           Math.max(regCol.nameW, implicitWidth + Theme.s4))
                        }
                        Rectangle {
                            anchors.left: regName.right
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            height: 28
                            radius: 14
                            color: Theme.track
                            Rectangle {
                                property real grow: 0
                                height: parent.height
                                radius: parent.radius
                                width: parent.width * Math.max(0.04, modelData.value) * grow
                                color: Theme.scoreColor(modelData.value)
                                NumberAnimation on grow { from: 0; to: 1; duration: 1100; easing.type: Easing.OutCubic }
                            }
                        }
                    }
                }
            }
        }

        // (tower / portrait: the balance note and the encouraging line sit beside the celebrating coach in zone C)
        Label {
            visible: !cheer.visible
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: screen.balanceKey
            color: Theme.textSoft
        }
        Label {
            visible: !cheer.visible
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "results.encourage." + (screen.r.encourage || "mid")
            size: Theme.textMd
            weight: Theme.black
        }
    }

    // ------------------------------------------------------------------ duel
    Column {
        visible: screen.kind === "duel"
        x: screen.b.x
        width: screen.b.width
        y: screen.eye
        spacing: Theme.s6
        Item {
            anchors.horizontalCenter: parent.horizontalCenter
            width: 440
            height: 440
            Halo { anchors.fill: parent; radius: 220; color: screen.accent; spread: 60; strength: 0.9 }
            Rectangle {
                anchors.fill: parent
                radius: 220
                color: Theme.alpha(screen.accent, 0.12)
                border.width: 8
                border.color: screen.accent
            }
            Icon {
                anchors.centerIn: parent
                size: 230
                name: screen.duelWinner === 2 ? "persons" : "star"
                color: screen.accent
                weight: 2.8
            }
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: screen.duelWinner === 2 ? (I18n.revision, I18n.t("duel.both_great"))
                  : (I18n.revision, I18n.t("duel.winner", { "name": screen.playerName(screen.duelWinner) }))
            size: Theme.textLg
            weight: Theme.black
            color: screen.duelWinner === 2 ? Theme.text : screen.accent
        }
        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s5
            Label {
                anchors.verticalCenter: parent.verticalCenter
                text: (screen.r.wins || [0, 0])[0]
                size: Theme.textXl
                weight: Theme.black
                color: Theme.aqua
                font.features: Theme.tabular
            }
            Label {
                anchors.verticalCenter: parent.verticalCenter
                text: ":"
                size: Theme.textXl
                weight: Theme.black
                color: Theme.muted
            }
            Label {
                anchors.verticalCenter: parent.verticalCenter
                text: (screen.r.wins || [0, 0])[1]
                size: Theme.textXl
                weight: Theme.black
                color: Theme.coral
                font.features: Theme.tabular
            }
        }
        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s5
            PlayerBadge { slot: 0; nickname: screen.playerName(0); active: screen.duelWinner !== 1; textSize: Theme.textSm }
            PlayerBadge { slot: 1; nickname: screen.playerName(1); active: screen.duelWinner !== 0; textSize: Theme.textSm }
        }
        // the rounds: who took each one, with both time-averaged scores
        Panel {
            width: parent.width
            height: roundCol.implicitHeight + 2 * padding
            visible: (screen.r.rounds || []).length > 0
            Column {
                id: roundCol
                width: parent.width
                spacing: Theme.s3
                Label { key: "session.results.rounds"; color: Theme.muted; weight: Theme.semibold }
                Repeater {
                    model: (screen.r.rounds || []).filter(function (h) { return !h.replay })
                    Item {
                        required property var modelData
                        width: roundCol.width
                        height: 84
                        readonly property int w: modelData.winner
                        Label {
                            id: rn
                            anchors.verticalCenter: parent.verticalCenter
                            width: 120
                            text: (I18n.revision, I18n.t("session.results.round", { "n": modelData.round }))
                            weight: Theme.black
                            color: Theme.muted
                            font.features: Theme.tabular
                        }
                        // The pose of the round; a tie (it counted for both players) says so instead.
                        Label {
                            objectName: parent.w === 2 ? "resultsTieRow" : ""
                            anchors.left: rn.right
                            anchors.right: scores.left
                            anchors.rightMargin: Theme.s3
                            anchors.verticalCenter: parent.verticalCenter
                            text: parent.w === 2 ? (I18n.revision, I18n.t("session.results.tie")) : screen.pick(modelData.name)
                            weight: parent.w === 2 ? Theme.black : Theme.semibold
                            color: parent.w === 2 ? Theme.amber : Theme.text
                            elide: Text.ElideRight
                            maximumLineCount: 1
                        }
                        Row {
                            id: scores
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: Theme.s2
                            Label {
                                text: (I18n.revision, I18n.t("results.percent", { "n": Math.round((modelData.means[0] || 0) * 100) }))
                                weight: parent.parent.w === 0 ? Theme.black : Theme.regular
                                color: parent.parent.w === 0 || parent.parent.w === 2 ? Theme.aqua : Theme.muted
                                font.features: Theme.tabular
                            }
                            Label { text: ":"; color: Theme.muted }
                            Label {
                                text: (I18n.revision, I18n.t("results.percent", { "n": Math.round((modelData.means[1] || 0) * 100) }))
                                weight: parent.parent.w === 1 ? Theme.black : Theme.regular
                                color: parent.parent.w === 1 || parent.parent.w === 2 ? Theme.coral : Theme.muted
                                font.features: Theme.tabular
                            }
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ wall
    Column {
        visible: screen.kind === "wall"
        x: screen.b.x
        width: screen.b.width
        y: screen.eye - 60
        spacing: Theme.s5
        Label { anchors.horizontalCenter: parent.horizontalCenter; key: "wall.score"; color: Theme.muted; weight: Theme.semibold }
        Label {
            anchors.horizontalCenter: parent.horizontalCenter
            text: screen.r.score || 0
            size: Theme.numeral
            weight: Theme.black
            color: Theme.violet
            font.features: Theme.tabular
        }
        Label {
            anchors.horizontalCenter: parent.horizontalCenter
            text: (I18n.revision, I18n.t("results.best_streak", { "n": screen.r.best || 0 }))
            size: Theme.textMd
            weight: Theme.semibold
        }
        Label {
            anchors.horizontalCenter: parent.horizontalCenter
            visible: (screen.r.rank || 0) > 0
            text: (I18n.revision, I18n.t("session.results.rank", { "rank": screen.r.rank || 0 }))
            size: Theme.textMd
            weight: Theme.black
            color: Theme.amber
        }
        Panel {
            width: parent.width
            height: topCol.implicitHeight + 2 * padding
            Column {
                id: topCol
                width: parent.width
                spacing: Theme.s3
                Label { key: "results.top5"; color: Theme.muted; weight: Theme.semibold }
                Repeater {
                    model: screen.r.top || []
                    Item {
                        required property var modelData
                        required property int index
                        width: topCol.width
                        height: 80
                        readonly property bool mine: index + 1 === (screen.r.rank || 0)
                        Label { anchors.verticalCenter: parent.verticalCenter; text: index + 1; weight: Theme.black; color: Theme.violet; width: 90; font.features: Theme.tabular }
                        Label {
                            x: 100
                            anchors.verticalCenter: parent.verticalCenter
                            // a nickname already higher on today's board gets "#2", "#3" (session/board.py)
                            text: (modelData.nick ? screen.nickName(modelData.nick) : (modelData.name || ""))
                                  + ((modelData.tag || 0) > 1 ? " #" + modelData.tag : "")
                            weight: parent.mine ? Theme.black : Theme.semibold
                            color: parent.mine ? Theme.amber : Theme.text
                        }
                        Label {
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            text: (I18n.revision, I18n.t("results.points", { "n": modelData.score }))
                            weight: Theme.black
                            font.features: Theme.tabular
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ zone C: the coach celebrates
    readonly property var regionKeys: {
        const out = []
        const regs = screen.r && screen.r.regions ? screen.r.regions : []
        for (let i = 0; i < regs.length; i++)
            out.push(regs[i].key)
        return out
    }
    // Tower / portrait: zone C. Landscape: the free left half, under the course total.
    readonly property rect cheerArea: !wide ? c
        : Qt.rect(leftHalf.x, (kind === "course" ? totalBlock.y + totalBlock.height : leftHalf.y + Theme.s6) + Theme.s5, leftHalf.width,
                  leftHalf.y + leftHalf.height - (kind === "course" ? totalBlock.y + totalBlock.height : leftHalf.y + Theme.s6) - Theme.s5)
    Coach {
        id: cheer
        readonly property real h: Math.max(240, screen.cheerArea.height - Theme.s6)
        visible: !(screen.shortB && screen.kind === "course") && screen.cheerArea.height >= 420
        x: screen.cheerArea.x + Theme.margin
        y: screen.cheerArea.y + Theme.s4
        width: Math.min(h * 0.82, screen.cheerArea.width * 0.4)
        height: h
        accent: screen.accent
        floor: true
        zoom: 0.9
        seconds: 0.9
        holdSeconds: 1.4
        path: ({ "from": {}, "to": { "l_shoulder": { "abduction": 160 }, "r_shoulder": { "abduction": 160 },
                                      "l_elbow": { "flexion": 15 }, "r_elbow": { "flexion": 15 } } })
        highlight: screen.kind === "course" ? (screen.regionKeys.indexOf("neck") >= 0 ? ["neck"] : []).concat(
                                                   screen.regionKeys.indexOf("shoulders") >= 0 ? ["shoulders"] : [],
                                                   screen.regionKeys.indexOf("trunk") >= 0 ? ["trunk"] : [],
                                                   screen.regionKeys.indexOf("hips") >= 0 ? ["hips"] : [])
                                            : []
    }
    Column {
        visible: cheer.visible
        x: cheer.x + cheer.width + Theme.s5
        width: screen.cheerArea.x + screen.cheerArea.width - Theme.margin - x
        y: cheer.y + (cheer.height - height) / 2
        spacing: Theme.s3
        Label {
            width: parent.width
            key: screen.kind === "course" ? "results.encourage." + (screen.r.encourage || "mid")
                 : screen.kind === "duel" ? "results.duel_cheer" : "results.wall_cheer"
            size: Theme.textMd
            weight: Theme.black
            lineHeight: 1.12
        }
        Label {
            width: parent.width
            visible: screen.kind === "course"
            key: screen.balanceKey
            color: Theme.textSoft
            lineHeight: 1.08
        }
    }
    /** The left-right note; "-" when no exercise measured both sides (asymmetry null / sides not distinguishable). */
    readonly property string balanceKey: !r.balance || r.balance === "none" ? "session.results.balance_none"
                                         : "results.balance_" + r.balance
}
