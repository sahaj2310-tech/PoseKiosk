// SessionActions - the visitor's way out, always on screen (UI_DESIGN 5: "a small 그만하기 tile is always reachable"):
// a quiet ghost pill in the top-right corner of the crown, beside the wordmark row, plus an optional second action
// ("건너뛰기" / "다음"). Touch and mouse always work; the hand cursor only reaches them while the flow allows it
// (Kiosk.session.canQuit: never in the middle of an exercise, where a raised hand belongs to the stretch).
// Screens place it with `area` (normally layout.crown) and include `pointRect` in their pointArea.
// `countdown` (0..1, the share of the time left; < 0 = none) draws a thin ring that runs down in the second pill's
// left end while the screen moves on by itself (results), so a hurried visitor sees they need not wait.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    /** Rectangle (canvas units) of the crown the actions sit in. */
    property rect area: Qt.rect(0, 0, 1337, 460)
    /** Optional second action: "" | "skip" | "next". */
    property string extra: ""
    property bool showQuit: true
    /** Time left before the screen moves on by itself, 0..1 (drawn on the second pill); < 0 = no countdown. */
    property real countdown: -1
    readonly property bool handReach: Kiosk.session.canQuit
    /** Where a screen may map the hand cursor so that these pills are reachable (the whole crown row). */
    readonly property rect pointRect: Qt.rect(area.x, area.y, area.width, Math.min(area.height, 300))

    x: area.x + area.width - width - Theme.margin - Theme.s3
    y: area.y + Theme.s5
    width: row.implicitWidth
    height: row.implicitHeight

    Row {
        id: row
        spacing: Theme.s3
        PillButton {
            id: extraPill
            objectName: "sessionExtraPill"
            visible: root.extra.length > 0
            height: 120
            // Room for the countdown ring in the pill's left end.
            width: implicitWidth + (root.countdown >= 0 ? 1.2 * height : 0)
            text: (I18n.revision, I18n.t(root.extra === "next" ? "session.next" : "session.skip"))
            icon: "arrow"
            kind: "ghost"
            accent: Theme.aqua
            dwellEnabled: root.handReach
            onClicked: Kiosk.choose(root.extra === "next" ? "next" : "skip")
            RingArc {
                objectName: "sessionCountdown"
                x: 14
                y: 14
                width: parent.height - 28
                height: width
                visible: root.countdown >= 0
                progress: Math.max(0, Math.min(1, root.countdown))
                thickness: 7
                color: Theme.alpha(Theme.aqua, 0.9)
                trackColor: Theme.alpha(Theme.text, 0.12)
                capDot: false
                glow: false
            }
        }
        PillButton {
            visible: root.showQuit
            height: 120
            text: (I18n.revision, I18n.t("session.quit"))
            icon: "exit"
            kind: "ghost"
            accent: Theme.muted
            dwellEnabled: root.handReach
            onClicked: Kiosk.choose("quit")
        }
    }
}
