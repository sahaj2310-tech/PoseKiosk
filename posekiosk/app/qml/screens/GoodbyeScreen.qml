// GoodbyeScreen - "수고했어요!" for a few seconds with one expanding ring at eye level, and the coach waving goodbye
// below it; then back to attract (UI_DESIGN 6.11).
import QtQuick
import Posekiosk
import Posekiosk.Native

ScreenBase {
    id: screen

    readonly property rect b: layout ? layout.body : Qt.rect(60, 460, 1217, 2060)
    readonly property real eye: layout ? layout.eyeTop : 620
    readonly property bool wide: layout ? layout.landscape : false

    Rectangle {
        id: ring
        x: screen.b.x + screen.b.width / 2 - width / 2
        y: screen.eye + 170 - height / 2
        width: 360
        height: 360
        radius: 180
        color: "transparent"
        border.width: 6
        border.color: Theme.aqua
        opacity: 0
        ParallelAnimation {
            running: true
            NumberAnimation { target: ring; property: "scale"; from: 0.5; to: 3.0; duration: 2200; easing.type: Easing.OutCubic }
            NumberAnimation { target: ring; property: "opacity"; from: 0.9; to: 0; duration: 2200; easing.type: Easing.OutQuad }
        }
    }

    Column {
        x: screen.b.x
        width: screen.b.width
        y: screen.eye
        spacing: Theme.s5
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "goodbye.title"
            size: Theme.textXl
            weight: Theme.black
            fontSizeMode: Text.HorizontalFit
            minimumPixelSize: Theme.textLg
        }
        Label {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            key: "goodbye.sub"
            size: Theme.textMd
            color: Theme.textSoft
        }
        // a one-line recap of the visit that just ended (course: moves and minutes; Pose Wall: points)
        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s3
            readonly property var r: Kiosk.session.results
            Repeater {
                model: {
                    const out = []
                    const r = parent.r || {}
                    if (r.kind === "course" && r.count > 0) {
                        out.push((I18n.revision, I18n.t("session.results.moves", { "count": r.count })))
                        if (r.minutes > 0)
                            out.push((I18n.revision, I18n.t("session.results.minutes", { "n": r.minutes })))
                    } else if (r.kind === "wall") {
                        out.push((I18n.revision, I18n.t("results.points", { "n": r.score || 0 })))
                    }
                    return out
                }
                Rectangle {
                    required property var modelData
                    height: 100
                    width: chip.implicitWidth + 2 * Theme.s4
                    radius: height / 2
                    color: Theme.alpha(Theme.aqua, 0.10)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.aqua, 0.45)
                    Label { id: chip; anchors.centerIn: parent; text: modelData; weight: Theme.semibold; wrapMode: Text.NoWrap }
                }
            }
        }
    }

    // The coach waves goodbye (a quick sway of one raised arm).
    Coach {
        readonly property real topY: screen.eye + 520
        readonly property real bottomY: layout ? (screen.wide ? layout.h - 300 : layout.coach.y + layout.coach.height) : 3320
        x: screen.b.x + (screen.b.width - width) / 2
        y: topY
        height: Math.max(300, bottomY - topY)
        width: Math.min(screen.b.width, height * 0.75)
        accent: Theme.aqua
        floor: true
        zoom: 0.9
        seconds: 0.42
        holdSeconds: 0.06
        highlight: []
        path: ({ "from": { "r_shoulder": { "abduction": 128 }, "r_elbow": { "flexion": 30 } },
                 "to": { "r_shoulder": { "abduction": 168 }, "r_elbow": { "flexion": 18 } } })
    }
}
