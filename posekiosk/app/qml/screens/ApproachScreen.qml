// ApproachScreen - "stand on the footprints": a large top-down ZoneMap with the visitor's dot ("나 / You", the person
// the flow is guiding) and a pulsing footprint target, and one concrete hint at eye level (step back / forward / left
// / right) from Kiosk.session. Nobody has chosen a language yet: the title, the hint and the line under the map are
// in both languages (the current one first, the other under it, smaller).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi

ScreenBase {
    id: screen

    mirrorRect: Qt.rect(0, 0, 0, 0)
    readonly property string hint: Kiosk.session.approachHint
    readonly property var zone: Kiosk.zone
    /** The person the flow guides: whoever stands nearest the footprints (in the zone first). */
    readonly property int youTrack: {
        const pp = Kiosk.people
        const xc = 0.5 * (zone.xMin + zone.xMax), zc = 0.5 * (zone.zMin + zone.zMax)
        let best = -1, bestD = 1e9
        for (let i = 0; i < pp.length; i++) {
            if (pp[i].engaged)
                continue
            const d = Math.abs(pp[i].x - xc) + Math.abs(pp[i].z - zc) + (pp[i].inZone ? 0 : 100)
            if (d < bestD) { bestD = d; best = pp[i].trackId }
        }
        return best
    }

    // The crown as on every other visitor screen (wordmark, then the title where the join screen will have its own),
    // so the approach -> join hand-over keeps the eye in one place.
    TopBar {
        id: crown
        x: layout ? layout.crown.x : 0
        y: layout ? layout.crown.y : 0
        width: layout ? layout.crown.width : 1337
        height: layout ? layout.crown.height : 460
        title: ""
    }
    SessionUi.BiLine {
        objectName: "approachTitle"
        x: crown.x + Theme.margin + Theme.inset
        width: crown.width - 2 * (Theme.margin + Theme.inset)
        y: crown.y + Math.max(150, crown.height - height - Theme.s5)
        key: "approach.title"
        size: Theme.textLg
        minimumSize: Theme.textMd
        ratio: 0.62
        horizontalAlignment: Text.AlignLeft
        maxLines: 1
        otherMaxLines: 2
    }

    // Hint pill at eye level.
    Rectangle {
        id: pill
        readonly property bool good: screen.hint === "approach.good"
        readonly property real maxW: layout ? layout.body.width : 1225
        anchors.horizontalCenter: map.horizontalCenter
        y: layout ? layout.eyeTop - Theme.s5 : 564
        height: Math.max(168, hintText.height + 2 * Theme.s3)
        // As wide as the longer of the two lines needs (the natural widths, measured apart from the layout).
        TextMetrics { id: m1; font: hintText.firstLine.font; text: hintText.primary }
        TextMetrics { id: m2; font: hintText.secondLine.font; text: hintText.secondary }
        width: Math.min(maxW, Math.max(m1.advanceWidth, m2.advanceWidth) + 12 + 96 + Theme.s3 + 2 * Theme.s6)
        radius: Math.min(height / 2, Theme.radius * 2)
        color: Theme.alpha(good ? Theme.aqua : Theme.amber, 0.12)
        border.width: 3
        border.color: Theme.alpha(good ? Theme.aqua : Theme.amber, 0.7)
        visible: screen.hint.length > 0
        Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
        Icon {
            id: hintIcon
            x: Theme.s6
            anchors.verticalCenter: parent.verticalCenter
            size: 96
            color: pill.good ? Theme.aqua : Theme.amber
            name: screen.hint === "approach.step_back" ? "step_back"
                 : screen.hint === "approach.step_forward" ? "step_forward"
                 : pill.good ? "check" : "arrow"
            // move_left / move_right: the visitor's own side, which is the same side on a mirror
            angle: screen.hint === "approach.move_left" ? 180 : 0
        }
        SessionUi.BiLine {
            id: hintText
            objectName: "approachHint"
            x: hintIcon.x + hintIcon.width + Theme.s3
            width: pill.width - x - Theme.s6
            anchors.verticalCenter: parent.verticalCenter
            key: screen.hint
            size: Theme.textMd
            weight: Theme.semibold
            color: pill.good ? Theme.aqua : Theme.text
            horizontalAlignment: Text.AlignLeft
            maxLines: 1
        }
    }

    Item {  // the ZoneMap draws its own glass panel
        id: map
        readonly property rect r: layout ? layout.body : Qt.rect(56, 460, 1225, 2060)
        x: r.x
        y: pill.y + pill.height + Theme.s5
        width: r.width
        height: Math.min(1500, r.y + r.height - y - sub.height - Theme.s5)
        ZoneMap {
            anchors.fill: parent
            people: Kiosk.people
            zone: screen.zone
            youTrackId: screen.youTrack
            target: ({ "x": 0.5 * (screen.zone.xMin + screen.zone.xMax), "z": 0.5 * (screen.zone.zMin + screen.zone.zMax) })
            extentX: 5.0
            depthMax: 5.2
            hfovDeg: 75
        }
    }

    SessionUi.BiLine {
        id: sub
        objectName: "approachSub"
        x: map.x
        width: map.width
        y: map.y + map.height + Theme.s5
        key: "approach.sub"
        size: Theme.textMd
        weight: Theme.semibold
        color: Theme.textSoft
    }
}
