// DwellTile - a large selectable glass tile (min 520 x 360, 80 gaps between tiles).
//
// Hovering it with a HandCursor (position-based, see DwellArea) lifts it and draws its border ring clockwise; after
// `dwellMs` (1.2 s) it emits chosen() with a select tone and a single expanding pulse. Touch and mouse taps select
// immediately. Wide tiles (>= 900) lay out icon + text side by side, narrow tiles stack them.
import QtQuick

Item {
    id: tile

    property string title: ""
    property string subtitle: ""
    /** Icon name (see Icon.qml). */
    property string icon: ""
    property color accent: Theme.aqua
    /** The far end of the tile's gradient (Theme.accentEnd: cyan -> violet, pink -> tangerine ...). */
    property color accentEnd: Theme.accentEnd(accent)
    /** Optional short note shown as a pill in the top-right corner (e.g. "친구를 불러요"). */
    property string badge: ""

    property alias dwellMs: area.dwellMs
    property alias cursors: area.cursors
    property alias selectTone: area.selectTone
    property alias hoverTone: area.hoverTone
    readonly property alias progress: area.progress
    readonly property alias hovered: area.hovered
    readonly property alias hoverSlot: area.hoverSlot
    readonly property alias chosenSlot: area.chosenSlot
    readonly property bool compact: width < 900
    /** Short tiles (re-flowed portrait screens) use tighter margins and the medium title size. */
    readonly property bool short: height < 340

    signal chosen()

    implicitWidth: 1100
    implicitHeight: 400
    opacity: enabled ? 1 : 0.42
    Behavior on opacity { NumberAnimation { duration: Theme.normal } }

    readonly property real lift: area.hovered ? 1 : 0
    property real _lift: lift
    Behavior on _lift { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    Item {
        id: card
        anchors.fill: parent
        scale: 1 + 0.018 * tile._lift - 0.02 * (area.pressed ? 1 : 0)
        Behavior on scale { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

        Halo {
            anchors.fill: parent
            radius: Theme.radius
            color: tile.accent
            strength: tile._lift * 0.9 + area.progress * 0.6
            spread: 40
        }

        Rectangle {
            id: face
            anchors.fill: parent
            radius: Theme.radius
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.mix(Theme.glassTop, Theme.alpha(tile.accent, 0.95), 0.06 + 0.07 * tile._lift) }
                GradientStop { position: 1.0; color: Theme.mix(Theme.glassBottom, Theme.alpha(tile.accentEnd, 0.95), 0.05) }
            }
            border.width: Theme.hairline + tile._lift
            border.color: Theme.mix(Theme.edge, tile.accent, 0.30 + 0.45 * tile._lift)
        }
        // The tile's friendly gradient: its accent washing in from the icon side, its partner colour from the far end.
        Rectangle {
            anchors.fill: parent
            anchors.margins: Theme.hairline
            radius: Theme.radius - Theme.hairline
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: Theme.alpha(tile.accent, 0.26 + 0.08 * tile._lift) }
                GradientStop { position: 0.5; color: Theme.alpha(tile.accent, 0.04) }
                GradientStop { position: 1.0; color: Theme.alpha(tile.accentEnd, 0.16 + 0.06 * tile._lift) }
            }
        }
        // Light falling on the top of the glass.
        Rectangle {
            visible: Theme.sheen.a > 0
            anchors.fill: parent
            anchors.margins: Theme.hairline
            radius: Theme.radius - Theme.hairline
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.alpha(Theme.text, 0.07) }
                GradientStop { position: 0.4; color: "transparent" }
            }
        }
        // Sheen along the top edge.
        Rectangle {
            x: Theme.radius
            width: parent.width - 2 * Theme.radius
            y: Theme.hairline
            height: Theme.hairline
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: "transparent" }
                GradientStop { position: 0.5; color: Theme.sheen }
                GradientStop { position: 1.0; color: "transparent" }
            }
        }

        ProgressOutline {
            anchors.fill: parent
            progress: area.progress
            radius: Theme.radius
            color: tile.accent
            lineWidth: 10
        }

        // Selection flash.
        Rectangle {
            id: flash
            anchors.fill: parent
            radius: Theme.radius
            color: tile.accent
            opacity: 0
        }
        Rectangle {
            id: pulse
            anchors.fill: parent
            radius: Theme.radius
            color: "transparent"
            border.width: 8
            border.color: tile.accent
            opacity: 0
        }
        ParallelAnimation {
            id: chooseAnim
            NumberAnimation { target: flash; property: "opacity"; from: 0.28; to: 0; duration: Theme.slow * 2; easing.type: Easing.OutQuad }
            NumberAnimation { target: pulse; property: "opacity"; from: 0.9; to: 0; duration: Theme.slow * 2; easing.type: Easing.OutQuad }
            NumberAnimation { target: pulse; property: "scale"; from: 1.0; to: 1.12; duration: Theme.slow * 2; easing.type: Easing.OutCubic }
        }

        // ------------------------------------------------------------------------------------------- content
        Item {
            id: content
            anchors.fill: parent
            anchors.margins: tile.compact ? Theme.s5 : (tile.short ? Theme.s4 : Theme.pad + Theme.s3)

            Rectangle {
                id: medallion
                width: tile.compact ? Math.min(150, content.height * 0.42) : Math.min(212, content.height * 0.86)
                height: width
                radius: width / 2
                anchors.left: parent.left
                // one y binding (anchors switched at run time kept the old anchor: text left the tile)
                y: tile.compact ? 0 : (parent.height - height) / 2
                // a glossy gradient coin (accent -> partner) with the glyph cut in ink
                gradient: Gradient {
                    GradientStop { position: 0.0; color: Theme.mix(tile.accent, Theme.text, 0.10 + 0.12 * tile._lift) }
                    GradientStop { position: 1.0; color: Theme.mix(tile.accentEnd, Theme.text, 0.06 * tile._lift) }
                }
                border.width: 3
                border.color: Theme.alpha(Theme.text, 0.30 + 0.3 * tile._lift)
                visible: tile.icon.length > 0
                Halo {
                    anchors.fill: parent
                    radius: parent.radius
                    color: tile.accent
                    strength: 0.55 + 0.45 * tile._lift
                    spread: 26
                }
                Icon {
                    anchors.centerIn: parent
                    size: parent.width * 0.56
                    name: tile.icon
                    color: Theme.ink
                    weight: 2.8
                }
            }

            Column {
                id: texts
                spacing: tile.compact || tile.short ? Theme.s1 : Theme.s3
                x: tile.compact || !medallion.visible ? 0 : medallion.width + Theme.s6 - Theme.s2
                width: parent.width - x
                // centred, but never under the badge pill in the top-right corner (a long English title ran into it)
                readonly property real belowBadge: badgePill.visible ? badgePill.y + badgePill.height - content.y + Theme.s1 : 0
                y: tile.compact ? parent.height - height : Math.max((parent.height - height) / 2, belowBadge)

                Text {
                    width: parent.width
                    text: tile.title
                    color: Theme.text
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: tile.compact || tile.short ? Theme.textMd : Theme.textLg
                    font.weight: Theme.black
                    font.letterSpacing: Theme.tracking(tile.compact || tile.short ? Theme.textMd : Theme.textLg)
                    renderType: Text.CurveRendering
                    elide: Text.ElideRight
                    fontSizeMode: Text.HorizontalFit
                    minimumPixelSize: tile.compact || tile.short ? Theme.textSm : Theme.textMd
                }
                Text {
                    width: parent.width
                    visible: text.length > 0
                    text: tile.subtitle
                    color: Theme.muted
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: Theme.textSm
                    font.weight: Theme.regular
                    wrapMode: Text.WordWrap
                    maximumLineCount: tile.compact || tile.short ? 1 : 2
                    elide: Text.ElideRight
                    lineHeight: 1.08
                }
            }
        }

        // Badge pill.
        Rectangle {
            id: badgePill
            visible: tile.badge.length > 0
            anchors.top: parent.top
            anchors.right: parent.right
            anchors.margins: Theme.s4
            height: badgeText.implicitHeight + Theme.s2
            width: badgeText.implicitWidth + Theme.s5
            radius: height / 2
            color: Theme.alpha(Theme.amber, 0.16)
            border.width: Theme.hairline
            border.color: Theme.alpha(Theme.amber, 0.6)
            Text {
                id: badgeText
                anchors.centerIn: parent
                text: tile.badge
                color: Theme.amber
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: Theme.textSm
                font.weight: Theme.semibold
            }
        }
    }

    DwellArea {
        id: area
        anchors.fill: parent
        enabled: tile.enabled
        onChosen: {
            chooseAnim.restart()
            tile.chosen()
        }
    }
}
