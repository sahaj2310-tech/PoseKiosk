// PillButton - full-round button. kind: "solid" (accent gradient fill, dark label), "glass" (glass washed with the
// accent gradient, accent edge) or "ghost" (outline only). Selectable by tap / click and, unless dwellEnabled is false, by HandCursor dwell (the
// outline fills clockwise like a DwellTile). Emits clicked() either way.
import QtQuick

Item {
    id: root

    property string text: ""
    property string icon: ""
    property color accent: Theme.aqua
    property string kind: "glass"
    property bool dwellEnabled: true
    property real textSize: Theme.textSm
    property alias dwellMs: area.dwellMs
    readonly property alias hovered: area.hovered
    readonly property alias progress: area.progress

    signal clicked()

    implicitHeight: Theme.pillHeight
    implicitWidth: text.length > 0 ? row.implicitWidth + 2 * Math.round(height * 0.42) : height
    opacity: enabled ? 1 : 0.42

    readonly property bool _solid: kind === "solid"
    property real _lift: area.hovered ? 1 : 0
    Behavior on _lift { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    Item {
        id: body
        anchors.fill: parent
        scale: 1 + 0.03 * root._lift - 0.04 * (area.pressed ? 1 : 0)
        Behavior on scale { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

        Halo {
            anchors.fill: parent
            radius: height / 2
            color: root.accent
            strength: root._solid ? 0.55 + 0.45 * root._lift : root._lift * 0.8
            spread: 28
        }
        // Friendly gradient fill: solid = the accent running into its partner (cyan -> violet, pink -> tangerine ...),
        // glass = violet glass washed with the same two colours, ghost = an outline that warms up on hover.
        Rectangle {
            id: fill
            anchors.fill: parent
            radius: height / 2
            readonly property color _end: Theme.accentEnd(root.accent)
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop {
                    position: 0.0
                    color: root._solid ? Theme.mix(root.accent, Theme.text, 0.12 * root._lift)
                         : root.kind === "ghost" ? Theme.alpha(root.accent, 0.05 + 0.07 * root._lift)
                         : Theme.mix(Theme.glass, Theme.alpha(root.accent, 0.9), 0.20 + 0.10 * root._lift)
                }
                GradientStop {
                    position: 1.0
                    color: root._solid ? Theme.mix(fill._end, Theme.text, 0.12 * root._lift)
                         : root.kind === "ghost" ? Theme.alpha(root.accent, 0.02 + 0.05 * root._lift)
                         : Theme.mix(Theme.glass, Theme.alpha(fill._end, 0.9), 0.14 + 0.10 * root._lift)
                }
            }
            border.width: root._solid ? 0 : Theme.hairline + root._lift
            border.color: root.kind === "ghost" ? Theme.mix(Theme.edge, root.accent, 0.45 + 0.5 * root._lift)
                        : Theme.mix(Theme.edge, root.accent, 0.45 + 0.45 * root._lift)
        }
        // A soft gloss on the upper half (off in high contrast with the rest of the sheen).
        Rectangle {
            visible: root.kind !== "ghost" && Theme.sheen.a > 0
            anchors.fill: parent
            anchors.margins: Theme.hairline + 1
            radius: height / 2
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.alpha(Theme.text, root._solid ? 0.26 : 0.10) }
                GradientStop { position: 0.55; color: "transparent" }
            }
        }
        ProgressOutline {
            anchors.fill: parent
            radius: height / 2
            progress: area.progress
            color: root._solid ? Theme.text : root.accent
            lineWidth: 7
        }

        Row {
            id: row
            anchors.centerIn: parent
            spacing: Theme.s3
            Icon {
                visible: root.icon.length > 0
                anchors.verticalCenter: parent.verticalCenter
                size: root.textSize * 1.15
                name: root.icon
                color: root._solid ? Theme.ink : root.accent
                weight: 3
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: root.text
                visible: text.length > 0
                color: root._solid ? Theme.ink : Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: root.textSize
                font.weight: Theme.semibold
            }
        }
    }

    DwellArea {
        id: area
        anchors.fill: parent
        enabled: root.enabled
        cursors: root.dwellEnabled ? null : []
        onChosen: root.clicked()
    }
}
