// VisibilityHint - the calm "잘 안 보여요" card that replaces the score whenever the engine says it cannot see well
// enough, with one concrete instruction (reasonKey is an i18n key such as "visibility.step_back"; `text` overrides
// it with a ready phrase, e.g. I18n.cue(runner.cueKey, {element, distance})). The glyph is chosen from the key or
// the text's cue key (step back / come closer / turn / eye-off) unless `icon` is set. Fades and settles in when
// shown; the glyph breathes slowly so the card reads as waiting, not as an error.
//
// compact: a pill (glyph + one instruction line, Theme.pillHeight tall) for a place beside the picture instead of a
// card; its implicitWidth follows the text, up to the width it is given.
import QtQuick

Item {
    id: root

    /** i18n key of the instruction; empty shows only the title. */
    property string reasonKey: ""
    /** A ready instruction phrase; replaces Theme.tr(reasonKey) when not empty. */
    property string text: ""
    /** Explicit icon name; empty = derived from reasonKey. */
    property string icon: ""
    property string titleKey: "visibility.title"
    property color accent: Theme.violet
    /** A pill instead of the card. */
    property bool compact: false

    readonly property string instruction: text.length > 0 ? text : (reasonKey.length > 0 ? Theme.tr(reasonKey) : "")
    readonly property string glyph: icon.length > 0 ? icon
        : /back|far|away/.test(reasonKey) ? "step_back"
        : /closer|forward|near/.test(reasonKey) ? "step_forward"
        : /turn|face|facing|side/.test(reasonKey) ? "turn"
        : /hand/.test(reasonKey) ? "hand_raised"
        : "eye_off"

    implicitWidth: compact ? pill.implicitWidth : 1100
    implicitHeight: compact ? Theme.pillHeight : 420

    opacity: visible ? 1 : 0
    scale: visible ? 1 : 0.96
    Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    Behavior on scale { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

    // ------------------------------------------------------------------------------------------------- card
    Panel {
        id: card
        visible: !root.compact
        anchors.fill: parent
        accent: root.accent
        accentStrength: 0.45
        padding: Theme.pad + Theme.s2

        Item {
            anchors.fill: parent

            Rectangle {
                id: medallion
                width: Math.min(220, parent.height * 0.9)
                height: width
                radius: width / 2
                anchors.verticalCenter: parent.verticalCenter
                color: Theme.alpha(root.accent, 0.12)
                border.width: 3
                border.color: Theme.alpha(root.accent, 0.5)
                Icon {
                    anchors.centerIn: parent
                    size: parent.width * 0.56
                    name: root.glyph
                    color: root.accent
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite
                        running: root.visible && !root.compact
                        NumberAnimation { from: 1.0; to: 0.55; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 0.55; to: 1.0; duration: Theme.breatheMs / 2; easing.type: Easing.InOutSine }
                    }
                }
            }

            Column {
                anchors.left: medallion.right
                anchors.leftMargin: Theme.s5
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                spacing: Theme.s2

                Text {
                    width: parent.width
                    text: Theme.tr(root.titleKey)
                    color: Theme.text
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textLg
                    font.letterSpacing: Theme.tracking(Theme.textLg)
                    renderType: Text.CurveRendering
                    wrapMode: Text.WordWrap
                    maximumLineCount: 2
                    lineHeight: Theme.leadingTight
                }
                Text {
                    width: parent.width
                    visible: root.instruction.length > 0
                    text: root.instruction
                    color: Theme.textSoft
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.weight: Theme.semibold
                    font.pixelSize: Theme.textMd
                    wrapMode: Text.WordWrap
                    maximumLineCount: 2
                    elide: Text.ElideRight
                    lineHeight: Theme.leadingBody
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------- pill
    Item {
        id: pill
        visible: root.compact
        anchors.fill: parent
        readonly property real _iconBox: height - 2 * Theme.s2
        implicitWidth: _iconBox + Theme.s3 + pillText.implicitWidth + Theme.s5 + Theme.s2
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.mix(Theme.glassTop, Theme.alpha(root.accent, 1), 0.06) }
                GradientStop { position: 1.0; color: Theme.glassBottom }
            }
            border.width: Theme.hairline
            border.color: Theme.mix(Theme.edge, root.accent, 0.5)
        }
        Rectangle {
            id: badge
            x: Theme.s2
            anchors.verticalCenter: parent.verticalCenter
            width: pill._iconBox
            height: width
            radius: width / 2
            color: Theme.alpha(root.accent, 0.16)
            border.width: Theme.hairline
            border.color: Theme.alpha(root.accent, 0.6)
            Icon {
                anchors.centerIn: parent
                size: parent.width * 0.6
                name: root.glyph
                color: root.accent
            }
        }
        Text {
            id: pillText
            anchors.left: badge.right
            anchors.leftMargin: Theme.s3
            anchors.right: parent.right
            anchors.rightMargin: Theme.s5
            anchors.verticalCenter: parent.verticalCenter
            text: root.instruction.length > 0 ? root.instruction : Theme.tr(root.titleKey)
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textMd
            font.letterSpacing: Theme.tracking(Theme.textMd)
            elide: Text.ElideRight
            maximumLineCount: 1
        }
    }
}
