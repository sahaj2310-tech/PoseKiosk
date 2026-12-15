// PlayerBadge - P1 aqua / P2 coral pill: a filled slot disc ("P1") and the session nickname. `active` adds the
// luminous edge (the player is engaged / owns the cursor); inactive badges are quiet outlines. A badge that would be
// wider than `maxWidth` with its nickname shows the slot disc alone (two badges beside a title on the tower crown);
// the nickname is never cut short.
import QtQuick

Item {
    id: root

    /** 0 = P1, 1 = P2. */
    property int slot: 0
    property string nickname: ""
    property bool active: true
    property real textSize: Theme.textMd
    /** Widest the badge may be; the nickname is left out when it does not fit (default: no limit). */
    property real maxWidth: Infinity
    readonly property color color: Theme.playerColor(slot)
    /** True while the nickname is left out for want of room. */
    readonly property bool compact: nickname.length > 0
                                    && disc.width + name.implicitWidth + Theme.s3 + Theme.s5 + (height - disc.height) > maxWidth

    implicitHeight: Math.round(textSize * 1.9)
    implicitWidth: disc.width + (name.visible ? name.implicitWidth + Theme.s3 + Theme.s5 : 0) + (height - disc.height)

    property real _on: active ? 1 : 0
    Behavior on _on { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    Halo {
        anchors.fill: parent
        radius: height / 2
        color: root.color
        strength: 0.75 * root._on
        spread: 30
    }
    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: Theme.mix(Theme.glass, Theme.alpha(root.color, 0.9), 0.06 + 0.08 * root._on)
        border.width: Theme.hairline + root._on
        border.color: Theme.mix(Theme.glassEdge, root.color, 0.35 + 0.55 * root._on)
    }
    Rectangle {
        id: disc
        x: (root.height - height) / 2
        anchors.verticalCenter: parent.verticalCenter
        height: root.height - 24
        width: Math.max(height, slotText.implicitWidth + Theme.s4)
        radius: height / 2
        color: Theme.mix(Theme.alpha(root.color, 0.35), root.color, root._on)
        Text {
            id: slotText
            anchors.centerIn: parent
            text: Theme.tr("player.short").arg(root.slot + 1)
            color: Theme.ink
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: root.textSize * 0.78
        }
    }
    Text {
        id: name
        visible: root.nickname.length > 0 && !root.compact
        anchors.left: disc.right
        anchors.leftMargin: Theme.s3
        anchors.right: parent.right
        anchors.rightMargin: Theme.s5
        anchors.verticalCenter: parent.verticalCenter
        text: root.nickname
        color: Theme.text
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: root.textSize
        elide: Text.ElideRight
    }
}
