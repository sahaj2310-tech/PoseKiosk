// AdmButton - a button for mouse, keyboard and touch. kind: primary (aqua fill) | secondary (glass, accent edge) |
// ghost (outline) | quiet (text only) | danger (red edge, for destructive actions). `holdMs` > 0 asks for a press and
// hold (a bar fills; release early to cancel) - used to confirm deletions. Tab focus, Enter / Space activate.
import QtQuick
import Posekiosk

Item {
    id: root

    property string text: ""
    property string key: ""
    property var args: undefined
    property string icon: ""
    property string kind: "secondary"
    property bool compact: false
    property bool busy: false
    property color accent: kind === "danger" ? Adm.bad : Theme.aqua
    property int holdMs: 0
    property real textSize: compact ? Adm.caption + 2 : Adm.body
    readonly property bool hovered: hover.hovered
    readonly property string label: text.length > 0 ? text : (key.length > 0 ? Adm.t(key, args) : "")

    signal clicked()

    implicitHeight: compact ? Adm.controlSm : Adm.control
    implicitWidth: Math.max(implicitHeight, row.implicitWidth + 2 * Math.round(implicitHeight * (label.length ? 0.40 : 0.25)))
    opacity: enabled ? 1 : 0.38
    activeFocusOnTab: enabled
    Accessible.role: Accessible.Button
    Accessible.name: label

    readonly property bool _solid: kind === "primary"
    property real _hold: 0
    property real _lift: hover.hovered || root.activeFocus ? 1 : 0
    Behavior on _lift { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    function activate() {
        if (!enabled || busy)
            return
        Theme.tone("select")
        clicked()
    }

    // Enter / Space activate; a hold-to-confirm button wants the key held for holdMs too (release early cancels).
    function _isActivationKey(k) { return k === Qt.Key_Return || k === Qt.Key_Enter || k === Qt.Key_Space }
    Keys.onPressed: (event) => {
        if (!root._isActivationKey(event.key))
            return
        event.accepted = true
        if (root.holdMs <= 0) {
            if (!event.isAutoRepeat)
                root.activate()
        } else if (!event.isAutoRepeat && root.enabled && !root.busy) {
            holdAnim.restart()
        }
    }
    Keys.onReleased: (event) => {
        if (!root._isActivationKey(event.key) || event.isAutoRepeat)
            return
        event.accepted = true
        if (root.holdMs > 0) {
            holdAnim.stop()
            root._hold = 0
        }
    }

    Item {
        id: body
        anchors.fill: parent
        scale: tap.pressed ? 0.97 : 1
        Behavior on scale { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

        Rectangle {
            id: bg
            anchors.fill: parent
            radius: height / 2
            color: root._solid ? Theme.mix(root.accent, Theme.text, 0.10 * root._lift)
                 : root.kind === "quiet" ? Theme.alpha(Theme.text, 0.05 * root._lift)
                 : root.kind === "ghost" ? Theme.alpha(root.accent, 0.04 + 0.06 * root._lift)
                 : root.kind === "danger" ? Theme.alpha(root.accent, 0.10 + 0.08 * root._lift)
                 : Theme.mix(Theme.glass, Theme.alpha(root.accent, 0.9), 0.07 + 0.08 * root._lift)
            border.width: root._solid || root.kind === "quiet" ? 0 : Adm.hairline + root._lift
            border.color: root.kind === "ghost" ? Theme.alpha(root.accent, 0.45 + 0.4 * root._lift)
                        : root.kind === "danger" ? Theme.alpha(root.accent, 0.55 + 0.35 * root._lift)
                        : Theme.mix(Theme.edge, root.accent, 0.30 + 0.5 * root._lift)
        }
        // hold-to-confirm fill
        Rectangle {
            visible: root.holdMs > 0 && root._hold > 0
            x: 0
            width: parent.width * root._hold
            height: parent.height
            radius: height / 2
            color: Theme.alpha(root.accent, 0.35)
        }
        // keyboard focus ring
        Rectangle {
            anchors.fill: parent
            anchors.margins: -8
            radius: height / 2
            color: "transparent"
            border.width: 3
            border.color: Theme.alpha(Theme.aqua, 0.8)
            visible: root.activeFocus
        }

        Row {
            id: row
            anchors.centerIn: parent
            spacing: Adm.gapSm
            opacity: root.busy ? 0 : 1
            AdmIcon {
                visible: root.icon.length > 0
                anchors.verticalCenter: parent.verticalCenter
                size: root.textSize * 1.25
                name: root.icon
                weight: 3
                filled: root.icon === "record" || root.icon === "play"
                color: root._solid ? Theme.ink : root.kind === "quiet" ? Theme.textSoft : root.accent
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                visible: text.length > 0
                text: root.label
                color: root._solid ? Theme.ink : root.kind === "danger" ? Theme.mix(Theme.text, root.accent, 0.25) : Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: root.textSize
                font.weight: Theme.semibold
            }
        }
        AdmSpinner {
            anchors.centerIn: parent
            visible: root.busy
            size: root.height * 0.5
            color: root._solid ? Theme.ink : root.accent
        }
    }

    NumberAnimation {
        id: holdAnim
        target: root
        property: "_hold"
        from: 0
        to: 1
        duration: Math.max(1, root.holdMs)
        onFinished: {
            if (root._hold >= 0.999) {
                root._hold = 0
                root.activate()
            }
        }
    }

    HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor; enabled: root.enabled }
    TapHandler {
        id: tap
        enabled: root.enabled && !root.busy
        gesturePolicy: TapHandler.ReleaseWithinBounds
        onPressedChanged: {
            if (root.holdMs <= 0)
                return
            if (pressed) {
                holdAnim.restart()
            } else {
                holdAnim.stop()
                root._hold = 0
            }
        }
        onTapped: {
            if (root.holdMs <= 0)
                root.activate()
        }
    }
}
