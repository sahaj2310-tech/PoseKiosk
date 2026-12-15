// PinPad - admin entry (UI_DESIGN 7): the PIN pad for touch and mouse, plus the keyboard (digits, Backspace, Enter,
// Escape). Shows typed digits only as dots. Also runs the PIN change (forced while the factory PIN is in force, or
// asked for from Settings) with a three-step stepper, and the lock-out countdown after too many wrong PINs.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

FocusScope {
    id: root

    property bool wide: false
    readonly property QtObject pin: Admin.pin
    readonly property string stage: pin.stage
    readonly property bool typing: stage === "enter" || stage === "current" || stage === "new" || stage === "confirm"
    readonly property real keyW: wide ? 250 : 300
    readonly property real keyH: wide ? 150 : 176

    signal exitRequested()

    focus: true
    Component.onCompleted: forceActiveFocus()

    Keys.onPressed: (e) => {
        Admin.touch()
        if (e.key >= Qt.Key_0 && e.key <= Qt.Key_9) {
            pin.press(String(e.key - Qt.Key_0)); e.accepted = true
        } else if (e.key === Qt.Key_Backspace) {
            pin.backspace(); e.accepted = true
        } else if (e.key === Qt.Key_Delete) {
            pin.clear(); e.accepted = true
        } else if (e.key === Qt.Key_Return || e.key === Qt.Key_Enter) {
            pin.submit(); e.accepted = true
        } else if (e.key === Qt.Key_Escape) {
            if (pin.changing && pin.voluntary) pin.cancel(); else root.exitRequested()
            e.accepted = true
        }
    }

    readonly property string titleKey: stage === "new" ? "admin.pin.title_new"
                                     : stage === "confirm" ? "admin.pin.title_confirm"
                                     : stage === "current" ? "admin.pin.title_current"
                                     : stage === "locked" ? "admin.pin.title_locked"
                                     : stage === "unavailable" ? "admin.pin.title_unavailable"
                                     : "admin.pin.title"
    readonly property string subKey: stage === "checking" ? "admin.pin.checking"
                                   : stage === "new" ? "admin.pin.sub_new"
                                   : stage === "confirm" ? "admin.pin.sub_confirm"
                                   : stage === "locked" ? "admin.pin.sub_locked"
                                   : stage === "current" ? "admin.pin.sub_current"
                                   : "admin.pin.sub"

    ColumnLayout {
        id: col
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.wide ? Math.max(Adm.pad, (root.height - implicitHeight) / 2) : Math.max(220, (root.height - implicitHeight) * 0.32)
        width: 3 * root.keyW + 2 * Adm.gap
        spacing: Adm.gap

        // emblem
        Item {
            Layout.alignment: Qt.AlignHCenter
            Layout.preferredWidth: 168
            Layout.preferredHeight: 168
            Halo { anchors.fill: parent; radius: width / 2; color: root.stage === "locked" ? Adm.warn : Theme.aqua; strength: 0.5; spread: 40 }
            Rectangle {
                anchors.fill: parent
                radius: width / 2
                color: Theme.alpha(root.stage === "locked" ? Adm.warn : Theme.aqua, 0.10)
                border.width: 3
                border.color: Theme.alpha(root.stage === "locked" ? Adm.warn : Theme.aqua, 0.7)
            }
            AdmIcon {
                anchors.centerIn: parent
                name: root.pin.changing ? "key" : (root.stage === "locked" ? "clock" : "lock")
                size: 96
                weight: 2.8
                color: root.stage === "locked" ? Adm.warn : Theme.aqua
            }
        }
        AdmText {
            role: "title"
            text: Adm.t(root.titleKey)
            horizontalAlignment: Text.AlignHCenter
            Layout.fillWidth: true
        }
        AdmText {
            role: "body"
            text: Adm.t(root.subKey, { "min": root.pin.minLength, "max": root.pin.maxLength })
            color: Theme.textSoft
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }

        // stepper while a PIN is being changed
        Row {
            visible: root.pin.changing
            Layout.alignment: Qt.AlignHCenter
            spacing: Adm.gapSm
            Repeater {
                model: ["admin.pin.step_current", "admin.pin.step_new", "admin.pin.step_confirm"]
                Row {
                    required property string modelData
                    required property int index
                    spacing: 12
                    Rectangle {
                        anchors.verticalCenter: parent.verticalCenter
                        width: 44; height: 44; radius: 22
                        color: index < root.pin.step ? Theme.aqua : "transparent"
                        border.width: 3
                        border.color: index <= root.pin.step ? Theme.aqua : Theme.edge
                        AdmText {
                            anchors.centerIn: parent
                            role: "caption"
                            text: index < root.pin.step ? "" : String(index + 1)
                            color: index === root.pin.step ? Theme.aqua : Theme.muted
                            font.weight: Theme.semibold
                        }
                        AdmIcon { anchors.centerIn: parent; visible: index < root.pin.step; name: "check"; size: 30; weight: 4; color: Theme.ink }
                    }
                    AdmText {
                        anchors.verticalCenter: parent.verticalCenter
                        role: "caption"
                        text: Adm.t(modelData)
                        color: index === root.pin.step ? Theme.text : Theme.muted
                    }
                    Rectangle {
                        visible: index < 2
                        anchors.verticalCenter: parent.verticalCenter
                        width: 48; height: 3; radius: 1.5
                        color: index < root.pin.step ? Theme.aqua : Theme.edge
                    }
                }
            }
        }

        // the dots
        Item {
            id: dots
            Layout.alignment: Qt.AlignHCenter
            Layout.preferredHeight: 96
            Layout.preferredWidth: dotRow.width
            readonly property int slots: Math.min(root.pin.maxLength, Math.max(root.pin.minLength, root.pin.length + (root.typing ? 1 : 0)))
            property real shake: 0
            Row {
                id: dotRow
                anchors.verticalCenter: parent.verticalCenter
                x: dots.shake
                spacing: 30
                Repeater {
                    model: dots.slots
                    Rectangle {
                        required property int index
                        readonly property bool filled: index < root.pin.length
                        anchors.verticalCenter: parent.verticalCenter
                        width: 40; height: 40; radius: 20
                        color: filled ? (root.pin.tone === "error" ? Adm.bad : Theme.text) : "transparent"
                        border.width: filled ? 0 : 4
                        border.color: index === root.pin.length && root.typing ? Theme.aqua : Theme.alpha(Theme.text, 0.35)
                        scale: filled ? 1 : 0.9
                        Behavior on scale { NumberAnimation { duration: Theme.fast; easing.type: Easing.OutBack } }
                        Behavior on color { ColorAnimation { duration: Theme.fast } }
                    }
                }
            }
            AdmSpinner {
                anchors.left: dotRow.right
                anchors.leftMargin: 40
                anchors.verticalCenter: parent.verticalCenter
                visible: root.stage === "checking"
                size: 56
            }
            SequentialAnimation {
                id: shakeAnim
                NumberAnimation { target: dots; property: "shake"; to: -28; duration: 60; easing.type: Easing.OutQuad }
                NumberAnimation { target: dots; property: "shake"; to: 24; duration: 90; easing.type: Easing.InOutQuad }
                NumberAnimation { target: dots; property: "shake"; to: -14; duration: 80; easing.type: Easing.InOutQuad }
                NumberAnimation { target: dots; property: "shake"; to: 0; duration: 90; easing.type: Easing.OutQuad }
            }
            Connections {
                target: root.pin
                function onSerialChanged() { shakeAnim.restart(); Theme.tone("error") }
            }
        }

        // message line
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: msg.implicitHeight > 0 ? Math.max(64, msg.implicitHeight) : 64
            AdmText {
                id: msg
                width: parent.width
                anchors.centerIn: parent
                role: "label"
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                text: root.pin.message.length > 0 ? Adm.t(root.pin.message, root.pin.args) : ""
                color: root.pin.tone === "error" ? Theme.mix(Adm.bad, Theme.text, 0.25)
                     : root.pin.tone === "success" ? Theme.aqua : root.pin.tone === "warn" ? Adm.warn : Theme.textSoft
            }
        }

        // keypad (or the lock-out countdown)
        Item {
            Layout.alignment: Qt.AlignHCenter
            Layout.preferredWidth: 3 * root.keyW + 2 * Adm.gap
            Layout.preferredHeight: 4 * root.keyH + 3 * Adm.gapSm

            Grid {
                id: keys
                anchors.fill: parent
                columns: 3
                columnSpacing: Adm.gap
                rowSpacing: Adm.gapSm
                opacity: root.stage === "locked" ? 0.12 : (root.typing ? 1 : 0.5)
                enabled: root.typing
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }
                Repeater {
                    model: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "back", "0", "ok"]
                    Item {
                        id: key
                        required property string modelData
                        width: root.keyW
                        height: root.keyH
                        readonly property bool digit: modelData !== "back" && modelData !== "ok"
                        readonly property bool okKey: modelData === "ok"
                        readonly property bool ready: root.pin.length >= root.pin.minLength
                        property bool flash: false
                        Rectangle {
                            anchors.fill: parent
                            radius: Adm.radius
                            color: key.okKey ? (key.ready ? Theme.aqua : Theme.alpha(Theme.aqua, 0.10))
                                 : Theme.mix(Theme.glass, Theme.alpha(Theme.text, 0.9), keyTap.pressed || key.flash ? 0.16 : (keyHover.hovered ? 0.08 : 0.03))
                            border.width: Adm.hairline
                            border.color: key.okKey ? Theme.alpha(Theme.aqua, 0.8) : Theme.alpha(Theme.text, keyHover.hovered ? 0.25 : 0.10)
                            Behavior on color { ColorAnimation { duration: Theme.fast } }
                            scale: keyTap.pressed ? 0.96 : 1
                            Behavior on scale { NumberAnimation { duration: Theme.fast } }
                        }
                        AdmText {
                            visible: key.digit
                            anchors.centerIn: parent
                            role: "hero"
                            font.pixelSize: root.wide ? 84 : 96
                            font.weight: Theme.semibold
                            tabular: true
                            text: key.modelData
                        }
                        AdmIcon {
                            visible: key.modelData === "back"
                            anchors.centerIn: parent
                            name: "backspace"
                            size: 76
                            weight: 3
                            color: Theme.textSoft
                        }
                        // the OK key says what it does (an arrow alone reads as "next digit")
                        // (inside AdmText `key` is its catalogue-key property: the delegate is reached as `parent`)
                        AdmText {
                            visible: parent.okKey
                            anchors.centerIn: parent
                            width: parent.width - 16
                            horizontalAlignment: Text.AlignHCenter
                            role: "heading"
                            fontSizeMode: Text.HorizontalFit
                            minimumPixelSize: Adm.label
                            text: Adm.t("admin.pin.ok")
                            color: parent.ready ? Theme.ink : Theme.aqua
                        }
                        Accessible.role: Accessible.Button
                        Accessible.name: key.okKey ? Adm.t("admin.pin.ok") : key.modelData === "back" ? Adm.t("admin.pin.backspace") : key.modelData
                        HoverHandler { id: keyHover; cursorShape: Qt.PointingHandCursor }
                        TapHandler {
                            id: keyTap
                            onTapped: {
                                Admin.touch()
                                Theme.tone("tick")
                                if (key.digit) root.pin.press(key.modelData)
                                else if (key.okKey) root.pin.submit()
                                else root.pin.backspace()
                            }
                            onLongPressed: if (key.modelData === "back") root.pin.clear()
                        }
                    }
                }
            }
            // countdown over the dimmed keypad
            Column {
                anchors.centerIn: parent
                visible: root.stage === "locked"
                spacing: Adm.gapSm
                AdmText {
                    anchors.horizontalCenter: parent.horizontalCenter
                    role: "hero"
                    tabular: true
                    text: Adm.clock(root.pin.lockedSeconds)
                    color: Adm.warn
                }
                AdmText {
                    anchors.horizontalCenter: parent.horizontalCenter
                    role: "body"
                    key: "admin.pin.locked_note"
                    color: Theme.textSoft
                }
            }
        }

        RowLayout {
            Layout.alignment: Qt.AlignHCenter
            Layout.topMargin: Adm.gapSm
            spacing: Adm.gap
            AdmButton {
                visible: root.pin.changing && root.pin.voluntary
                key: "admin.common.cancel"
                kind: "ghost"
                icon: "close"
                onClicked: root.pin.cancel()
            }
            AdmButton {
                visible: !(root.pin.changing && root.pin.voluntary)
                key: "admin.pin.back_to_visitors"
                kind: "quiet"
                icon: "exit"
                onClicked: root.exitRequested()
            }
        }
    }
}
