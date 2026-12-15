// Plinth - zone D chrome: brand (press and hold for admin), the privacy mark and the language switch. Never
// critical information (shin height on the totem).
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property QtObject layout: null
    readonly property rect area: layout ? layout.plinth : Qt.rect(0, 3320, 1337, 520)

    x: area.x
    y: area.y
    width: area.width
    height: area.height

    // hairline separating the plinth from the content above
    Rectangle {
        x: Theme.margin
        width: parent.width - 2 * Theme.margin
        y: Theme.s5
        height: Theme.hairline
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.5; color: Theme.line }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }

    Column {
        id: col
        anchors.horizontalCenter: parent.horizontalCenter
        // generous air on the tower, compressed on shorter re-flowed surfaces so nothing leaves the screen
        y: Math.max(Theme.s5 + Theme.s2, Math.min(Theme.s7, root.height - col.implicitHeight - Theme.s4))
        spacing: root.height < 420 ? Theme.s3 : Theme.s5

        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s4
            Icon {
                anchors.verticalCenter: parent.verticalCenter
                name: "eye_off"
                size: 64
                color: Theme.muted
            }
            Label {
                anchors.verticalCenter: parent.verticalCenter
                key: "app.privacy_mark"
                color: Theme.muted
                weight: Theme.semibold
            }
        }

        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.s6
            Wordmark {
                anchors.verticalCenter: parent.verticalCenter
                size: Theme.textSm
                color: Theme.alpha(Theme.text, 0.72)
                onAdminRequested: Kiosk.go("admin")
            }
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: Theme.hairline
                height: 56
                color: Theme.line
                visible: langPill.visible
            }
            // Language switch (tap / click only: no hand cursor reaches the plinth). The menu has its own language
            // tile, so the pill steps aside there.
            Item {
                id: langPill
                visible: Kiosk.mode !== "menu"
                anchors.verticalCenter: parent.verticalCenter
                width: lang.implicitWidth + Theme.s5 * 2
                height: 96
                Rectangle {
                    anchors.fill: parent
                    radius: height / 2
                    color: tap.pressed ? Theme.alpha(Theme.aqua, 0.18) : "transparent"
                    // An edge that carries meaning (something to press), not a decorative hairline.
                    border.width: Theme.hairline + 1
                    border.color: Theme.edge
                }
                Label {
                    id: lang
                    anchors.centerIn: parent
                    key: "app.other_language_name"
                    color: Theme.textSoft
                    weight: Theme.semibold
                }
                TapHandler {
                    id: tap
                    onTapped: Kiosk.choose("language")
                }
            }
        }
    }
}
