// BeatStrip - the sequence of key poses as cards with little mannequins, the moves between them as arrows with their
// seconds, holds as badges, and the add buttons at the end. Scrolls sideways when it outgrows the width. Tap a card
// (or the arrow leading to it) to edit that pose; the pose being previewed glows violet.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "studio.js" as S
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property real cardW: 224
    readonly property real cardH: height
    readonly property real gapW: 104

    /** "From a photo": the screen opens the photo sheet. */
    signal photoRequested()

    function secs(v) { return (+v).toFixed(1).replace(/\.0$/, "") }

    Flickable {
        id: flick
        anchors.fill: parent
        contentWidth: row.width + 20
        contentHeight: height
        flickableDirection: Flickable.HorizontalFlick
        boundsBehavior: Flickable.StopAtBounds
        clip: true

        Row {
            id: row
            height: parent.height
            spacing: 0

            Repeater {
                model: Studio.beatCount
                Row {
                    id: slot
                    required property int index
                    readonly property var beat: Studio.beats[index] || ({})
                    readonly property bool selected: index === Studio.selectedBeat
                    readonly property bool playingHere: Studio.playing && Studio.playBeat === index
                    height: root.cardH
                    spacing: 0

                    // The move into this pose: an arrow with its seconds (tap selects this pose).
                    Item {
                        visible: slot.index > 0
                        width: visible ? root.gapW : 0
                        height: parent.height
                        Rectangle {
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.verticalCenterOffset: -24
                            x: 12
                            width: parent.width - 30
                            height: 5
                            radius: 2.5
                            color: slot.playingHere && Studio.playProgress < 1 ? Theme.violet : Theme.alpha(Theme.muted, 0.5)
                        }
                        SIcon {
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.verticalCenterOffset: -24
                            x: parent.width - 46
                            name: "chevron_right"
                            size: 36
                            weight: 4
                            color: Theme.alpha(Theme.muted, 0.85)
                        }
                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.verticalCenterOffset: 26
                            text: (I18n.revision, I18n.t("studio.strip.seconds", { "n": slot.beat.moveS !== undefined ? root.secs(slot.beat.moveS) : 0 }))
                            color: slot.selected ? Theme.text : Theme.textSoft
                            textFormat: Text.PlainText
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.caption
                            font.weight: Theme.semibold
                            font.features: Theme.tabular
                        }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: Studio.selectBeat(slot.index) }
                    }

                    // The card.
                    Item {
                        id: card
                        width: root.cardW
                        height: parent.height
                        Halo {
                            anchors.fill: frame
                            radius: frame.radius
                            color: slot.playingHere ? Theme.violet : Theme.aqua
                            strength: slot.selected || slot.playingHere ? 0.85 : 0
                            spread: 24
                        }
                        Rectangle {
                            id: frame
                            anchors.fill: parent
                            anchors.margins: 4
                            radius: 34
                            gradient: Gradient {
                                GradientStop { position: 0.0; color: Theme.alpha(Theme.panel, slot.selected ? 0.96 : 0.78) }
                                GradientStop { position: 1.0; color: slot.selected ? Theme.mix(Theme.panel, Theme.aqua, 0.10) : Theme.alpha(Theme.ink, 0.6) }
                            }
                            border.width: slot.selected ? 4 : Theme.hairline
                            border.color: slot.playingHere ? Theme.violet : (slot.selected ? Theme.aqua : (cardArea.containsMouse ? Theme.alpha(Theme.aqua, 0.5) : Theme.glassEdge))
                            Behavior on border.color { ColorAnimation { duration: Theme.fast } }
                        }
                        MannequinItem {
                            id: thumb
                            x: 10
                            y: 10
                            width: card.width - 20
                            height: card.height - 128
                            drawStyle: "thumbnail"
                            mirrored: true
                            showFloor: true
                            accent: slot.selected ? Theme.aqua : Theme.mix(Theme.aqua, Theme.muted, 0.5)
                            zoom: 0.95
                            pitch: 6
                            readonly property int rev: Studio.beatPoseRevs[slot.index] !== undefined ? Studio.beatPoseRevs[slot.index] : -1
                            function load() {
                                const bytes = Studio.beatPose(slot.index)
                                if (bytes.byteLength > 0)
                                    setQuaternions(bytes)
                            }
                            onRevChanged: load()
                            Component.onCompleted: load()
                        }
                        // Hold badge.
                        Rectangle {
                            visible: slot.beat.holdS > 0
                            anchors.right: parent.right
                            anchors.rightMargin: 14
                            y: 16
                            width: holdRow.implicitWidth + 24
                            height: 54
                            radius: 27
                            color: Theme.alpha(Theme.ink, 0.78)
                            border.width: Theme.hairline
                            border.color: Theme.alpha(Theme.violet, 0.8)
                            Row {
                                id: holdRow
                                anchors.centerIn: parent
                                spacing: 6
                                SIcon { anchors.verticalCenter: parent.verticalCenter; name: "pause"; size: 28; weight: 5; color: Theme.violet }
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: (I18n.revision, I18n.t("studio.strip.seconds", { "n": slot.beat.holdS !== undefined ? root.secs(slot.beat.holdS) : 0 }))
                                    color: Theme.text
                                    textFormat: Text.PlainText
                                    font.family: Theme.fontFamily
                                    font.pixelSize: A.Adm.caption
                                    font.weight: Theme.semibold
                                    font.features: Theme.tabular
                                }
                            }
                        }
                        SIcon {
                            visible: slot.beat.returns === true
                            x: 16
                            y: 18
                            name: "return"
                            size: 40
                            color: Theme.muted
                        }
                        // The beat's name: two lines at full size; a longer name ("Wide stance, hands on hips again" on
                        // a narrow card) gets smaller, down to 34, and takes a third line before anything is cut.
                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.bottom: parent.bottom
                            anchors.bottomMargin: 12
                            width: parent.width - 24
                            height: 114
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                            text: (I18n.revision, S.beatName(slot.beat, I18n.language, I18n.t))
                            color: slot.selected ? Theme.text : Theme.textSoft
                            textFormat: Text.PlainText
                            wrapMode: Text.WordWrap
                            maximumLineCount: 3
                            fontSizeMode: Text.Fit
                            minimumPixelSize: 34
                            elide: Text.ElideRight
                            lineHeight: 0.95
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.caption
                            font.weight: slot.selected ? Theme.black : Theme.semibold
                        }
                        // Play head.
                        Rectangle {
                            visible: slot.playingHere
                            x: 20
                            width: (parent.width - 40) * Studio.playProgress
                            y: parent.height - 14
                            height: 6
                            radius: 3
                            color: Theme.violet
                        }
                        MouseArea {
                            id: cardArea
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: Studio.selectBeat(slot.index)
                        }
                    }
                }
            }

            // Add a pose / go back to the start.
            Item { width: 24; height: 1 }
            Column {
                anchors.verticalCenter: parent.verticalCenter
                spacing: 16
                ToolButton {
                    width: 224
                    height: 142
                    vertical: true
                    icon: "plus"
                    text: (I18n.revision, I18n.t("studio.strip.add"))
                    onClicked: Studio.addBeat()
                }
                ToolButton {
                    width: 224
                    height: 142
                    vertical: true
                    icon: "return"
                    kind: "ghost"
                    enabled: Studio.beatCount > 1 && Studio.beats.length > 0 && !Studio.beats[Studio.beats.length - 1].returns
                    text: (I18n.revision, I18n.t("studio.strip.add_return"))
                    onClicked: Studio.addReturn()
                }
            }
            // A new key pose read from a photo (the photo sheet: Pictures / Downloads only, never stored).
            Item { width: 16; height: 1 }
            ToolButton {
                objectName: "addFromPhoto"
                anchors.verticalCenter: parent.verticalCenter
                width: 224
                height: 142
                vertical: true
                icon: "photo"
                kind: "ghost"
                text: (I18n.revision, I18n.t("studio.strip.add_photo"))
                onClicked: root.photoRequested()
            }
        }
    }

    // Keep the selected card in view.
    Connections {
        target: Studio
        function onSelectionChanged() {
            const i = Studio.selectedBeat
            if (i < 0)
                return
            const x0 = i > 0 ? root.cardW + (i - 1) * (root.cardW + root.gapW) : 0
            const x1 = x0 + root.cardW + root.gapW
            if (x0 < flick.contentX)
                flick.contentX = Math.max(0, x0 - 40)
            else if (x1 > flick.contentX + flick.width)
                flick.contentX = Math.min(Math.max(0, flick.contentWidth - flick.width), x1 - flick.width + 40)
        }
    }
}
