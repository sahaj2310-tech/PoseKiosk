// StudioHeader - the studio eyebrow with the document state, the exercise's name (tap to rename: opens the save
// sheet), and the header actions: back to the administrator area, a labelled overflow menu ("More": open, earlier
// versions and the rarely used key-pose actions - StudioRoot fills it), undo, redo and save.
//
// `stacked` (tower / portrait): the name gets its own full-width row at 66 units (two lines at 48 when one line at 66
// is not enough, instead of cutting it short) and the actions sit on a row of their own under it. Otherwise
// (landscape) everything shares one row as before. Every icon-only button has a tooltip and an accessible name.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property bool stacked: false

    signal backRequested()
    signal renameRequested()
    signal saveRequested()
    /** The overflow menu was asked for; `anchorItem` is its button (the menu opens next to it). */
    signal moreRequested(Item anchorItem)

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function title() {
        const ko = Studio.nameKo.trim(), en = Studio.nameEn.trim()
        const name = I18n.language === "en" ? (en || ko) : (ko || en)
        return name || t("studio.untitled")
    }
    readonly property string stateKey: Studio.saving ? "studio.saving"
                                       : !Studio.hasDocument ? ""
                                       : Studio.dirty ? "studio.unsaved"
                                       : Studio.isSaved ? "studio.saved"
                                       : Studio.isBuiltin ? "studio.builtin" : "studio.draft"
    readonly property color stateColor: Studio.dirty || !Studio.isSaved && !Studio.isBuiltin ? Theme.amber
                                        : Studio.isBuiltin ? Theme.muted : Theme.aqua
    /** The exercise's name as shown (for tests and accessibility). */
    readonly property alias nameText: nameLabel.text
    readonly property bool nameElided: nameLabel.truncated

    implicitHeight: stacked ? titleBlock.height + 20 + actions.height : 132

    // ------------------------------------------------------------------ the name block
    Column {
        id: titleBlock
        x: root.stacked ? 0 : back.width + 26
        width: root.stacked ? root.width : actions.x - x - 24
        y: root.stacked ? 0 : (root.height - height) / 2
        spacing: 0
        Row {
            spacing: 18
            height: 52
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: root.t("studio.title")
                color: Theme.aqua
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.black
                font.letterSpacing: 1
            }
            Row {
                anchors.verticalCenter: parent.verticalCenter
                visible: root.stateKey.length > 0
                spacing: 10
                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 16
                    height: 16
                    radius: 8
                    color: root.stateColor
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: root.stateKey ? root.t(root.stateKey) : ""
                    color: root.stateColor
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.caption
                    font.weight: Theme.semibold
                }
            }
        }
        Item {
            id: nameRow
            width: parent.width
            height: Math.max(80, nameLabel.height)
            // one line at 66 when it fits, else two lines at 48 (the name is never cut on the tower)
            TextMetrics {
                id: big
                font.family: Theme.fontFamily
                font.pixelSize: 66
                font.weight: Theme.black
                font.letterSpacing: -0.8
                text: root.title()
            }
            readonly property real room: width - pencil.width - 12
            readonly property bool oneLine: big.advanceWidth <= room
            Text {
                id: nameLabel
                objectName: "studioName"
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, nameRow.room)
                text: root.title()
                color: Studio.nameKo || Studio.nameEn ? Theme.text : Theme.textSoft
                textFormat: Text.PlainText
                wrapMode: nameRow.oneLine || !root.stacked ? Text.NoWrap : Text.Wrap
                maximumLineCount: root.stacked ? 2 : 1
                elide: Text.ElideRight
                fontSizeMode: root.stacked ? Text.FixedSize : Text.HorizontalFit
                minimumPixelSize: 42
                lineHeight: 0.98
                font.family: Theme.fontFamily
                font.pixelSize: nameRow.oneLine || !root.stacked ? 66 : 48
                font.weight: Theme.black
                font.letterSpacing: -0.8
            }
            SIcon {
                id: pencil
                anchors.left: nameLabel.right
                anchors.leftMargin: 12
                anchors.verticalCenter: nameLabel.verticalCenter
                visible: Studio.hasDocument
                name: "pencil"
                size: 44
                color: renameArea.containsMouse ? Theme.aqua : Theme.muted
            }
            MouseArea {
                id: renameArea
                width: nameLabel.width + pencil.width + 12
                height: parent.height
                hoverEnabled: true
                enabled: Studio.hasDocument
                cursorShape: Qt.PointingHandCursor
                onClicked: root.renameRequested()
                Accessible.role: Accessible.Button
                Accessible.name: root.t("studio.a11y.rename_exercise")
            }
        }
    }

    // ------------------------------------------------------------------ the actions
    ToolButton {
        id: back
        objectName: "studioBack"
        x: 0
        y: root.stacked ? actions.y : (root.height - height) / 2
        icon: "back"
        kind: "ghost"
        textSize: 38
        text: root.stacked ? root.t("studio.header.back") : ""
        tooltip: root.t("studio.a11y.back")
        onClicked: root.backRequested()
    }
    Row {
        id: actions
        x: root.width - width
        y: root.stacked ? titleBlock.height + 20 : (root.height - height) / 2
        height: 104
        spacing: 12
        ToolButton {
            id: moreBtn
            objectName: "studioMore"
            icon: "more"
            kind: "ghost"
            textSize: 38
            text: root.t("studio.header.more")
            onClicked: root.moreRequested(moreBtn)
        }
        Item { width: root.stacked ? 12 : 0; height: 1 }
        ToolButton {
            objectName: "studioUndo"
            icon: "undo"
            kind: "ghost"
            tooltip: root.t("studio.a11y.undo")
            enabled: Studio.canUndo && !Studio.trying
            onClicked: Studio.undo()
        }
        ToolButton {
            objectName: "studioRedo"
            icon: "redo"
            kind: "ghost"
            tooltip: root.t("studio.a11y.redo")
            enabled: Studio.canRedo && !Studio.trying
            onClicked: Studio.redo()
        }
        ToolButton {
            objectName: "studioSave"
            icon: "save"
            kind: "solid"
            textSize: 38
            text: root.t("studio.save.title")
            enabled: Studio.hasDocument && !Studio.saving
            onClicked: root.saveRequested()
        }
    }
}
