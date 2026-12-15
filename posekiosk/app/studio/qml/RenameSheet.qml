// RenameSheet - the name of the selected key pose in Korean and English (shown on the strip, in the report's findings
// and wherever the exercise names its steps). Every keystroke is an edit (merged into one undo step per field). The
// fields start with the name the pose shows now ("Pose 2", "Start"), "Done" sits in the title row, and the sheet says
// that typing needs a keyboard. On the tower the sheet is in the reach band (y 400 - 3000).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "studio.js" as S
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Sheet {
    id: root

    title: (I18n.revision, I18n.t("studio.rename.title"))
    readonly property real _need: 110 + 24 + col.implicitHeight + 2 * 48
    frame: tall ? band(_need) : Qt.rect(40, Math.max(180, height * 0.22), width - 80, _need)

    readonly property var beat: Studio.beats[Studio.selectedBeat] || ({})
    function shown(lang) {
        const tl = (key, args) => args === undefined ? I18n.tl(lang, key) : I18n.tl(lang, key, args)
        return S.beatName(beat, lang, tl)
    }
    function load() {
        ko.load(beat.labelKo || shown("ko"))
        en.load(beat.labelEn || shown("en"))
    }
    onOpenChanged: if (open) load()
    Component.onCompleted: if (open) load()  // (created open: StudioRoot loads sheets on demand)

    actions: [
        ToolButton {
            objectName: "renameDone"
            kind: "solid"
            icon: "check"
            textSize: 40
            text: (I18n.revision, I18n.t("studio.rename.done"))
            onClicked: { Studio.endGesture(); root.closeRequested() }
        }
    ]

    Column {
        id: col
        width: parent.width
        spacing: 30
        Text {
            width: parent.width
            text: (I18n.revision, I18n.t("studio.rename.hint"))
            color: Theme.muted
            wrapMode: Text.WordWrap
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
        }
        Grid {
            width: parent.width
            columns: width > 1500 ? 2 : 1
            columnSpacing: 30
            rowSpacing: 24
            Field {
                id: ko
                width: parent.columns === 2 ? (col.width - 30) / 2 : col.width
                label: (I18n.revision, I18n.t("studio.save.ko"))
                onEdited: (v) => Studio.setBeatLabel(Studio.selectedBeat, "ko", v)
            }
            Field {
                id: en
                width: parent.columns === 2 ? (col.width - 30) / 2 : col.width
                label: (I18n.revision, I18n.t("studio.save.en"))
                onEdited: (v) => Studio.setBeatLabel(Studio.selectedBeat, "en", v)
            }
        }
        Row {
            spacing: 14
            SIcon { anchors.verticalCenter: parent.verticalCenter; name: "info"; size: 44; color: Theme.muted }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: col.width - 60
                text: (I18n.revision, I18n.t("studio.save.keyboard"))
                color: Theme.muted
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
            }
        }
    }
}
