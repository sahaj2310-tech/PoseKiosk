// SaveSheet - name (Korean and English), category, difficulty, facing, description and cue phrases, then save to the
// user library: an *.exercise.json with the previous five versions kept, after which the engine reloads its library.
// "Save to the library" is the sheet's primary action, in its title row (on the tower the sheet sits in the reach
// band, y 400 - 3000, and the form scrolls inside it). A new exercise without names gets a suggested name from its
// kind (the author can keep it); typing needs a keyboard, which the sheet says.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Sheet {
    id: root

    title: (I18n.revision, I18n.t("studio.save.title"))
    // The sheet hugs the form and scrolls when there is not enough room.
    readonly property real _need: form.implicitHeight + 40 + 110 + 24 + 2 * 48
    frame: tall ? band(_need) : Qt.rect(40, 180, width - 80, Math.min(height - 240, _need))

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    readonly property var cueIds: ["start", "hold", "switch", "safety"]
    readonly property bool wide: width > 1500
    /** What kind of exercise this is (the template it most likely came from): hold | sides | repeat. */
    function kind() { return Studio.sides !== "none" ? "sides" : Studio.repetitions > 1 ? "repeat" : "hold" }
    function suggested(lang) {
        return (I18n.revision, I18n.tl(lang, "studio.save.default_name",
                                       { "kind": I18n.tl(lang, "studio.home.template." + kind()) }))
    }
    function saveNow() {
        // names still empty: the suggested ones shown in the fields are used
        if (!Studio.nameKo.trim() && nameKo.text.trim())
            Studio.setName("ko", nameKo.text.trim())
        if (!Studio.nameEn.trim() && nameEn.text.trim())
            Studio.setName("en", nameEn.text.trim())
        Studio.save()
    }

    actions: [
        ToolButton {
            id: saveBtn
            objectName: "saveButton"
            kind: "solid"
            icon: "save"
            textSize: 40
            enabled: !Studio.saving
            text: Studio.saving ? root.t("studio.saving") : root.t("studio.save.button")
            onClicked: root.saveNow()
        }
    ]

    function cueText(id, lang) {
        const list = Studio.cues
        for (let i = 0; i < list.length; i++)
            if (list[i].id === id)
                return list[i][lang]
        return ""
    }
    function load() {
        const fresh = !Studio.nameKo.trim() && !Studio.nameEn.trim()
        nameKo.load(Studio.nameKo || (fresh ? suggested("ko") : ""))
        nameEn.load(Studio.nameEn || (fresh ? suggested("en") : ""))
        aboutKo.load(Studio.aboutKo)
        aboutEn.load(Studio.aboutEn)
        for (let i = 0; i < cueRepeater.count; i++) {
            const item = cueRepeater.itemAt(i)
            if (item)
                item.load()
        }
    }
    onOpenChanged: if (open) load()
    Component.onCompleted: if (open) load()  // (created open: StudioRoot loads sheets on demand)

    Flickable {
        id: flick
        width: parent.width - 24
        height: parent.height
        contentHeight: form.implicitHeight + 40
        clip: true
        boundsBehavior: Flickable.StopAtBounds

        Column {
            id: form
            width: flick.width
            spacing: 30

            // why the last save did not happen (names missing, a validation problem)
            Text {
                visible: text.length > 0
                width: parent.width
                text: Studio.saveError.indexOf("studio.") === 0 ? root.t(Studio.saveError) : Studio.saveError
                color: Theme.amber
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.body
                font.weight: Theme.semibold
            }

            Rectangle {
                visible: Studio.isBuiltin
                width: parent.width
                height: noteText.implicitHeight + 44
                radius: 30
                color: Theme.alpha(Theme.violet, 0.12)
                border.width: Theme.hairline
                border.color: Theme.alpha(Theme.violet, 0.6)
                Text {
                    id: noteText
                    anchors.centerIn: parent
                    width: parent.width - 60
                    text: root.t("studio.save.builtin_note")
                    color: Theme.text
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 38
                }
            }

            Grid {
                width: parent.width
                columns: 2
                columnSpacing: 30
                rowSpacing: 24
                Field {
                    id: nameKo
                    width: (form.width - 30) / 2
                    label: root.t("studio.save.name_ko")
                    invalid: Studio.saveError === "studio.save.need_names" && text.trim().length === 0
                    onEdited: (v) => Studio.setName("ko", v)
                }
                Field {
                    id: nameEn
                    width: (form.width - 30) / 2
                    label: root.t("studio.save.name_en")
                    invalid: Studio.saveError === "studio.save.need_names" && text.trim().length === 0
                    onEdited: (v) => Studio.setName("en", v)
                }
            }
            Row {
                spacing: 14
                SIcon { anchors.verticalCenter: parent.verticalCenter; name: "info"; size: 44; color: Theme.muted }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    width: form.width - 60
                    text: root.t("studio.save.keyboard")
                    color: Theme.muted
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.caption
                }
            }

            Column {
                width: parent.width
                spacing: 14
                Text { text: root.t("studio.save.category"); color: Theme.muted; textFormat: Text.PlainText; font.family: Theme.fontFamily; font.pixelSize: 36; font.weight: Theme.semibold }
                Flow {
                    width: parent.width
                    spacing: 14
                    Repeater {
                        model: Studio.categories
                        ToolButton {
                            required property string modelData
                            textSize: 40
                            text: root.t("studio.category." + modelData)
                            checked: Studio.category === modelData
                            onClicked: Studio.setCategory(modelData)
                        }
                    }
                }
            }

            Column {
                spacing: 14
                Text { text: root.t("studio.save.difficulty"); color: Theme.muted; textFormat: Text.PlainText; font.family: Theme.fontFamily; font.pixelSize: 36; font.weight: Theme.semibold }
                Row {
                    spacing: 12
                    Repeater {
                        model: 5
                        ToolButton {
                            required property int index
                            width: 104
                            textSize: 40
                            text: String(index + 1)
                            accent: Theme.amber
                            checked: index < Studio.difficulty
                            onClicked: Studio.setDifficulty(index + 1)
                        }
                    }
                }
            }
            Column {
                width: parent.width
                spacing: 14
                Text { text: root.t("studio.save.facing"); color: Theme.muted; textFormat: Text.PlainText; font.family: Theme.fontFamily; font.pixelSize: 36; font.weight: Theme.semibold }
                Segmented {
                    width: Math.min(1400, parent.width)
                    current: Studio.facing
                    textSize: 36
                    options: (I18n.revision, Studio.facings.map(f => ({ "key": f, "text": I18n.t("studio.facing." + f) })))
                    onChosen: (key) => Studio.setFacing(key)
                }
            }

            Grid {
                width: parent.width
                columns: root.wide ? 2 : 1
                columnSpacing: 30
                rowSpacing: 24
                Field {
                    id: aboutKo
                    width: root.wide ? (form.width - 30) / 2 : form.width
                    multiline: true
                    label: root.t("studio.save.about_ko")
                    onEdited: (v) => Studio.setAbout("ko", v)
                }
                Field {
                    id: aboutEn
                    width: root.wide ? (form.width - 30) / 2 : form.width
                    multiline: true
                    label: root.t("studio.save.about_en")
                    onEdited: (v) => Studio.setAbout("en", v)
                }
            }

            Text { text: root.t("studio.save.cues"); color: Theme.text; textFormat: Text.PlainText; font.family: Theme.fontFamily; font.pixelSize: 44; font.weight: Theme.black; topPadding: 10 }
            Repeater {
                id: cueRepeater
                model: root.cueIds
                Column {
                    id: cue
                    required property string modelData
                    width: form.width
                    spacing: 10
                    function load() {
                        cueKo.load(root.cueText(modelData, "ko"))
                        cueEn.load(root.cueText(modelData, "en"))
                    }
                    Text { text: root.t("studio.save.cue." + cue.modelData); color: Theme.aqua; textFormat: Text.PlainText; font.family: Theme.fontFamily; font.pixelSize: 38; font.weight: Theme.semibold }
                    Grid {
                        width: parent.width
                        columns: 2
                        columnSpacing: 30
                        Field {
                            id: cueKo
                            width: (form.width - 30) / 2
                            multiline: true
                            boxHeight: 150
                            label: root.t("studio.save.ko")
                            onEdited: (v) => Studio.setCue(cue.modelData, "ko", v)
                        }
                        Field {
                            id: cueEn
                            width: (form.width - 30) / 2
                            multiline: true
                            boxHeight: 150
                            label: root.t("studio.save.en")
                            onEdited: (v) => Studio.setCue(cue.modelData, "en", v)
                        }
                    }
                }
            }

            // the file id belongs to a details line (A16): plain words first, the id after them
            Text {
                text: root.t("studio.save.versions") + "\n" + root.t("studio.save.file") + ": " + Studio.exerciseId + ".exercise.json"
                color: Theme.muted
                width: parent.width
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
            }
        }
    }
    // more of the form below: a scroll indicator and a soft fade at the bottom edge
    Rectangle {
        visible: flick.contentHeight > flick.height + 2
        x: parent.width - 10
        y: flick.visibleArea.yPosition * flick.height
        width: 10
        height: Math.max(80, flick.visibleArea.heightRatio * flick.height)
        radius: 5
        color: Theme.alpha(Theme.text, flick.moving ? 0.4 : 0.22)
    }
    Rectangle {
        visible: flick.contentHeight > flick.height + 2 && !flick.atYEnd
        y: flick.height - height
        width: flick.width
        height: 120
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.alpha(Theme.sheetBottom, 0.0) }
            GradientStop { position: 1.0; color: Theme.alpha(Theme.sheetBottom, 0.95) }
        }
    }

    Connections {
        target: Studio
        function onToast(key, kind) {
            if (key === "studio.save.done" && root.open)
                root.closeRequested()
        }
    }
}
