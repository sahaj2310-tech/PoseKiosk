// CoursesPage - ordered course lists with rests, the default course, and the duel / Pose Wall pools (UI_DESIGN 7
// "Courses"), saved as courses.json in the user library; the engine re-reads it (reload_library).
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.courses.title"
    subtitleKey: page.c.dirty ? "admin.courses.subtitle_dirty" : "admin.courses.subtitle"

    readonly property QtObject c: Admin.courses
    readonly property var course: c.courses.length > 0 ? c.courses[Math.min(c.selected, c.courses.length - 1)] : ({ "items": [], "name": {} })
    readonly property bool hasErrors: {
        for (let i = 0; i < c.issues.length; i++)
            if (c.issues[i].level === "error")
                return true
        return false
    }
    function nameOf(entry) {
        const n = entry.name ? Adm.pick(entry.name) : ""
        return n.length ? n : entry.exercise
    }
    function inPool(pool, id) {
        const list = c.pools[pool] || []
        for (let i = 0; i < list.length; i++)
            if (list[i].exercise === id)
                return true
        return false
    }

    actions: [
        AdmButton { compact: true; icon: "refresh"; key: "admin.courses.revert"; kind: "ghost"; enabled: page.c.dirty; onClicked: page.c.revert() },
        AdmButton {
            compact: true; icon: "check"; key: "admin.courses.save"; kind: "primary"
            enabled: page.c.dirty && !page.hasErrors; busy: page.c.saving
            onClicked: page.c.save()
        }
    ]

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 3 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap

        // ------------------------------------------------------------ courses
        AdmCard {
            titleKey: "admin.courses.list"
            icon: "courses"
            Layout.fillWidth: true
            Layout.preferredWidth: 3  // relative: list 3, editor 6, pools 4
            Layout.alignment: Qt.AlignTop
            id: listCard
            trailing: [
                AdmButton {
                    compact: true
                    icon: "plus"
                    key: listCard.width > 900 ? "admin.courses.add" : ""  // a narrow card keeps its title readable
                    kind: "ghost"
                    Accessible.name: Adm.t("admin.courses.add")
                    onClicked: page.c.addCourse()
                }
            ]
            Repeater {
                model: page.c.courses
                Item {
                    id: crow
                    required property var modelData
                    required property int index
                    readonly property bool selected: index === page.c.selected
                    Layout.fillWidth: true
                    Layout.preferredHeight: 128
                    Rectangle {
                        anchors.fill: parent
                        radius: Adm.radiusSm + 6
                        color: crow.selected ? Adm.rowSelected : (ch.hovered ? Adm.rowHover : "transparent")
                        border.width: crow.selected ? Adm.hairline : 0
                        border.color: Theme.alpha(Theme.aqua, 0.45)
                    }
                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: Adm.gap
                        anchors.rightMargin: Adm.gapSm
                        spacing: Adm.gapSm
                        ColumnLayout {
                            spacing: 2
                            Layout.fillWidth: true
                            AdmText {
                                role: "label"
                                text: Adm.pick(crow.modelData.name) || Adm.t("admin.courses.unnamed")
                                Layout.fillWidth: true
                            }
                            RowLayout {
                                spacing: 14
                                Layout.fillWidth: true
                                AdmText {
                                    role: "caption"
                                    text: Adm.t("admin.courses.count", { "n": crow.modelData.count })
                                }
                                AdmBadge { visible: crow.modelData.isDefault; key: "admin.courses.default"; tone: "ok"; icon: "star" }
                                Item { Layout.fillWidth: true }
                            }
                        }
                    }
                    HoverHandler { id: ch; cursorShape: Qt.PointingHandCursor }
                    TapHandler { onTapped: page.c.select(crow.index) }
                }
            }
        }

        // ------------------------------------------------------------ the selected course
        AdmCard {
            titleKey: "admin.courses.edit"
            icon: "settings"
            Layout.fillWidth: true
            Layout.preferredWidth: 6
            Layout.alignment: Qt.AlignTop
            trailing: [
                AdmButton {
                    visible: !page.course.isDefault
                    compact: true; icon: "star"; key: "admin.courses.make_default"; kind: "ghost"
                    onClicked: page.c.setDefault(page.c.selected)
                },
                AdmButton {
                    visible: page.c.courses.length > 1
                    compact: true; icon: "trash"; kind: "danger"
                    onClicked: page.host.ask({
                        "title": "admin.courses.remove_q", "titleArgs": { "name": Adm.pick(page.course.name) },
                        "body": "admin.courses.remove_body", "confirm": "admin.courses.remove", "tone": "danger",
                        "onConfirm": function () { page.c.removeCourse(page.c.selected) }
                    })
                }
            ]
            GridLayout {
                columns: 2
                columnSpacing: Adm.gap
                rowSpacing: Adm.gapSm
                Layout.fillWidth: true
                AdmText { role: "caption"; key: "admin.courses.name_ko" }
                AdmText { role: "caption"; key: "admin.courses.name_en" }
                AdmField {
                    Layout.fillWidth: true
                    text: page.course.name.ko || ""
                    maximumLength: 40
                    onEdited: page.c.rename(page.c.selected, "ko", text)
                }
                AdmField {
                    Layout.fillWidth: true
                    text: page.course.name.en || ""
                    maximumLength: 40
                    onEdited: page.c.rename(page.c.selected, "en", text)
                }
            }
            AdmText { role: "label"; key: "admin.courses.sequence"; Layout.topMargin: Adm.gapSm }
            Repeater {
                model: page.course.items
                Item {
                    id: irow
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.max(116, rowContent.implicitHeight + 28)
                    Rectangle { anchors.fill: parent; radius: Adm.radiusSm; color: Adm.well }
                    RowLayout {
                        id: rowContent
                        anchors.fill: parent
                        anchors.leftMargin: Adm.gapSm
                        anchors.rightMargin: Adm.gapSm
                        spacing: Adm.gapSm
                        Rectangle {
                            width: 64; height: 64; radius: 32
                            color: Theme.alpha(Theme.aqua, 0.14)
                            AdmText { anchors.centerIn: parent; role: "label"; tabular: true; text: String(irow.index + 1); color: Theme.aqua }
                        }
                        ColumnLayout {
                            spacing: 0
                            Layout.fillWidth: true
                            AdmText {
                                role: "label"
                                text: page.nameOf(irow.modelData)
                                color: irow.modelData.enabled ? Theme.text : Theme.muted
                                wrapMode: Text.WordWrap
                                maximumLineCount: 3
                                Layout.fillWidth: true
                            }
                            RowLayout {
                                spacing: 14
                                AdmText {
                                    visible: !irow.modelData.known || !irow.modelData.enabled
                                    role: "caption"
                                    key: !irow.modelData.known ? "admin.courses.unknown" : "admin.courses.skipped"
                                    color: Adm.warn
                                }
                                AdmText {
                                    visible: irow.modelData.holdScale !== null && irow.modelData.holdScale !== undefined
                                    role: "caption"
                                    text: Adm.t("admin.courses.hold_scale", { "x": irow.modelData.holdScale })
                                }
                                AdmText {
                                    visible: irow.modelData.reps !== null && irow.modelData.reps !== undefined
                                    role: "caption"
                                    text: Adm.t("admin.courses.reps", { "n": irow.modelData.reps })
                                }
                                AdmText {
                                    visible: (irow.modelData.gate || "").length > 0
                                    role: "caption"
                                    key: "admin.courses.gated"
                                    color: Adm.warn
                                }
                            }
                        }
                        // the heading above already says "order and rests"; the word only fits on very wide cards
                        AdmText { role: "caption"; key: "admin.courses.rest"; visible: irow.width > 1500 }
                        Stepper {
                            value: irow.modelData.rest
                            unit: Adm.t("admin.unit.s")
                            autoText: Adm.t("admin.courses.rest_auto")
                            from: -5
                            step: 5
                            to: 30
                            onChanged: (v) => page.c.setRest(irow.index, v)
                        }
                        AdmButton { compact: true; icon: "up"; kind: "quiet"; enabled: irow.index > 0; onClicked: page.c.moveItem(irow.index, irow.index - 1) }
                        AdmButton { compact: true; icon: "down"; kind: "quiet"; enabled: irow.index < page.course.items.length - 1; onClicked: page.c.moveItem(irow.index, irow.index + 1) }
                        AdmButton { compact: true; icon: "close"; kind: "quiet"; onClicked: page.c.removeItem(irow.index) }
                    }
                }
            }
            AdmText {
                visible: page.course.items.length === 0
                role: "body"
                key: "admin.courses.empty"
                color: Theme.muted
                Layout.fillWidth: true
            }
            AdmText { role: "label"; key: "admin.courses.add_exercise"; Layout.topMargin: Adm.gap }
            Flow {
                Layout.fillWidth: true
                spacing: Adm.gapSm
                Repeater {
                    model: page.c.exercises
                    AdmButton {
                        required property var modelData
                        compact: true
                        icon: "plus"
                        kind: "ghost"
                        text: Adm.pick(modelData.name) || modelData.id
                        enabled: modelData.enabled
                        onClicked: page.c.addItem(modelData.id)
                    }
                }
            }
        }

        // ------------------------------------------------------------ pools + issues
        ColumnLayout {
            spacing: Adm.gap
            Layout.fillWidth: true
            Layout.preferredWidth: 4
            Layout.alignment: Qt.AlignTop

            AdmCard {
                id: poolsCard
                titleKey: "admin.courses.pools"
                icon: "game"
                captionKey: "admin.courses.pools_caption"
                Layout.fillWidth: true
                // both toggle columns as wide as the longer heading ("Pose Wall" is longer than a toggle)
                readonly property real poolW: Math.ceil(Math.max(150, duelHead.implicitWidth + 16, wallHead.implicitWidth + 16))
                RowLayout {
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    Item { Layout.fillWidth: true }
                    AdmText { id: duelHead; role: "caption"; key: "admin.courses.pool_duel"; elide: Text.ElideNone; Layout.preferredWidth: poolsCard.poolW; horizontalAlignment: Text.AlignHCenter }
                    AdmText { id: wallHead; role: "caption"; key: "admin.courses.pool_wall"; elide: Text.ElideNone; Layout.preferredWidth: poolsCard.poolW; horizontalAlignment: Text.AlignHCenter }
                }
                Repeater {
                    model: page.c.exercises
                    RowLayout {
                        id: prow
                        required property var modelData
                        spacing: Adm.gapSm
                        Layout.fillWidth: true
                        AdmText {
                            role: "body"
                            text: Adm.pick(prow.modelData.name) || prow.modelData.id
                            color: prow.modelData.enabled ? Theme.text : Theme.muted
                            wrapMode: Text.WordWrap
                            maximumLineCount: 2
                            Layout.fillWidth: true
                        }
                        Item {
                            Layout.preferredWidth: poolsCard.poolW
                            Layout.preferredHeight: 72
                            AdmToggle {
                                anchors.centerIn: parent
                                showState: false
                                checked: page.inPool("duel", prow.modelData.id)
                                onToggled: page.c.togglePool("duel", prow.modelData.id)
                            }
                        }
                        Item {
                            Layout.preferredWidth: poolsCard.poolW
                            Layout.preferredHeight: 72
                            AdmToggle {
                                anchors.centerIn: parent
                                showState: false
                                checked: page.inPool("wall", prow.modelData.id)
                                onToggled: page.c.togglePool("wall", prow.modelData.id)
                            }
                        }
                    }
                }
            }

            AdmCard {
                titleKey: "admin.courses.checks"
                icon: page.c.issues.length ? "warn" : "check"
                Layout.fillWidth: true
                Repeater {
                    model: page.c.issues
                    RowLayout {
                        required property var modelData
                        spacing: 12
                        Layout.fillWidth: true
                        AdmIcon { name: "warn"; size: 40; color: modelData.level === "error" ? Adm.bad : Adm.warn; Layout.alignment: Qt.AlignTop }
                        AdmText {
                            role: "caption"
                            text: Adm.t(modelData.key, modelData.args)
                            color: Theme.textSoft
                            wrapMode: Text.WordWrap
                            elide: Text.ElideNone
                            Layout.fillWidth: true
                        }
                    }
                }
                AdmText {
                    visible: page.c.issues.length === 0
                    role: "body"
                    key: "admin.courses.all_good"
                    color: Adm.ok
                    Layout.fillWidth: true
                }
                AdmText {
                    role: "caption"
                    text: Adm.t("admin.courses.source." + (page.c.source || "new"))
                    wrapMode: Text.WordWrap
                    elide: Text.ElideNone
                    Layout.fillWidth: true
                }
            }
        }
    }
}
