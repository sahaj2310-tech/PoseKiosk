// ExerciseRow - one exercise in the library list: category stripe, name and id, where it is used (course / duel /
// wall), built-in or custom, warnings and errors, and the on/off switch.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: row

    property var item: ({})
    property bool selected: false
    readonly property var catColors: Adm.categoryColors

    signal clicked()
    signal toggled(bool on)

    // grows when a long name takes two lines or the use tags go under the id (narrow tower list)
    implicitHeight: Math.max(132, info.implicitHeight + 40)
    activeFocusOnTab: true
    Keys.onReturnPressed: clicked()
    Keys.onSpacePressed: toggled(!item.enabled)

    Rectangle {
        anchors.fill: parent
        radius: Adm.radiusSm + 6
        color: row.selected ? Adm.rowSelected : (hover.hovered ? Adm.rowHover : "transparent")
        border.width: row.selected || row.activeFocus ? Adm.hairline + 1 : 0
        border.color: Theme.alpha(Theme.aqua, row.activeFocus ? 0.8 : 0.45)
    }
    Rectangle {
        x: 18
        width: 10
        height: parent.height - 44
        anchors.verticalCenter: parent.verticalCenter
        radius: 5
        color: row.catColors[row.item.category] || Theme.muted
        opacity: row.item.enabled ? 1 : 0.35
    }
    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 52
        anchors.rightMargin: Adm.gapSm
        spacing: Adm.gapSm
        opacity: row.item.enabled ? 1 : 0.55
        ColumnLayout {
            id: info
            spacing: 2
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.preferredWidth: 1
            AdmText {
                role: "label"
                text: row.item.name ? Adm.pick(row.item.name) : row.item.id
                wrapMode: Text.Wrap
                maximumLineCount: 2
                Layout.fillWidth: true
            }
            // the body region, then where the exercise is used (no file id: ids belong to Diagnostics); the use tags flow
            // onto a second line when the row is narrow
            Flow {
                id: tags
                spacing: 14
                Layout.fillWidth: true
                AdmText {
                    role: "caption"
                    text: Adm.t("admin.cat." + (row.item.category || "full"))
                    color: Adm.faint
                    width: Math.min(implicitWidth, tags.width)
                }
                Repeater {
                    model: [["inCourse", "admin.lib.role_course"], ["inDuel", "admin.lib.role_duel"], ["inWall", "admin.lib.role_wall"]]
                    AdmText {
                        required property var modelData
                        visible: row.item[modelData[0]] === true
                        role: "caption"
                        text: "· " + Adm.t(modelData[1])
                        color: Theme.textSoft
                    }
                }
            }
        }
        AdmBadge {
            visible: row.item.errors > 0
            text: String(row.item.errors)
            tone: "bad"
            icon: "warn"
        }
        AdmBadge {
            visible: row.item.errors === 0 && row.item.warnings > 0
            text: String(row.item.warnings)
            tone: "warn"
            icon: "warn"
        }
        AdmBadge {
            text: Adm.t(row.item.builtin ? "admin.lib.builtin" : "admin.lib.custom")
            tone: row.item.builtin ? "neutral" : "ok"
            dot: !row.item.builtin
            icon: row.item.builtin ? "library" : ""
        }
        AdmToggle {
            checked: row.item.enabled === true
            showState: false
            onToggled: (on) => row.toggled(on)
        }
    }
    HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor }
    TapHandler { onTapped: row.clicked() }
}
