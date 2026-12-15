// AdmNav - navigation between the admin pages: a vertical rail (landscape) or a 3 x 3 grid of tiles (tower and
// portrait). The Pose Studio entry switches to the studio mode instead of a page. Up / Down / Left / Right move the
// keyboard focus, Enter opens.
import QtQuick
import Posekiosk
import Posekiosk.Native

FocusScope {
    id: root

    property bool vertical: true
    property string current: Admin.page
    readonly property var entries: [
        { "page": "dashboard", "icon": "dashboard", "key": "admin.nav.dashboard" },
        { "page": "camera", "icon": "camera", "key": "admin.nav.camera" },
        { "page": "zone", "icon": "zone", "key": "admin.nav.zone" },
        { "page": "library", "icon": "library", "key": "admin.nav.library" },
        { "page": "studio", "icon": "studio", "key": "admin.nav.studio" },
        { "page": "courses", "icon": "courses", "key": "admin.nav.courses" },
        { "page": "settings", "icon": "settings", "key": "admin.nav.settings" },
        { "page": "data", "icon": "data", "key": "admin.nav.data" },
        { "page": "diagnostics", "icon": "diagnostics", "key": "admin.nav.diagnostics" }
    ]
    readonly property real itemH: vertical ? 112 : 118
    readonly property int columns: vertical ? 1 : 3
    readonly property real itemW: vertical ? width : (width - (columns - 1) * Adm.gapSm) / columns

    signal studioRequested()

    implicitHeight: vertical ? entries.length * (itemH + 10) : Math.ceil(entries.length / columns) * (itemH + Adm.gapSm) - Adm.gapSm

    function open(page) {
        if (page === "studio")
            root.studioRequested()
        else
            Admin.setPage(page)
    }

    Grid {
        id: grid
        columns: root.columns
        columnSpacing: Adm.gapSm
        rowSpacing: root.vertical ? 10 : Adm.gapSm
        Repeater {
            id: rep
            model: root.entries
            Item {
                id: entry
                required property var modelData
                required property int index
                readonly property bool selected: root.current === modelData.page
                readonly property bool external: modelData.page === "studio"
                // a draft with unsaved changes (kept when the area closed itself, or while it is being edited)
                readonly property bool unsaved: (modelData.page === "courses" && Admin.courses.dirty)
                                                || (modelData.page === "zone" && Admin.zone.dirty)
                objectName: "nav_" + modelData.page
                Accessible.role: Accessible.PageTab
                Accessible.name: Adm.t(modelData.key) + (unsaved ? " · " + Adm.t("admin.drafts.badge") : "")
                width: root.itemW
                height: root.itemH
                activeFocusOnTab: true
                Keys.onReturnPressed: root.open(modelData.page)
                Keys.onSpacePressed: root.open(modelData.page)
                Keys.onDownPressed: { const n = rep.itemAt(Math.min(rep.count - 1, index + root.columns)); if (n) n.forceActiveFocus() }
                Keys.onUpPressed: { const n = rep.itemAt(Math.max(0, index - root.columns)); if (n) n.forceActiveFocus() }
                Keys.onRightPressed: { const n = rep.itemAt(Math.min(rep.count - 1, index + 1)); if (n) n.forceActiveFocus() }
                Keys.onLeftPressed: { const n = rep.itemAt(Math.max(0, index - 1)); if (n) n.forceActiveFocus() }

                Rectangle {
                    anchors.fill: parent
                    radius: root.vertical ? Adm.radiusSm + 6 : Adm.radius
                    color: entry.selected ? Theme.alpha(Theme.aqua, 0.13)
                         : (navHover.hovered ? Adm.rowHover : (root.vertical ? "transparent" : Theme.alpha(Theme.panel, 0.7)))
                    border.width: entry.selected || entry.unsaved || !root.vertical ? Adm.hairline : 0
                    border.color: entry.unsaved ? Theme.alpha(Adm.warn, 0.7)
                                : entry.selected ? Theme.alpha(Theme.aqua, 0.65) : Theme.alpha(Theme.edge, 0.9)
                    Behavior on color { ColorAnimation { duration: Theme.fast } }
                }
                // selection bar of the rail
                Rectangle {
                    visible: root.vertical
                    x: 0
                    width: 8
                    radius: 4
                    height: entry.selected ? parent.height * 0.56 : 0
                    anchors.verticalCenter: parent.verticalCenter
                    color: Theme.aqua
                    Behavior on height { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
                }
                Rectangle {
                    anchors.fill: parent
                    anchors.margins: -6
                    radius: Adm.radius
                    color: "transparent"
                    border.width: 3
                    border.color: Theme.alpha(Theme.aqua, 0.8)
                    visible: entry.activeFocus
                }
                Row {
                    anchors.verticalCenter: parent.verticalCenter
                    x: root.vertical ? 40 : (parent.width - width) / 2
                    spacing: 22
                    AdmIcon {
                        anchors.verticalCenter: parent.verticalCenter
                        name: entry.modelData.icon
                        size: 56
                        weight: 2.6
                        color: entry.selected ? Theme.aqua : (navHover.hovered ? Theme.text : Theme.textSoft)
                    }
                    Column {
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 0
                        AdmText {
                            role: "label"
                            text: Adm.t(entry.modelData.key)
                            color: entry.selected ? Theme.text : Theme.textSoft
                            font.weight: entry.selected ? Theme.black : Theme.semibold
                        }
                        AdmText {
                            objectName: "navUnsaved"
                            visible: entry.unsaved
                            role: "caption"
                            key: "admin.drafts.badge"
                            color: Adm.warn
                            font.weight: Theme.semibold
                        }
                    }
                    AdmIcon {
                        visible: entry.external
                        anchors.verticalCenter: parent.verticalCenter
                        name: "chevron"
                        size: 32
                        weight: 3
                        color: Theme.muted
                    }
                }
                HoverHandler { id: navHover; cursorShape: Qt.PointingHandCursor }
                TapHandler { onTapped: { Theme.tone("select"); root.open(entry.modelData.page) } }
            }
        }
    }
}
