// PresetTile - a large choice tile (icon, title, one line) for presets; tap, click or Enter chooses it.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property string icon: ""
    property string titleKey: ""
    property string subKey: ""
    property bool selected: false

    signal chosen()

    implicitHeight: col.implicitHeight + 2 * Adm.gap
    implicitWidth: 400
    activeFocusOnTab: true
    Keys.onReturnPressed: chosen()
    Keys.onSpacePressed: chosen()

    Rectangle {
        anchors.fill: parent
        radius: Adm.radius
        color: tap.pressed ? Theme.alpha(Theme.aqua, 0.16) : (hover.hovered ? Theme.alpha(Theme.aqua, 0.08) : Adm.well)
        border.width: root.activeFocus || root.selected ? 3 : Adm.hairline
        border.color: root.activeFocus || root.selected ? Theme.alpha(Theme.aqua, 0.8) : Theme.edge
        Behavior on color { ColorAnimation { duration: Theme.fast } }
    }
    ColumnLayout {
        id: col
        x: Adm.gap
        y: Adm.gap
        width: parent.width - 2 * Adm.gap
        spacing: 8
        AdmIcon { name: root.icon; size: 64; color: Theme.aqua }
        AdmText { role: "label"; key: root.titleKey; Layout.fillWidth: true }
        AdmText {
            role: "caption"
            key: root.subKey
            wrapMode: Text.WordWrap
            elide: Text.ElideNone
            Layout.fillWidth: true
        }
    }
    HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor }
    TapHandler { id: tap; onTapped: { Theme.tone("select"); root.chosen() } }
}
