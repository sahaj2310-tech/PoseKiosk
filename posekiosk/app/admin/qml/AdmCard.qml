// AdmCard - a glass card of the admin pages: optional icon + title (+ caption) header, a trailing slot for actions,
// and a content column. Its height follows the content (implicitHeight), so cards stack and flow in layouts.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property string title: ""
    property string titleKey: ""
    property string caption: ""
    property string captionKey: ""
    property var captionArgs: undefined
    property string icon: ""
    property color accent: "transparent"
    property real padding: Adm.pad
    property real spacing: Adm.gap
    /** Items placed at the right of the header (buttons, badges). */
    property alias trailing: trailingRow.data
    default property alias content: column.data
    readonly property alias contentColumn: column
    readonly property bool hasHeader: titleText.text.length > 0 || icon.length > 0

    implicitHeight: column.implicitHeight + (hasHeader ? header.implicitHeight + spacing : 0) + 2 * padding
    implicitWidth: 600

    Panel {
        anchors.fill: parent
        radius: Adm.radius
        padding: 0
        accent: root.accent
        accentStrength: 0.6
    }

    RowLayout {
        id: header
        visible: root.hasHeader
        x: root.padding
        y: root.padding
        width: root.width - 2 * root.padding
        spacing: Adm.gapSm
        AdmIcon {
            visible: root.icon.length > 0
            name: root.icon
            size: 52
            color: root.accent.a > 0.01 ? root.accent : Theme.aqua
            Layout.alignment: Qt.AlignVCenter
        }
        ColumnLayout {
            spacing: 2
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignVCenter
            AdmText {
                id: titleText
                role: "label"
                text: root.title.length > 0 ? root.title : Adm.t(root.titleKey)
                font.pixelSize: Adm.label + 4
                Layout.fillWidth: true
            }
            AdmText {
                visible: text.length > 0
                role: "caption"
                text: root.caption.length > 0 ? root.caption : Adm.t(root.captionKey, root.captionArgs)
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }
        Row {
            id: trailingRow
            spacing: Adm.gapSm
            Layout.alignment: Qt.AlignVCenter | Qt.AlignRight
        }
    }

    ColumnLayout {
        id: column
        x: root.padding
        y: root.padding + (root.hasHeader ? header.height + root.spacing : 0)
        width: root.width - 2 * root.padding
        spacing: Adm.gapSm
    }
}
