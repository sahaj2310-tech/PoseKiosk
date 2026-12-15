// LogList - the newest log lines (newest at the bottom), coloured by level, in a well that scrolls on its own.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property var lines: []
    property string emptyKey: ""
    property int visibleLines: 14

    implicitHeight: Math.min(lines.length, visibleLines) * 56 + 2 * Adm.gapSm + (lines.length === 0 ? 70 : 0)

    Rectangle { anchors.fill: parent; radius: Adm.radiusSm; color: Adm.well }
    AdmText {
        visible: root.lines.length === 0
        anchors.centerIn: parent
        role: "caption"
        key: root.emptyKey
    }
    ListView {
        id: list
        anchors.fill: parent
        anchors.margins: Adm.gapSm
        clip: true
        model: root.lines
        boundsBehavior: Flickable.StopAtBounds
        onCountChanged: positionViewAtEnd()
        Component.onCompleted: positionViewAtEnd()
        delegate: RowLayout {
            required property var modelData
            width: list.width
            height: 56
            spacing: Adm.gapSm
            AdmText { role: "caption"; tabular: true; text: modelData.time || ""; Layout.preferredWidth: 170; color: Adm.faint }
            AdmText {
                role: "caption"
                text: modelData.level || ""
                Layout.preferredWidth: 160
                color: modelData.level === "ERROR" || modelData.level === "CRITICAL" ? Adm.bad
                     : modelData.level === "WARNING" ? Adm.warn : Theme.muted
                font.weight: Theme.semibold
            }
            AdmText {
                role: "caption"
                text: (modelData.source ? modelData.source + ": " : "") + (modelData.message || "")
                color: Theme.textSoft
                Layout.fillWidth: true
            }
        }
    }
}
