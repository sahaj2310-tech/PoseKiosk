// KioskModeChip - a compact line about the engine link and the kiosk window (full screen or maintenance window),
// shown at the bottom of the rail / the tower page.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    readonly property var engine: Admin.engine
    implicitHeight: col.implicitHeight

    ColumnLayout {
        id: col
        width: root.width
        spacing: 10
        RowLayout {
            spacing: 14
            Layout.fillWidth: true
            Rectangle {
                width: 18; height: 18; radius: 9
                color: root.engine.connected ? Theme.aqua : Adm.bad
                Layout.alignment: Qt.AlignVCenter
            }
            AdmText {
                role: "caption"
                text: Adm.t(root.engine.connected ? (root.engine.simulated ? "admin.shell.engine_sim" : "admin.shell.engine_ok")
                                                  : "admin.shell.engine_off")
                color: Theme.textSoft
                Layout.fillWidth: true
            }
        }
        RowLayout {
            spacing: 14
            Layout.fillWidth: true
            Rectangle {
                width: 18; height: 18; radius: 9
                color: Admin.previewWindow ? Theme.violet : (Admin.kioskMode ? Theme.aqua : Adm.warn)
                Layout.alignment: Qt.AlignVCenter
            }
            AdmText {
                role: "caption"
                text: Adm.t(Admin.previewWindow ? "admin.shell.window_preview"
                                                : (Admin.kioskMode ? "admin.shell.window_kiosk" : "admin.shell.window_normal"))
                color: Theme.textSoft
                Layout.fillWidth: true
            }
        }
    }
}
