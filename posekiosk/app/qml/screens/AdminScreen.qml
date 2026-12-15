// AdminScreen - mode "admin": the administrator area of package `admin` (posekiosk/app/admin, APP_CONTRACT 7).
// A thin wrapper: the screen tells the stage it needs no mirror, no hand cursor and no plinth chrome, and loads
// posekiosk/app/admin/qml/AdminRoot.qml (PIN gate, navigation and pages). Without the admin package (its `Admin`
// singleton missing) it shows a calm notice and a way back to the visitors.
import QtQuick
import Posekiosk
import Posekiosk.Native

ScreenBase {
    id: screen

    chrome: false
    showSkeleton: false
    mirrorRect: Qt.rect(0, 0, 0, 0)
    pointArea: Qt.rect(0, 0, 0, 0)

    readonly property bool available: typeof Admin !== "undefined" && Admin !== null

    Loader {
        id: root
        anchors.fill: parent
        focus: true
        active: screen.available
        Component.onCompleted: if (screen.available)
            setSource(Qt.resolvedUrl("../../admin/qml/AdminRoot.qml"), { "layout": screen.layout })
    }

    Column {
        visible: !screen.available
        anchors.centerIn: parent
        spacing: Theme.s5
        Label {
            anchors.horizontalCenter: parent.horizontalCenter
            key: "admin.title"
            size: Theme.textLg
            weight: Theme.black
        }
        PillButton {
            anchors.horizontalCenter: parent.horizontalCenter
            text: (I18n.revision, I18n.t("admin.exit"))
            icon: "exit"
            dwellEnabled: false
            onClicked: Kiosk.go("attract")
        }
    }
}
