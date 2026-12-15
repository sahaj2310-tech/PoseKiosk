// Sheet - a modal glass sheet sliding up over the studio, with a dimmed backdrop. Content goes into `body`; the
// sheet's primary action goes into `actions` (the title row, beside the close button, so it is never far down a tall
// screen). On the tower a sheet sits in the middle band (`band`: frames between y 400 and 3000, the reach of a
// standing administrator); on landscape it fills the screen as before.
//
// The close button is an X, or a labelled button (`closeText`, `closeIcon`) when closing means more than hiding the
// sheet (the start sheet with nothing open goes back to the administrator area). A tap on the backdrop does the same as
// the close button; Escape is handled by StudioRoot (one shortcut for the topmost sheet).
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    property bool open: false
    property string title: ""
    property bool canClose: true
    property string closeText: ""
    property string closeIcon: "close"
    /** Tower / portrait: true (sheets live in the middle band). */
    readonly property bool tall: height > width * 1.3
    /** The tower's middle band: y 400 to 3000 (scaled with the canvas height for other portrait sizes). */
    readonly property real k: height > 3400 ? 1 : height / 3840  // tower coordinates as they are; a short portrait scales
    readonly property real bandTop: tall ? Math.round(400 * k) : 120
    readonly property real bandBottom: tall ? Math.min(height - 60, Math.round(3000 * k)) : height - 60
    /** A frame in the band: full width, `h` high (clamped to the band), its top at the band's top. */
    function band(h) {
        const room = bandBottom - bandTop
        return Qt.rect(40, bandTop, width - 80, Math.max(200, Math.min(room, h === undefined ? room : h)))
    }
    property rect frame: band()
    default property alias content: body.data
    property alias actions: actionRow.data
    readonly property real bodyHeight: body.height

    signal closeRequested()

    visible: opacity > 0.01
    opacity: open ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    Rectangle {
        objectName: "sheetBackdrop"
        anchors.fill: parent
        color: Theme.scrim
        MouseArea {
            anchors.fill: parent
            enabled: root.open
            onClicked: if (root.canClose) root.closeRequested()
            onWheel: (wheel) => wheel.accepted = true
        }
    }
    Panel {
        id: panel
        x: root.frame.x
        y: root.frame.y + (1 - root.opacity) * 80
        width: root.frame.width
        height: root.frame.height
        padding: 48
        accent: Theme.aqua
        accentStrength: 0.35
        topColor: Theme.sheetTop
        bottomColor: Theme.sheetBottom
        MouseArea { anchors.fill: parent; anchors.margins: -panel.padding }

        Item {
            id: head
            width: parent.width
            height: root.title.length > 0 ? 110 : 0
            visible: root.title.length > 0
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: Math.max(0, (closeBtn.visible ? closeBtn.x - 24 : parent.width)
                                   - (actionRow.width > 0 ? actionRow.width + 24 : 0))
                text: root.title
                color: Theme.text
                textFormat: Text.PlainText
                elide: Text.ElideRight
                fontSizeMode: Text.HorizontalFit
                minimumPixelSize: 48
                font.family: Theme.fontFamily
                font.pixelSize: 72
                font.weight: Theme.black
                font.letterSpacing: -0.6
            }
            Row {
                id: actionRow
                anchors.right: closeBtn.visible ? closeBtn.left : parent.right
                anchors.rightMargin: closeBtn.visible ? 20 : 0
                anchors.verticalCenter: parent.verticalCenter
                spacing: 16
            }
            ToolButton {
                id: closeBtn
                objectName: "sheetClose"
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                visible: root.canClose
                icon: root.closeIcon
                kind: "ghost"
                textSize: 38
                text: root.closeText
                tooltip: root.closeText.length > 0 ? "" : (I18n.revision, I18n.t("studio.a11y.close"))
                onClicked: root.closeRequested()
            }
        }
        Item {
            id: body
            y: head.height + (head.visible ? 24 : 0)
            width: parent.width
            height: parent.height - y
        }
    }
}
