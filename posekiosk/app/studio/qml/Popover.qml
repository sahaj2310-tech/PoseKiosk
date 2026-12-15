// Popover - a small menu of choices that opens next to the button that asked for it (mirror, snap, presets, reset,
// more). openAt(anchorItem, title, options, onChoose[, grid]): options = [{key, text, icon?, enabled?}]. With `grid`
// the options are tiles with a little mannequin of the preset pose (Studio.presetPose(key)). A tap outside closes it.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property bool open: false
    property string title: ""
    property var options: []
    property bool grid: false
    property var _onChoose: null
    property real _px: 0
    property real _py: 0
    readonly property real menuWidth: grid ? Math.min(width - 48, 3 * 300 + 2 * 16 + 2 * 28) : Math.min(width - 48, 680)
    readonly property int columns: 3
    readonly property real tileW: (menuWidth - 2 * 28 - (columns - 1) * 16) / columns

    visible: opacity > 0.01
    opacity: open ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

    function openAt(anchorItem, heading, items, onChoose, asGrid) {
        title = heading
        grid = asGrid === true
        options = items
        _onChoose = onChoose
        const p = anchorItem.mapToItem(root, 0, anchorItem.height + 16)
        const rows = grid ? Math.ceil(items.length / columns) : items.length
        const h = 120 + (grid ? rows * (tileW * 1.25 + 16) : rows * 112)
        _px = Math.max(24, Math.min(root.width - menuWidth - 24, p.x + anchorItem.width / 2 - menuWidth / 2))
        _py = p.y + h > root.height - 24 ? Math.max(24, p.y - anchorItem.height - 32 - h) : p.y
        open = true
    }
    function close() { open = false }
    function choose(key) {
        const cb = root._onChoose
        root.close()
        if (cb)
            cb(key)
    }

    MouseArea {
        anchors.fill: parent
        enabled: root.open
        onClicked: root.close()
        onWheel: (wheel) => wheel.accepted = true
    }

    Panel {
        id: panel
        x: root._px
        y: root._py
        width: root.menuWidth
        height: col.implicitHeight + 2 * padding
        padding: 28
        accent: Theme.aqua
        accentStrength: 0.4
        scale: 0.96 + 0.04 * root.opacity
        transformOrigin: Item.Top
        MouseArea { anchors.fill: parent; anchors.margins: -panel.padding }  // swallow taps on the panel itself
        Column {
            id: col
            width: parent.width
            spacing: 8
            Text {
                visible: root.title.length > 0
                width: parent.width
                text: root.title
                color: Theme.muted
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
                bottomPadding: 10
                leftPadding: 12
            }
            // List form.
            Repeater {
                model: root.grid ? [] : root.options
                Item {
                    id: opt
                    required property var modelData
                    width: col.width
                    height: 104
                    enabled: modelData.enabled === undefined || modelData.enabled
                    opacity: enabled ? 1 : 0.4
                    Rectangle {
                        anchors.fill: parent
                        radius: 30
                        color: optArea.containsMouse ? Theme.alpha(Theme.aqua, 0.12) : "transparent"
                        border.width: optArea.containsMouse ? Theme.hairline : 0
                        border.color: Theme.alpha(Theme.aqua, 0.5)
                    }
                    Row {
                        anchors.verticalCenter: parent.verticalCenter
                        x: 20
                        spacing: 22
                        SIcon {
                            anchors.verticalCenter: parent.verticalCenter
                            visible: !!opt.modelData.icon
                            name: opt.modelData.icon || ""
                            size: 52
                            color: Theme.aqua
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: opt.modelData.text
                            color: Theme.text
                            textFormat: Text.PlainText
                            font.family: Theme.fontFamily
                            font.pixelSize: 42
                            font.weight: Theme.semibold
                        }
                    }
                    MouseArea {
                        id: optArea
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: root.choose(opt.modelData.key)
                    }
                }
            }
            // Grid form: tiles with a little mannequin.
            Grid {
                visible: root.grid
                columns: root.columns
                spacing: 16
                Repeater {
                    model: root.grid ? root.options : []
                    Item {
                        id: tile
                        required property var modelData
                        width: root.tileW
                        height: root.tileW * 1.25
                        Rectangle {
                            anchors.fill: parent
                            radius: 32
                            color: tileArea.containsMouse ? Theme.alpha(Theme.aqua, 0.12) : Theme.alpha(Theme.ink, 0.55)
                            border.width: Theme.hairline
                            border.color: tileArea.containsMouse ? Theme.alpha(Theme.aqua, 0.7) : Theme.glassEdge
                        }
                        MannequinItem {
                            anchors.fill: parent
                            anchors.margins: 10
                            anchors.bottomMargin: 64
                            drawStyle: "thumbnail"
                            mirrored: true
                            showFloor: true
                            accent: Theme.aqua
                            zoom: 0.95
                            pitch: 8
                            yaw: 18
                            Component.onCompleted: setQuaternions(Studio.presetPose(tile.modelData.key))
                        }
                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            anchors.bottom: parent.bottom
                            anchors.bottomMargin: 14
                            width: parent.width - 20
                            horizontalAlignment: Text.AlignHCenter
                            text: tile.modelData.text
                            color: Theme.text
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            font.family: Theme.fontFamily
                            font.pixelSize: 38
                            font.weight: Theme.semibold
                        }
                        MouseArea {
                            id: tileArea
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.choose(tile.modelData.key)
                        }
                    }
                }
            }
        }
    }
}
