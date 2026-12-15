// ToolButton - the Pose Studio's admin button: glass by default, "solid" for the primary action, "ghost" for quiet
// ones; `checked` lights it like a toggle. Icon and label side by side (`vertical: false`) or stacked. Mouse and
// touch; never smaller than the 96-unit touch target. `autoRepeat` fires while held (steppers).
//
// Every button has an accessible name: its text, else `tooltip` (an icon-only button must set one). The tooltip is
// shown in a small bubble after the pointer rests on the button (hover; touch has no hover, so the label of an
// icon-only control must be obvious from its icon or live in a labelled menu).
import QtQuick
import Posekiosk
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root

    property string text: ""
    property string icon: ""
    property string kind: "glass"
    property bool checked: false
    property bool vertical: false
    property bool autoRepeat: false
    property color accent: Theme.aqua
    property real textSize: 40
    property real iconSize: vertical ? 56 : 52
    property string tooltip: ""
    readonly property bool hovered: mouse.containsMouse
    readonly property bool down: mouse.pressed

    signal clicked()
    signal released()

    Accessible.role: Accessible.Button
    Accessible.name: text.length > 0 ? text : tooltip
    Accessible.checkable: checked
    Accessible.checked: checked
    Accessible.onPressAction: if (enabled) root.clicked()

    implicitHeight: vertical ? 120 : 104
    implicitWidth: vertical ? Math.max(150, label.implicitWidth + 40)
                            : (text.length > 0 ? row.implicitWidth + 2 * 30 : implicitHeight)
    opacity: enabled ? 1 : 0.38

    readonly property bool _solid: kind === "solid"
    readonly property color _ink: _solid ? Theme.ink : (checked ? accent : Theme.text)
    property real _hover: mouse.containsMouse || checked ? 1 : 0
    Behavior on _hover { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

    Item {
        id: body
        anchors.fill: parent
        scale: root.down ? 0.96 : 1
        Behavior on scale { NumberAnimation { duration: Theme.fast; easing.type: Theme.easing } }

        Halo {
            anchors.fill: parent
            radius: bg.radius
            color: root.accent
            strength: root._solid ? 0.45 + 0.35 * root._hover : (root.checked ? 0.55 : 0.25 * root._hover)
            spread: 22
        }
        Rectangle {
            id: bg
            anchors.fill: parent
            radius: root.vertical ? 32 : height / 2
            color: root._solid ? Theme.mix(root.accent, Theme.text, 0.10 * root._hover)
                 : root.kind === "ghost" ? Theme.alpha(root.accent, 0.05 + 0.07 * root._hover)
                 : root.checked ? Theme.mix(Theme.glass, Theme.alpha(root.accent, 0.9), 0.20)
                 : Theme.mix(Theme.glass, Theme.alpha(Theme.text, 0.9), 0.04 + 0.05 * root._hover)
            border.width: root._solid ? 0 : Theme.hairline
            border.color: root.checked ? Theme.alpha(root.accent, 0.85)
                        : Theme.mix(Theme.glassEdge, root.accent, 0.15 + 0.45 * root._hover)
        }

        Row {
            id: row
            visible: !root.vertical
            anchors.centerIn: parent
            spacing: 18
            SIcon {
                visible: root.icon.length > 0
                anchors.verticalCenter: parent.verticalCenter
                name: root.icon
                size: root.iconSize
                color: root._ink
            }
            Text {
                visible: root.text.length > 0
                anchors.verticalCenter: parent.verticalCenter
                text: root.text
                color: root._ink
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: root.textSize
                font.weight: Theme.semibold
            }
        }
        Column {
            visible: root.vertical
            anchors.centerIn: parent
            spacing: 6
            SIcon {
                anchors.horizontalCenter: parent.horizontalCenter
                visible: root.icon.length > 0
                name: root.icon
                size: root.iconSize
                color: root._ink
            }
            Text {
                id: label
                anchors.horizontalCenter: parent.horizontalCenter
                width: Math.min(implicitWidth, root.width - 20)
                horizontalAlignment: Text.AlignHCenter
                text: root.text
                color: root.checked ? root.accent : Theme.textSoft
                textFormat: Text.PlainText
                fontSizeMode: Text.HorizontalFit
                minimumPixelSize: 34
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
            }
        }
    }

    MouseArea {
        id: mouse
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: root.enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
        onClicked: if (!root.autoRepeat) root.clicked()
        onPressed: if (root.autoRepeat) { root.clicked(); repeat.interval = 420; repeat.start() }
        onReleased: { repeat.stop(); root.released() }
        onCanceled: { repeat.stop(); root.released() }
    }
    Timer {
        id: repeat
        repeat: true
        onTriggered: { interval = 110; root.clicked() }
    }

    // ---- tooltip: a bubble under the button, drawn in the studio root so no sibling covers it
    Timer {
        id: tipDelay
        interval: 550
        running: root.tooltip.length > 0 && mouse.containsMouse && !mouse.pressed && root.visible
        onTriggered: tip.show()
    }
    Item {
        id: tip
        visible: false
        z: 1000
        width: tipText.implicitWidth + 48
        height: tipText.implicitHeight + 24
        function host() {
            let it = root.parent, top = root
            while (it) {
                if (it.objectName === "studioRoot")
                    return it
                top = it
                it = it.parent
            }
            return top
        }
        function show() {
            const h = host()
            if (!h || h === root)
                return
            parent = h
            const p = root.mapToItem(h, root.width / 2, root.height + 14)
            x = Math.max(12, Math.min(h.width - width - 12, p.x - width / 2))
            y = p.y + height > h.height - 12 ? root.mapToItem(h, 0, 0).y - height - 14 : p.y
            visible = true
        }
        Connections {
            target: mouse
            function onContainsMouseChanged() { if (!mouse.containsMouse) tip.visible = false }
            function onPressedChanged() { tip.visible = false }
        }
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: Theme.alpha(Theme.sheetBottom, 0.96)
            border.width: Theme.hairline
            border.color: Theme.alpha(root.accent, 0.55)
        }
        Text {
            id: tipText
            anchors.centerIn: parent
            text: root.tooltip
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.caption
            font.weight: Theme.semibold
        }
    }
}
