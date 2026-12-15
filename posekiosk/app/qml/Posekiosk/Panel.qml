// Panel - violet glass card: vertical glass gradient, a lighter edge, light falling on the top of the glass and an
// optional luminous accent edge with a soft halo. Children go into the padded content area.
import QtQuick

Item {
    id: root

    property real radius: Theme.radius
    property real padding: Theme.pad
    /** Accent glow colour; transparent = none. */
    property color accent: "transparent"
    /** 0..1 strength of the accent edge and halo. */
    property real accentStrength: 1.0
    property color topColor: Theme.glassTop
    property color bottomColor: Theme.glassBottom
    /** The panel's edge carries meaning (where the card ends): Theme.edge, not the decorative line colour. */
    property color borderColor: Theme.edge

    default property alias content: contentArea.data
    readonly property alias contentItem: contentArea

    implicitWidth: 2 * padding + (contentArea.children.length > 0 ? contentArea.children[0].implicitWidth : 0)
    implicitHeight: 2 * padding + (contentArea.children.length > 0 ? contentArea.children[0].implicitHeight : 0)

    readonly property bool _hasAccent: accent.a > 0.001

    Halo {
        anchors.fill: parent
        radius: root.radius
        color: root.accent
        strength: root._hasAccent ? 0.7 * root.accentStrength : 0
        spread: 36
    }

    Rectangle {
        anchors.fill: parent
        radius: root.radius
        gradient: Gradient {
            GradientStop { position: 0.0; color: root.topColor }
            GradientStop { position: 1.0; color: root.bottomColor }
        }
        border.width: Theme.hairline
        border.color: root._hasAccent ? Theme.mix(root.borderColor, root.accent, 0.55 * root.accentStrength) : root.borderColor
    }

    // Soft light falling on the top of the glass (a band that fades out by a third of the height) ...
    Rectangle {
        visible: Theme.sheen.a > 0
        anchors.fill: parent
        anchors.margins: Theme.hairline
        radius: Math.max(0, root.radius - Theme.hairline)
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.alpha(Theme.sheen, Theme.sheen.a * 0.45) }
            GradientStop { position: Math.min(0.35, 160 / Math.max(1, root.height)); color: "transparent" }
        }
    }
    // ... and a bright hairline where it catches the edge.
    Rectangle {
        x: root.radius
        y: Theme.hairline
        width: Math.max(0, root.width - 2 * root.radius)
        height: Theme.hairline
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.5; color: Theme.sheen }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }

    Item {
        id: contentArea
        anchors.fill: parent
        anchors.margins: root.padding
    }
}
