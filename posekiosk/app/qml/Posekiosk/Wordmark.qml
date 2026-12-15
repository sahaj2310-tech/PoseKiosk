// Wordmark - the POSEKIOSK logotype: heavy, widely tracked capitals with a luminous aqua dot sitting on the baseline.
// Press and hold it for `holdMs` (3 s, touch / mouse) to emit adminRequested(); a thin line fills under it while held.
// `align` ("left" | "center" | "right") places the word and the tagline inside a wordmark wider than its content.
import QtQuick

Item {
    id: root

    property real size: Theme.textMd
    property color color: Theme.text
    property color accent: Theme.aqua
    property bool showTagline: false
    property int holdMs: 3000
    property string align: "left"

    signal adminRequested()

    readonly property real _letterSpacing: size * 0.16
    readonly property real _taglineSize: Math.max(Theme.textSm, size * 0.42)

    implicitWidth: Math.max(row.implicitWidth, tagline.visible ? tagline.implicitWidth : 0)
    implicitHeight: row.implicitHeight + (tagline.visible ? tagline.implicitHeight + Theme.s1 : 0)

    function _x(w) { return align === "center" ? (width - w) / 2 : align === "right" ? width - w : 0 }

    Row {
        id: row
        x: root._x(width)
        // Text adds the letter spacing after the last letter too: take it back so the dot sits at the house gap.
        spacing: root.size * 0.10 - root._letterSpacing
        Text {
            id: word
            text: Theme.tr("brand.name")
            color: root.color
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: root.size
            font.letterSpacing: root._letterSpacing
            renderType: root.size >= Theme.textLg ? Text.CurveRendering : Text.QtRendering
        }
        Rectangle {
            id: dot
            objectName: "wordmarkDot"
            width: root.size * 0.2
            height: width
            radius: width / 2
            anchors.bottom: word.baseline
            color: root.accent
            Halo { anchors.fill: parent; radius: parent.radius; color: root.accent; spread: root.size * 0.25; strength: 1 }
        }
    }
    Text {
        id: tagline
        objectName: "wordmarkTagline"
        visible: root.showTagline
        x: root._x(implicitWidth)
        anchors.top: row.bottom
        anchors.topMargin: Theme.s1
        text: Theme.tr("brand.tagline")
        color: Theme.muted
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: root._taglineSize
        font.letterSpacing: root._taglineSize * 0.08
    }

    // Admin entry: press and hold.
    Rectangle {
        anchors.top: row.bottom
        anchors.topMargin: Theme.s1
        x: row.x
        height: 4
        radius: 2
        color: root.accent
        width: row.width * holdProgress.value
        visible: holdProgress.value > 0
        QtObject {
            id: holdProgress
            property real value: 0
        }
    }
    NumberAnimation {
        id: holdAnim
        target: holdProgress
        property: "value"
        from: 0
        to: 1
        duration: root.holdMs
        onFinished: {
            holdProgress.value = 0
            root.adminRequested()
        }
    }
    TapHandler {
        gesturePolicy: TapHandler.WithinBounds
        longPressThreshold: root.holdMs / 1000
        onPressedChanged: {
            if (pressed) {
                holdAnim.restart()
            } else {
                holdAnim.stop()
                holdProgress.value = 0
            }
        }
    }
}
