// TopBar - the crown (zone A): small wordmark at the very top (brand only, so it may sit in the top 6 %), the
// exercise title below it and a row of step dots (done = filled, current = a glowing pill, future = quiet dots).
// A `trailing` slot on the right takes a timer or a badge (at most `trailingRoom` wide, so that the title keeps half of
// the bar). Title changes cross-fade with a short rise.
import QtQuick

Item {
    id: root

    property string title: ""
    property string subtitle: ""
    /** Current step, 0-based. */
    property int step: 0
    property int steps: 0
    property color accent: Theme.aqua
    property bool showWordmark: true
    /** Items placed at the right end of the title line (timer, badge...). */
    default property alias trailing: trailingArea.data

    implicitWidth: Theme.canvasWidth
    implicitHeight: Theme.zoneA

    readonly property real _side: Theme.margin + Theme.inset
    /** Width the trailing items may take beside the title while it keeps half of the bar. Player badges show their
     *  nicknames only when they fit in it (PlayerBadge.maxWidth): two badges with nicknames on the tower's crown
     *  left the title 170 units, too few for "무엇을 해 볼까요?" in two lines. */
    readonly property real trailingRoom: Math.max(0, 0.5 * (root.width - 2 * root._side) - Theme.s5)

    Wordmark {
        id: mark
        // A short crown (re-flowed portrait screens) keeps the title and the step dots; the plinth still shows the brand.
        visible: root.showWordmark && root.height >= 400
        x: root._side
        y: Theme.s6 - Theme.s2
        size: Theme.textSm
    }

    // Title with cross-fade. One line, shrinking down to textMd; a title that still does not fit (an English title
    // beside a player badge) breaks into two lines instead of being cut off.
    TextMetrics {
        id: oneLine
        font.family: Theme.fontFamily
        font.weight: Theme.black
        font.pixelSize: Theme.textMd
        font.letterSpacing: Theme.tracking(Theme.textMd)
        text: titleBox.shownTitle
    }
    Item {
        id: titleBox
        x: root._side
        width: root.width - 2 * root._side - (trailingArea.childrenRect.width > 0 ? trailingArea.childrenRect.width + Theme.s5 : 0)
        // Laid out from the bottom edge (dots, then title) so the bar works at any height; never above the wordmark.
        y: Math.max(mark.visible ? mark.y + mark.height + Theme.s2 : Theme.s4,
                    root.height - Theme.s6 - (root.steps > 1 ? 22 + Theme.s3 : 0) - height)
        readonly property bool twoLines: oneLine.advanceWidth > width + 1
        height: twoLines ? Math.round(Theme.textMd * 2.16) : Theme.textLg * 1.15

        property string shownTitle: root.title
        property real reveal: 1
        Connections {
            target: root
            function onTitleChanged() { titleSwap.restart() }
        }
        SequentialAnimation {
            id: titleSwap
            NumberAnimation { target: titleBox; property: "reveal"; to: 0; duration: Theme.fast; easing.type: Theme.easingIn }
            ScriptAction { script: titleBox.shownTitle = root.title }
            NumberAnimation { target: titleBox; property: "reveal"; to: 1; duration: Theme.slow; easing.type: Theme.easing }
        }

        Text {  // one line
            visible: !titleBox.twoLines
            width: parent.width
            y: (1 - titleBox.reveal) * 30
            opacity: titleBox.reveal
            text: titleBox.shownTitle
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: Theme.textLg
            font.letterSpacing: Theme.tracking(Theme.textLg)
            renderType: Text.CurveRendering
            elide: Text.ElideRight
            fontSizeMode: Text.HorizontalFit
            minimumPixelSize: Theme.textMd
        }
        Text {  // two lines, bottom-aligned on the step dots
            visible: titleBox.twoLines
            width: parent.width
            height: parent.height
            y: (1 - titleBox.reveal) * 30
            opacity: titleBox.reveal
            text: titleBox.shownTitle
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.black
            font.pixelSize: Theme.textMd
            font.letterSpacing: Theme.tracking(Theme.textMd)
            renderType: Text.CurveRendering
            verticalAlignment: Text.AlignBottom
            lineHeight: 0.98
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            // no elide: an elided title stopped shrinking ("Cross-body shoulder str..." in English); Fit shrinks it
            fontSizeMode: Text.Fit
            minimumPixelSize: Theme.textSm
        }
    }

    Item {
        id: trailingArea
        anchors.right: parent.right
        anchors.rightMargin: root._side
        anchors.verticalCenter: titleBox.verticalCenter
        width: childrenRect.width
        height: childrenRect.height
    }

    Row {
        id: dots
        x: root._side
        anchors.top: titleBox.bottom
        anchors.topMargin: Theme.s3
        spacing: Theme.s2
        visible: root.steps > 1
        Repeater {
            model: root.steps
            Rectangle {
                required property int index
                readonly property bool isCurrent: index === root.step
                anchors.verticalCenter: parent.verticalCenter
                width: isCurrent ? 72 : 22
                height: 22
                radius: 11
                color: index <= root.step ? root.accent : Theme.track
                opacity: index < root.step ? 0.65 : 1
                Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
                Behavior on color { ColorAnimation { duration: Theme.normal } }
                Halo {
                    visible: parent.isCurrent
                    anchors.fill: parent
                    radius: parent.radius
                    color: root.accent
                    spread: 22
                }
            }
        }
    }
    Text {
        visible: root.subtitle.length > 0
        anchors.left: dots.visible ? dots.right : titleBox.left
        anchors.leftMargin: dots.visible ? Theme.s4 : 0
        anchors.verticalCenter: dots.visible ? dots.verticalCenter : undefined
        anchors.top: dots.visible ? undefined : titleBox.bottom
        text: root.subtitle
        color: Theme.muted
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textSm
    }
}
