// ScoreRing - live match percentage: a thick luminous arc coloured by Theme.scoreColor with the number counting
// inside (tabular figures, up to 320 px). Crossing `pulseAt` upward sends one expanding ring. With known: false
// (the engine cannot see well enough) the arc and number fade out and a calm eye-off glyph takes their place:
// a number is never shown without evidence.
//
// compact: a pill (Theme.pillHeight tall) with a small dial, the percentage and, when holdSeconds >= 0, the hold
// seconds left - for a per-player cell or a crowded crown where the full ring does not fit.
import QtQuick

Item {
    id: root

    /** Score 0..1. */
    property real value: 0
    property string label: Theme.tr("score.label")
    property bool known: true
    /** The pill form (see above). */
    property bool compact: false
    /** Seconds of the hold still to go (compact form only); < 0 hides them. */
    property real holdSeconds: -1
    /** Upward crossing of this score fires pulse(); <= 0 disables. */
    property real pulseAt: 0.85
    property string pulseTone: ""
    property real thickness: Math.max(20, Math.min(width, height) * 0.07)

    /** The displayed (counting) value. */
    readonly property real shown: counter.value
    readonly property color color: Theme.scoreColor(shown)

    Smoother {
        id: counter
        target: Math.max(0, Math.min(1, root.value))
        tau: 0.16
    }

    implicitWidth: compact ? pillRow.implicitWidth + 2 * Theme.s3 : 600
    implicitHeight: compact ? Theme.pillHeight : 600

    property real _last: value
    property double _lastPulse: 0
    onValueChanged: {
        if (pulseAt > 0 && known && value >= pulseAt && _last < pulseAt && Date.now() - _lastPulse > 1500)
            pulse()
        _last = value
    }

    /** One expanding success ring (and the optional tone). */
    function pulse() {
        _lastPulse = Date.now()
        pulseAnim.restart()
        Theme.tone(pulseTone)
    }

    readonly property real _d: Math.min(width, height)
    readonly property real _inner: _d - 2 * thickness

    // ------------------------------------------------------------------------------------------- compact pill
    Item {
        id: pill
        visible: root.compact
        anchors.fill: parent
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.glassTop }
                GradientStop { position: 1.0; color: Theme.glassBottom }
            }
            border.width: Theme.hairline
            border.color: Theme.mix(Theme.edge, root.color, root.known ? 0.5 : 0)
        }
        Row {
            id: pillRow
            anchors.verticalCenter: parent.verticalCenter
            x: Theme.s3
            spacing: Theme.s3
            Item {
                width: pill.height - 2 * Theme.s2
                height: width
                anchors.verticalCenter: parent.verticalCenter
                RingArc {
                    anchors.fill: parent
                    thickness: 12
                    progress: root.known ? root.shown : 0
                    color: root.color
                    glow: false
                }
                Icon {
                    anchors.centerIn: parent
                    visible: !root.known
                    size: parent.width * 0.5
                    name: "eye_off"
                    color: Theme.muted
                }
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: root.known ? Math.round(root.shown * 100) + "%" : "–"
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.features: Theme.tabular
                font.pixelSize: Theme.textLg * 0.9
                renderType: Text.CurveRendering
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                visible: root.holdSeconds >= 0
                text: "· " + Math.ceil(Math.max(0, root.holdSeconds)) + Theme.tr("unit.seconds")
                color: Theme.amber
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.semibold
                font.features: Theme.tabular
                font.pixelSize: Theme.textMd
            }
        }
    }

    Item {
        id: full
        visible: !root.compact
        anchors.fill: parent

    Rectangle {
        anchors.centerIn: parent
        width: root._inner - 4
        height: width
        radius: width / 2
        color: Theme.alpha(Theme.ink, 0.62)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.text, 0.05)
    }

    RingArc {
        anchors.centerIn: parent
        width: root._d
        height: root._d
        thickness: root.thickness
        progress: root.shown
        color: root.color
        opacity: root.known ? 1 : 0.25
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }

    Rectangle {
        id: pulseRing
        anchors.centerIn: parent
        width: root._d
        height: width
        radius: width / 2
        color: "transparent"
        border.width: root.thickness * 0.5
        border.color: root.color
        opacity: 0
    }
    ParallelAnimation {
        id: pulseAnim
        NumberAnimation { target: pulseRing; property: "scale"; from: 1.0; to: 1.38; duration: 760; easing.type: Easing.OutCubic }
        NumberAnimation { target: pulseRing; property: "opacity"; from: 0.85; to: 0.0; duration: 760; easing.type: Easing.OutQuad }
    }

    Item {
        id: readout
        anchors.centerIn: parent
        width: root._inner * 0.84
        height: number.height + (caption.visible ? caption.height : 0)
        opacity: root.known ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }

        Item {
            id: number
            width: parent.width
            height: digits.font.pixelSize * 0.86
            // Digits are centred optically: the % sign hangs off the right of the number.
            Text {
                id: digits
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.horizontalCenterOffset: -percent.width * 0.32
                anchors.verticalCenter: parent.verticalCenter
                text: Math.round(root.shown * 100)
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.black
                font.features: Theme.tabular
                readonly property real px: Math.min(Theme.numeral, root._inner * (text.length > 2 ? 0.4 : 0.52))
                font.pixelSize: px
                font.letterSpacing: -0.03 * px
                renderType: Text.CurveRendering
            }
            Text {
                id: percent
                anchors.left: digits.right
                anchors.leftMargin: digits.font.pixelSize * 0.03
                anchors.top: digits.top
                anchors.topMargin: digits.font.pixelSize * 0.2
                text: "%"
                color: root.color
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.semibold
                font.pixelSize: Math.max(Theme.textSm, digits.font.pixelSize * 0.3)
                renderType: Text.CurveRendering
            }
        }
        Text {
            id: caption
            anchors.top: number.bottom
            anchors.horizontalCenter: parent.horizontalCenter
            visible: root.label.length > 0
            text: root.label
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.weight: Theme.semibold
            font.pixelSize: Theme.textSm
            width: Math.min(implicitWidth, parent.width)
            elide: Text.ElideRight
        }
    }

    Icon {
        anchors.centerIn: parent
        size: root._inner * 0.38
        name: "eye_off"
        color: Theme.muted
        opacity: root.known ? 0 : 1
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
    }
    }
}
