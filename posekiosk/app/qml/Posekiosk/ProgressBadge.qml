// ProgressBadge - progress of something the visitor waits through (the body check, a measurement), shown without a
// percentage: a ring of violet segments filling clockwise around a glyph (a person, a scan ...), a caption under it,
// and a check mark in place of the glyph once `done`. Segments rather than a smooth arc read as "steps being taken",
// and no number invites no judgement.
import QtQuick
import QtQuick.Shapes

Item {
    id: root

    /** 0..1 */
    property real progress: 0
    /** Icon name inside the ring (Icon.qml): "person" (default), "camera", "eye_off" ... */
    property string glyph: "person"
    property string caption: ""
    property bool done: false
    property color color: Theme.violet
    property int segments: 16
    /** Ring diameter; the caption goes below it. */
    property real size: 280

    readonly property real _p: done ? 1 : Math.max(0, Math.min(1, progress))
    readonly property int _lit: Math.round(_p * segments)

    implicitWidth: Math.max(size, captionText.visible ? Math.min(captionText.implicitWidth, size * 3) : 0)
    implicitHeight: size + (captionText.visible ? Theme.s3 + captionText.implicitHeight : 0)

    Item {
        id: ring
        width: root.size
        height: root.size
        anchors.horizontalCenter: parent.horizontalCenter
        readonly property real thick: Math.max(10, root.size * 0.07)
        readonly property real r: root.size / 2 - thick / 2
        readonly property real step: 360 / Math.max(1, root.segments)
        readonly property real gapDeg: Math.min(step * 0.4, (Theme.s1 + thick) / r * 180 / Math.PI)

        // dark glass under the ring: the badge sits on the live picture (a bright wall made the glyph unreadable)
        Rectangle {
            anchors.centerIn: parent
            width: root.size + Theme.s2
            height: width
            radius: width / 2
            color: Theme.alpha(Theme.ink, 0.62)
        }
        Rectangle {
            anchors.centerIn: parent
            width: root.size - 2 * ring.thick - Theme.s2
            height: width
            radius: width / 2
            color: Theme.alpha(root.color, root.done ? 0.22 : 0.10)
            Behavior on color { ColorAnimation { duration: Theme.normal } }
        }
        Repeater {
            model: root.segments
            Shape {
                id: segment
                required property int index
                readonly property bool lit: index < root._lit
                anchors.fill: parent
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: segment.lit ? root.color : Theme.edge
                    strokeWidth: ring.thick
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    PathAngleArc {
                        centerX: ring.width / 2; centerY: ring.height / 2; radiusX: ring.r; radiusY: ring.r
                        startAngle: -90 + index * ring.step + ring.gapDeg / 2
                        sweepAngle: Math.max(1, ring.step - ring.gapDeg)
                    }
                }
            }
        }
        Icon {
            anchors.centerIn: parent
            size: root.size * 0.42
            name: root.done ? "check" : root.glyph
            color: root.done ? Theme.text : root.color
        }
    }

    // the caption on a glass pill (it reads over the picture and over a limb passing behind it)
    Rectangle {
        visible: captionText.visible
        x: captionText.x - Theme.s2
        y: captionText.y - Theme.s1
        width: captionText.width + 2 * Theme.s2
        height: captionText.height + 2 * Theme.s1
        radius: Math.min(height / 2, Theme.radiusMd)
        color: Theme.alpha(Theme.ink, 0.62)
    }
    Text {
        id: captionText
        visible: root.caption.length > 0
        anchors.top: ring.bottom
        anchors.topMargin: Theme.s3
        anchors.horizontalCenter: parent.horizontalCenter
        // The caption is an instruction-size line (never shrunk); it may be wider than the ring (one word that does
        // not fit wraps nowhere - "Measuring" ran past the box it was given and over the body without a backing).
        width: Math.min(implicitWidth, Math.max(root.width, root.size * 1.4, longestWord.width + 2))
        text: root.caption
        color: root.done ? Theme.text : Theme.textSoft
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textMd
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        elide: Text.ElideRight
        lineHeight: Theme.leadingTight
    }
    TextMetrics {
        id: longestWord
        font.family: Theme.fontFamily
        font.weight: Theme.semibold
        font.pixelSize: Theme.textMd
        text: {
            const words = root.caption.split(/\s+/)
            let w = ""
            for (let i = 0; i < words.length; i++)
                if (words[i].length > w.length)
                    w = words[i]
            return w
        }
    }
}
