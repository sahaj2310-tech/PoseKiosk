// AdmSpark - a sparkline of recent values (oldest left) with an optional target line and a soft area under the
// curve. `goodAbove` says which side of the target is good (fps: above; latency: below) for the line colour.
import QtQuick
import QtQuick.Shapes
import Posekiosk

Item {
    id: root

    property var values: []
    property real target: NaN
    property bool goodAbove: true
    property real minValue: 0
    property real maxValue: NaN
    property color color: Theme.aqua
    property int capacity: 120

    readonly property real topValue: {
        let m = isNaN(maxValue) ? 0 : maxValue
        if (isNaN(maxValue)) {
            for (let i = 0; i < values.length; i++)
                m = Math.max(m, Number(values[i]))
            if (!isNaN(target))
                m = Math.max(m, target * 1.25)
            m = m <= minValue ? minValue + 1 : m * 1.08
        }
        return m
    }
    function px(i) { return width * (capacity <= 1 ? 1 : (capacity - values.length + i) / (capacity - 1)) }
    function py(v) { return height - (Math.max(minValue, Math.min(topValue, v)) - minValue) / (topValue - minValue) * height }
    readonly property string linePath: {
        if (values.length < 2)
            return ""
        let d = "M" + px(0).toFixed(1) + " " + py(values[0]).toFixed(1)
        for (let i = 1; i < values.length; i++)
            d += " L" + px(i).toFixed(1) + " " + py(values[i]).toFixed(1)
        return d
    }
    readonly property string areaPath: linePath.length === 0 ? ""
        : linePath + " L" + px(values.length - 1).toFixed(1) + " " + height + " L" + px(0).toFixed(1) + " " + height + " Z"

    implicitHeight: 160
    implicitWidth: 600

    Rectangle {
        visible: !isNaN(root.target)
        x: 0
        width: root.width
        y: isNaN(root.target) ? 0 : root.py(root.target)
        height: 2
        color: Theme.alpha(Theme.text, 0.28)
    }
    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        visible: root.linePath.length > 0
        ShapePath {
            strokeColor: "transparent"
            fillGradient: LinearGradient {
                x1: 0; y1: 0; x2: 0; y2: root.height
                GradientStop { position: 0; color: Theme.alpha(root.color, 0.28) }
                GradientStop { position: 1; color: Theme.alpha(root.color, 0.0) }
            }
            PathSvg { path: root.areaPath }
        }
        ShapePath {
            strokeColor: root.color
            strokeWidth: 4
            fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin
            capStyle: ShapePath.RoundCap
            PathSvg { path: root.linePath }
        }
    }
    Rectangle {
        visible: root.values.length > 0
        width: 14
        height: 14
        radius: 7
        color: root.color
        x: root.values.length ? root.px(root.values.length - 1) - 7 : 0
        y: root.values.length ? root.py(root.values[root.values.length - 1]) - 7 : 0
    }
}
