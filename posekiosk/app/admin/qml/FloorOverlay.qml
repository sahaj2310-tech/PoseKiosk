// FloorOverlay - the floor grid and the play-zone outline, projected through the camera model (Admin.camera.grid,
// image pixels of the unmirrored camera frame), drawn over a MirrorView so the operator can judge the calibration:
// with a good fit the lines lie flat on the real floor. Place it as an overlay child of the MirrorView.
import QtQuick
import QtQuick.Shapes
import Posekiosk

Item {
    id: root

    /** The MirrorView this overlay is a child of. */
    property Item view: null
    /** {width, height, minor: [[[u, v]...]], major: [...], zone: [...], labels: [{metres, u, v}]}. */
    property var grid: ({})
    property bool showGrid: true
    property bool showZone: true
    property color gridColor: Theme.aqua
    property color zoneColor: Theme.amber

    anchors.fill: parent

    // image px of the grid's camera -> px of the video the view shows
    readonly property real sx: view && grid && grid.width > 0 ? view.sourceWidth / grid.width : 1
    readonly property real sy: view && grid && grid.height > 0 ? view.sourceHeight / grid.height : 1
    readonly property rect cr: view ? view.contentRect : Qt.rect(0, 0, 0, 0)
    readonly property rect sr: view ? view.sourceRect : Qt.rect(0, 0, 0, 0)

    function pt(p) {
        const m = root.view.mapFromSource(p[0] * root.sx, p[1] * root.sy)
        return (m.x - root.cr.x).toFixed(1) + " " + (m.y - root.cr.y).toFixed(1)
    }
    function svg(runs) {
        if (!root.view || !runs || runs.length === 0)
            return ""
        // depend on the view's geometry so the path follows framing and resizing
        const dep = root.cr.width + root.cr.height + root.sr.x + root.sr.width
        let d = ""
        for (let i = 0; i < runs.length; i++) {
            const run = runs[i]
            if (!run || run.length < 2)
                continue
            d += "M" + pt(run[0])
            for (let j = 1; j < run.length; j++)
                d += " L" + pt(run[j])
            d += " "
        }
        return dep >= 0 ? d : d
    }
    readonly property string minorPath: showGrid ? svg(grid.minor) : ""
    readonly property string majorPath: showGrid ? svg(grid.major) : ""
    readonly property string zonePath: showZone ? svg(grid.zone) : ""

    Shape {
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: Theme.alpha(root.gridColor, 0.22)
            strokeWidth: 2
            fillColor: "transparent"
            PathSvg { path: root.minorPath }
        }
        ShapePath {
            strokeColor: Theme.alpha(root.gridColor, 0.55)
            strokeWidth: 3
            fillColor: "transparent"
            PathSvg { path: root.majorPath }
        }
        ShapePath {
            strokeColor: Theme.alpha(root.zoneColor, 0.95)
            strokeWidth: 6
            fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin
            PathSvg { path: root.zonePath }
        }
    }
    Repeater {
        model: root.showGrid && root.view && root.grid.labels ? root.grid.labels : []
        Rectangle {
            required property var modelData
            readonly property point p: {
                const dep = root.cr.width + root.sr.x
                const m = root.view.mapFromSource(modelData.u * root.sx, modelData.v * root.sy)
                return Qt.point(m.x - root.cr.x + dep * 0, m.y - root.cr.y)
            }
            visible: p.x > -10 && p.y > 10 && p.x < root.width + 10 && p.y < root.height - 10
            x: Math.max(8, Math.min(root.width - width - 8, p.x + 10))
            y: p.y - height / 2
            width: lbl.implicitWidth + 24
            height: lbl.implicitHeight + 8
            radius: height / 2
            color: Theme.alpha(Theme.ink, 0.72)
            AdmText {
                id: lbl
                anchors.centerIn: parent
                role: "caption"
                tabular: true
                text: modelData.metres + " m"
                color: Theme.mix(Theme.text, root.gridColor, 0.4)
            }
        }
    }
}
