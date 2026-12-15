// StarRow - 1-3 stars for an exercise result, or 1-5 for the satisfaction survey. Earned stars pop in one after
// another (amber, with a soft glow); the rest stay as outlines. With interactive: true every star is a dwell / tap
// target: hovering previews the rating, completing a dwell (or a tap) emits selected(n) and sets `value`.
import QtQuick
import QtQuick.Shapes

Item {
    id: root

    /** Earned stars (0..count); fractions fill partially. */
    property real value: 0
    property int count: 3
    property bool interactive: false
    property real starSize: 180
    property real spacing: Theme.s5
    property color color: Theme.amber
    property int dwellMs: Theme.dwellMs

    signal selected(int stars)

    implicitWidth: count * starSize + (count - 1) * spacing
    implicitHeight: starSize

    /** Rating previewed by the hovering cursor (0 = none). */
    property int _preview: 0
    readonly property real _shownValue: _preview > 0 ? _preview : value

    Row {
        anchors.centerIn: parent
        spacing: root.spacing
        Repeater {
            model: root.count
            Item {
                id: cell
                required property int index
                readonly property real fill: Math.max(0, Math.min(1, root._shownValue - index))
                width: root.starSize
                height: root.starSize

                property real pop: fill > 0 ? 1 : 0
                Behavior on pop {
                    SequentialAnimation {
                        PauseAnimation { duration: root._preview > 0 ? 0 : cell.index * 140 }
                        NumberAnimation { duration: Theme.slow; easing.type: Easing.OutBack; easing.overshoot: 2.2 }
                    }
                }

                Shape {
                    id: starShape
                    anchors.centerIn: parent
                    width: 48
                    height: 48
                    scale: root.starSize / 48 * (0.9 + 0.1 * cell.pop) * (area.hovered ? 1.14 : 1)
                    preferredRendererType: Shape.CurveRenderer
                    Behavior on scale { NumberAnimation { duration: Theme.fast } }
                    readonly property string star: "M24 3.5l6 14.1 15.3 1.3-11.6 10 3.5 14.9L24 35.9l-13.2 7.9 3.5-14.9-11.6-10 15.3-1.3z"
                    // Glow.
                    ShapePath {
                        strokeColor: Theme.alpha(root.color, 0.22 * cell.pop)
                        strokeWidth: 6
                        joinStyle: ShapePath.RoundJoin
                        fillColor: "transparent"
                        PathSvg { path: starShape.star }
                    }
                    // Outline (an empty star reads as "still to earn": full-strength muted edge, a faint amber body).
                    ShapePath {
                        strokeColor: Theme.mix(Theme.muted, root.color, cell.pop)
                        strokeWidth: 2.2
                        joinStyle: ShapePath.RoundJoin
                        fillColor: Theme.alpha(root.color, 0.08 * (1 - cell.pop))
                        PathSvg { path: starShape.star }
                    }
                }
                // Filled body, clipped from the left for fractional values.
                Item {
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: parent.width * (cell.fill >= 0.999 ? 1 : cell.fill)
                    clip: cell.fill < 0.999
                    visible: cell.fill > 0
                    Shape {
                        width: 48
                        height: 48
                        x: (root.starSize - 48) / 2
                        y: (root.starSize - 48) / 2
                        scale: starShape.scale
                        opacity: cell.pop
                        preferredRendererType: Shape.CurveRenderer
                        ShapePath {
                            strokeColor: root.color
                            strokeWidth: 2.2
                            joinStyle: ShapePath.RoundJoin
                            fillGradient: LinearGradient {
                                x1: 24; y1: 4; x2: 24; y2: 44
                                GradientStop { position: 0.0; color: Theme.mix(root.color, Theme.text, 0.35) }
                                GradientStop { position: 1.0; color: root.color }
                            }
                            PathSvg { path: starShape.star }
                        }
                    }
                }

                DwellArea {
                    id: area
                    anchors.fill: parent
                    visible: root.interactive
                    enabled: root.interactive
                    dwellMs: root.dwellMs
                    onHoveredChanged: {
                        if (hovered)
                            root._preview = cell.index + 1
                        else if (root._preview === cell.index + 1)
                            root._preview = 0
                    }
                    onChosen: {
                        root.value = cell.index + 1
                        root._preview = 0
                        root.selected(cell.index + 1)
                    }
                }
                RingArc {
                    visible: root.interactive && area.progress > 0.002
                    anchors.centerIn: parent
                    width: root.starSize * 1.18
                    height: width
                    thickness: 8
                    progress: area.progress
                    color: root.color
                    trackVisible: false
                    capDot: false
                }
            }
        }
    }
}
