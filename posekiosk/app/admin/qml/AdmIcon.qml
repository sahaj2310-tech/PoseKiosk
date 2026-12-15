// AdmIcon - line icons of the admin area on the house 48 x 48 grid (round caps, 2.5 strokes, like Posekiosk.Icon).
// Names the Posekiosk module already has (camera, exit, language, check, star, person, persons, ...) are drawn from
// its own path set; the admin adds dashboard, zone, library, studio, courses, settings, data, diagnostics and tools.
import QtQuick
import QtQuick.Shapes
import Posekiosk
import "../../qml/Posekiosk/Icons.js" as Shared

Item {
    id: root

    property string name: ""
    property color color: Theme.text
    property real size: 56
    property real weight: 2.6
    /** Fill the outline (record dot, play triangle). */
    property bool filled: false
    property real angle: 0

    readonly property var paths: ({
        "dashboard": "M8 9a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2z "
                   + "M27 9a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2z "
                   + "M27 25a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2z "
                   + "M8 31a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2z",
        "zone": "M5 39L13 17h22l8 22z M24 32.5a3.5 3.5 0 1 0 0.01 0 M24 9v8",
        "library": "M9 8h8v32H9z M20 8h8v32h-8z M31.5 9.5l7.5 1.8-6.8 29.2-7.5-1.8z",
        "studio": "M24 5.5a4.5 4.5 0 1 0 0.01 0 M24 14.5v13 M24 18l-10 5 M24 18l10-6 M24 27.5l-7 13 M24 27.5l7 13",
        // a whole person standing still, arms down, feet at the bottom of the grid (the calibration figure)
        "standing": "M24 2.5a4.5 4.5 0 1 0 0.01 0 M24 11.5v15.5 M24 15l-6.5 11 M24 15l6.5 11 M24 27l-4.5 18 M24 27l4.5 18",
        "courses": "M17 12h23 M17 24h23 M17 36h23 M8.5 12h0.01 M8.5 24h0.01 M8.5 36h0.01",
        "settings": "M8 14h19 M35 14h5 M31 9.5v9 M8 34h6 M22 34h18 M18 29.5v9",
        "data": "M7 40h34 M12 34V24 M20 34V12 M28 34V19 M36 34V27",
        "diagnostics": "M5 26h8l4.5-10 7 20 5-14 3 4h10.5",
        "lock": "M15 21v-5a9 9 0 0 1 18 0v5 M11 21h26v19H11z M24 28.5v5",
        "power": "M24 6v15 M14.5 11.5a15 15 0 1 0 19 0",
        "play": "M16 10l22 14-22 14z",
        "stop": "M14 14h20v20H14z",
        "record": "M14 24a10 10 0 1 0 20 0a10 10 0 1 0-20 0z",
        "refresh": "M38.5 25A14.5 14.5 0 1 1 34 14.5 M37 7v8h-8",
        "plus": "M24 10v28 M10 24h28",
        "minus": "M10 24h28",
        "copy": "M17 17h21v21H17z M11 31V10h21",
        "trash": "M9 13h30 M19 13V9h10v4 M13 13l2.2 27h17.6L35 13 M20.5 20v13 M27.5 20v13",
        "warn": "M24 7.5L43 40H5z M24 19v10 M24 34.5v0.01",
        "info": "M24 6a18 18 0 1 0 0.01 0 M24 22v12 M24 15v0.01",
        "folder": "M6 15a3 3 0 0 1 3-3h10l4 4h16a3 3 0 0 1 3 3v17a3 3 0 0 1-3 3H9a3 3 0 0 1-3-3z",
        "export": "M24 7v23 M14 20l10 10 10-10 M8 40h32",
        "grid": "M6 37L14 14h20l8 23z M10 25.5h28 M20 14l-2.5 23 M28 14l2.5 23",
        "target": "M24 5v9 M24 34v9 M5 24h9 M34 24h9 M16 24a8 8 0 1 0 16 0a8 8 0 1 0-16 0",
        "up": "M24 37V11 M13 22l11-11 11 11",
        "down": "M24 11v26 M13 26l11 11 11-11",
        "chevron": "M18 9l15 15-15 15",
        "close": "M13 13l22 22 M35 13L13 35",
        "eye": "M4 24s7.5-12 20-12 20 12 20 12-7.5 12-20 12S4 24 4 24z M19 24a5 5 0 1 0 10 0a5 5 0 1 0-10 0",
        "key": "M27 17a9 9 0 1 0 18 0a9 9 0 1 0-18 0 M29 23L9 43 M14 38l5 5 M19 33l4 4",
        "backspace": "M17 11h23v26H17L5 24z M23 18.5l11 11 M34 18.5l-11 11",
        "clock": "M6 24a18 18 0 1 0 36 0a18 18 0 1 0-36 0 M24 13v11l7.5 5",
        "shield": "M24 5l15 6v11c0 10-6.5 17-15 21-8.5-4-15-11-15-21V11z M17 24l5 5 9-10",
        "sound": "M7 18.5h7.5L24 11v26l-9.5-7.5H7z M31 18a8.5 8.5 0 0 1 0 12 M35.5 13a15 15 0 0 1 0 22",
        "ruler": "M7 31L31 7l10 10-24 24z M14 24l4 4 M19 19l3 3 M24 14l4 4",
        "rotate": "M10 21a14.5 14.5 0 0 1 27.4-4 M38 8v9.5h-9.5 M38 27a14.5 14.5 0 0 1-27.4 4 M10 40v-9.5h9.5",
        "sun": "M17 24a7 7 0 1 0 14 0a7 7 0 1 0-14 0 M24 5v5 M24 38v5 M5 24h5 M38 24h5 M10.6 10.6l3.5 3.5 "
             + "M33.9 33.9l3.5 3.5 M10.6 37.4l3.5-3.5 M33.9 14.1l3.5-3.5",
        "flicker": "M6 24c3-9 6-9 9 0s6 9 9 0 6-9 9 0 6 9 9 0",
        "film": "M7 10h34v28H7z M7 17h34 M7 31h34 M14 10v28 M34 10v28",
        "swap": "M9 17h30 M31 9l8 8-8 8 M39 31H9 M17 23l-8 8 8 8",
        "home": "M7 22L24 8l17 14 M12 18v22h24V18"
    })

    readonly property string pathData: paths[name] !== undefined ? paths[name]
                                     : (Shared.paths[name] !== undefined ? Shared.paths[name] : "")

    implicitWidth: size
    implicitHeight: size

    Shape {
        width: 48
        height: 48
        anchors.centerIn: parent
        preferredRendererType: Shape.CurveRenderer
        visible: root.pathData.length > 0
        transform: [
            Scale { origin.x: 24; origin.y: 24; xScale: Math.min(root.width, root.height) / 48; yScale: xScale },
            Rotation { origin.x: 24; origin.y: 24; angle: root.angle }
        ]
        ShapePath {
            strokeColor: root.color
            strokeWidth: root.weight
            fillColor: root.filled ? root.color : "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathSvg { path: root.pathData }
        }
    }
}
