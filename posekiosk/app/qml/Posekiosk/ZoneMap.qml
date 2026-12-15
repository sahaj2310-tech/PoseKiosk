// ZoneMap - small top-down floor diagram for the attract / approach / join screens: the kiosk at the top edge with
// the camera's field of view fanning out, a metre grid, the play zone, an optional pulsing footprint target and one
// dot per person in view (players in their colour with their slot number, bystanders as hollow grey dots, people
// outside the zone faded).
//
// people: [{trackId, slot, engaged, inZone, x, z}] in metres (Kiosk.people). x is lateral (+x = the visitor's left
// when facing the kiosk), z the distance from the kiosk (the sign is ignored, so world z < 0 works too).
// zone: {xMin, xMax, zMin, zMax} in the same units. Shown mirrored by default, like the visitor's image.
import QtQuick
import QtQuick.Shapes

Item {
    id: root

    property var people: []
    property var zone: ({ "xMin": -0.8, "xMax": 0.8, "zMin": 1.6, "zMax": 2.8 })
    /** Footprint target {x, z}, or null. */
    property var target: null
    property bool mirrored: true
    /** Lateral metres shown across the map. */
    property real extentX: 4.0
    /** Farthest distance shown, metres. */
    property real depthMax: 3.6
    property real hfovDeg: 90
    property int maxDots: 8
    property color accent: Theme.aqua
    /** Track id of the visitor the screen speaks to ("you"): drawn as a filled aqua dot labelled approach.you;
        -1 = nobody in particular. */
    property int youTrackId: -1

    implicitWidth: 1217
    implicitHeight: 820

    readonly property real _pad: Theme.s5
    readonly property real _top: Theme.s6 + Theme.s2
    readonly property real _s: Math.max(1, Math.min((width - 2 * _pad) / extentX, (height - _top - _pad) / depthMax))
    readonly property real _cx: width / 2

    function mapX(x) { return _cx + (mirrored ? -x : x) * _s }
    function mapZ(z) { return _top + Math.abs(z) * _s }
    function _zoneVal(a, b) { return zone ? (zone[a] !== undefined ? zone[a] : zone[b]) : 0 }
    readonly property real _zx0: Math.min(mapX(_zoneVal("xMin", "x_min")), mapX(_zoneVal("xMax", "x_max")))
    readonly property real _zx1: Math.max(mapX(_zoneVal("xMin", "x_min")), mapX(_zoneVal("xMax", "x_max")))
    readonly property real _zy0: Math.min(mapZ(_zoneVal("zMin", "z_min")), mapZ(_zoneVal("zMax", "z_max")))
    readonly property real _zy1: Math.max(mapZ(_zoneVal("zMin", "z_min")), mapZ(_zoneVal("zMax", "z_max")))

    Panel {
        anchors.fill: parent
        padding: 0
    }

    Item {
        id: map
        anchors.fill: parent
        clip: true

        // Camera field of view.
        Shape {
            id: fov
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            readonly property real reach: root.depthMax * root._s * 1.1
            readonly property real spreadX: Math.tan(root.hfovDeg / 2 * Math.PI / 180) * reach
            ShapePath {
                strokeColor: "transparent"
                fillGradient: LinearGradient {
                    x1: root._cx; y1: root._top; x2: root._cx; y2: root._top + root.depthMax * root._s
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.text, 0.10) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.text, 0.015) }
                }
                startX: root._cx; startY: root._top
                PathLine { x: root._cx - fov.spreadX; y: root._top + fov.reach }
                PathLine { x: root._cx + fov.spreadX; y: root._top + fov.reach }
                PathLine { x: root._cx; y: root._top }
            }
        }

        // Metre grid.
        Repeater {
            model: Math.floor(root.depthMax)
            Rectangle {
                required property int index
                x: root._pad
                width: root.width - 2 * root._pad
                y: root.mapZ(index + 1)
                height: 2
                color: Theme.alpha(Theme.muted, 0.10)
            }
        }
        Repeater {
            model: Math.floor(root.extentX / 2) * 2 + 1
            Rectangle {
                required property int index
                readonly property int m: index - Math.floor(root.extentX / 2)
                x: root.mapX(m) - 1
                width: 2
                y: root._top
                height: root.height - root._top - Theme.s3
                color: Theme.alpha(Theme.muted, m === 0 ? 0.14 : 0.07)
            }
        }

        // Play zone.
        Rectangle {
            x: root._zx0
            y: root._zy0
            width: root._zx1 - root._zx0
            height: root._zy1 - root._zy0
            radius: Theme.s3
            color: Theme.alpha(root.accent, 0.08)
            border.width: 4
            border.color: Theme.alpha(root.accent, 0.75)
        }

        // Footprint target.
        Item {
            id: footprint
            visible: root.target !== null && root.target !== undefined
            x: visible ? root.mapX(Number(root.target.x) || 0) : 0
            y: visible ? root.mapZ(Number(root.target.z) || 0) : 0
            Behavior on x { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
            Behavior on y { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

            Rectangle {
                id: ripple
                anchors.centerIn: parent
                width: 150
                height: 150
                radius: 75
                color: "transparent"
                border.width: 5
                border.color: root.accent
                SequentialAnimation {
                    // only while the map is on screen (a hidden or faded-out map costs no frames)
                    running: footprint.visible && root.visible && root.opacity > 0.01
                    loops: Animation.Infinite
                    ParallelAnimation {
                        NumberAnimation { target: ripple; property: "scale"; from: 0.55; to: 1.25; duration: 1600; easing.type: Easing.OutCubic }
                        NumberAnimation { target: ripple; property: "opacity"; from: 0.9; to: 0.0; duration: 1600; easing.type: Easing.OutQuad }
                    }
                    PauseAnimation { duration: 400 }
                }
            }
            // The footprints to stand on (two staggered soles, toes toward the kiosk).
            Icon {
                anchors.centerIn: parent
                size: 112
                name: "footprints"
                color: root.accent
            }
        }

        // People.
        Repeater {
            model: root.maxDots
            Item {
                id: dot
                required property int index
                readonly property var p: root.people && index < root.people.length ? root.people[index] : null
                readonly property bool you: p !== null && root.youTrackId >= 0 && p.trackId === root.youTrackId
                readonly property bool player: p !== null && (you || p.engaged === true || (p.slot !== undefined && p.slot >= 0 && p.engaged !== false))
                readonly property int slot: p !== null && p.slot !== undefined && p.slot !== null ? p.slot : -1
                readonly property color tint: you ? Theme.aqua : player ? Theme.playerColor(slot) : Theme.muted
                z: you ? 1 : 0
                visible: p !== null
                x: sx.value
                y: sy.value
                // Outside the zone a dot is dimmed - except the visitor the screen speaks to: at 45 % their "You" pill
                // lost its contrast and the zone's edge showed through it.
                opacity: p && p.inZone === false && !you ? 0.45 : 1
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }
                Smoother { id: sx; target: dot.p ? root.mapX(Number(dot.p.x) || 0) : root._cx; tau: 0.1 }
                Smoother { id: sy; target: dot.p ? root.mapZ(Number(dot.p.z) || 0) : root._top; tau: 0.1 }
                // A newly seen person appears in place instead of sliding in from elsewhere.
                property bool _had: false
                function _jump() { sx.snap(); sy.snap() }
                onPChanged: {
                    if (!_had && p !== null)
                        Qt.callLater(_jump)
                    _had = p !== null
                }

                Halo {
                    visible: dot.player
                    anchors.centerIn: parent
                    width: 76
                    height: 76
                    radius: 38
                    color: dot.tint
                    spread: 36
                }
                Rectangle {
                    anchors.centerIn: parent
                    width: dot.player ? 76 : 48
                    height: width
                    radius: width / 2
                    color: dot.player ? dot.tint : "transparent"
                    border.width: dot.player ? 0 : 6
                    border.color: dot.tint
                    Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
                }
                Text {
                    visible: dot.player && dot.slot >= 0 && !dot.you
                    anchors.centerIn: parent
                    text: dot.slot + 1
                    color: Theme.ink
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.weight: Theme.black
                    font.pixelSize: Theme.textSm
                }
                // "You": a label pill under the visitor's own dot.
                Rectangle {
                    visible: dot.you
                    anchors.horizontalCenter: parent.horizontalCenter
                    y: 38 + Theme.s2
                    width: youText.implicitWidth + 2 * Theme.s3
                    height: youText.implicitHeight + Theme.s1
                    radius: height / 2
                    color: Theme.aqua
                    Text {
                        id: youText
                        anchors.centerIn: parent
                        text: Theme.tr("approach.you")
                        color: Theme.ink
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.weight: Theme.black
                        font.pixelSize: Theme.textSm
                    }
                }
            }
        }
    }

    // The kiosk.
    Rectangle {
        id: kiosk
        anchors.horizontalCenter: parent.horizontalCenter
        y: root._top - height - Theme.s2
        width: Math.min(root.width * 0.3, 360)
        height: 18
        radius: 9
        color: Theme.text
        Halo { anchors.fill: parent; radius: parent.radius; color: Theme.text; strength: 0.5; spread: 24 }
    }
    Icon {
        anchors.verticalCenter: kiosk.verticalCenter
        anchors.left: kiosk.right
        anchors.leftMargin: Theme.s3
        size: 64
        name: "camera"
        color: Theme.muted
    }
}
