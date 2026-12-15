// CueBanner - one coaching instruction ("왼팔을 조금 더 올려요") with an arrow glyph, on an opaque glass pill so that it
// reads over the camera image.
//
// At most one cue at a time; a shown cue stays at least `minDuration` (1.2 s) before the next replaces it (the
// latest request wins). Changes cross over with a short exit and an eased rise-in. Empty text hides the banner.
// The text keeps the instruction size (textMd) and wraps to `maxLines` (2) inside the banner's width; a two-line cue
// grows the pill upward from the banner's bottom edge (`contentHeight` tells how tall it is now).
//
// direction: "" (no glyph) | "up" | "down" | "left" | "right" | "up_left" | "up_right" | "down_left" | "down_right"
//            | "forward" (come closer) | "back" (step back) | "turn_left" | "turn_right" | "ok"
//            | a number (arrow angle in degrees, 0 = right, clockwise)
//            | a vector {x, y, z} in the visitor's body frame (+x = visitor's left, +y = up, +z = toward the kiosk);
//              it is shown mirrored, like the visitor's image (+x points to the screen's left).
// Left / right in direction strings are screen directions.
import QtQuick

Item {
    id: root

    property string text: ""
    property var direction: ""
    property int minDuration: Theme.cueMinMs
    property color accent: Theme.amber
    /** Lines the text may wrap to before the last one is elided. */
    property int maxLines: 2

    readonly property string shownText: _text
    readonly property bool showing: _text.length > 0
    /** Height of the pill as shown (grows past `height` for a wrapped cue, upward). */
    readonly property real contentHeight: pill.height

    implicitWidth: 1217
    implicitHeight: 176

    property string _text: ""
    property var _dir: ""
    property double _since: 0

    onTextChanged: _request()
    onDirectionChanged: _request()
    Component.onCompleted: if (text.length > 0) _swap()

    function _request() {
        const wait = minDuration - (Date.now() - _since)
        if (_text.length === 0 || wait <= 0) {
            holdTimer.stop()
            _swap()
        } else {
            holdTimer.interval = Math.max(1, wait)
            holdTimer.restart()
        }
    }
    function _swap() {
        if (text === _text && _sameDir(direction, _dir))
            return
        swapAnim.restart()
    }
    function _apply() {
        _text = text
        _dir = direction
        _since = Date.now()
    }
    function _sameDir(a, b) {
        if (typeof a !== "object" || typeof b !== "object" || a === null || b === null)
            return a === b
        return a.x === b.x && a.y === b.y && a.z === b.z
    }

    /** Glyph for a direction: {icon, angle, flip} or null. */
    function glyph(d) {
        if (d === undefined || d === null || d === "")
            return null
        if (typeof d === "number")
            return { icon: "arrow", angle: d, flip: false }
        if (typeof d === "object") {
            const x = Number(d.x) || 0, y = Number(d.y) || 0, z = Number(d.z) || 0
            if (Math.abs(z) > Math.max(Math.abs(x), Math.abs(y)))
                return { icon: z > 0 ? "step_forward" : "step_back", angle: 0, flip: false }
            if (Math.abs(x) + Math.abs(y) < 1e-6)
                return null
            return { icon: "arrow", angle: Math.atan2(-y, -x) * 180 / Math.PI, flip: false }
        }
        const table = {
            "right": 0, "down_right": 45, "down": 90, "down_left": 135, "left": 180,
            "up_left": -135, "up": -90, "up_right": -45
        }
        if (table[d] !== undefined)
            return { icon: "arrow", angle: table[d], flip: false }
        if (d === "forward" || d === "closer" || d === "in")
            return { icon: "step_forward", angle: 0, flip: false }
        if (d === "back" || d === "away" || d === "out")
            return { icon: "step_back", angle: 0, flip: false }
        if (d === "turn_left")
            return { icon: "turn", angle: 0, flip: true }
        if (d === "turn_right")
            return { icon: "turn", angle: 0, flip: false }
        if (d === "ok" || d === "hold")
            return { icon: "check", angle: 0, flip: false }
        return null
    }

    readonly property var _glyph: glyph(_dir)

    Timer {
        id: holdTimer
        repeat: false
        onTriggered: root._swap()
    }

    SequentialAnimation {
        id: swapAnim
        NumberAnimation { target: pill; property: "reveal"; to: 0; duration: pill.reveal > 0.01 ? Theme.fast : 1; easing.type: Theme.easingIn }
        ScriptAction { script: root._apply() }
        NumberAnimation { target: pill; property: "reveal"; to: root.text.length > 0 ? 1 : 0; duration: Theme.slow; easing.type: Theme.easing }
    }

    Item {
        id: pill
        property real reveal: 0
        readonly property real badgeSize: root.height - 32
        readonly property real lead: badge.visible ? (root.height - badgeSize) / 2 : Theme.s6
        readonly property real textRoom: Math.max(Theme.textMd * 2, root.width - lead - (badge.visible ? badgeSize + Theme.s4 : 0) - Theme.s6)
        readonly property bool wrapped: label.lineCount > 1
        anchors.horizontalCenter: parent.horizontalCenter
        width: Math.min(root.width, row.implicitWidth + lead + Theme.s6)
        height: Math.max(root.height, label.height + 2 * Theme.s4)
        y: root.height - height + (1 - reveal) * 44
        opacity: reveal
        visible: reveal > 0.001 && root._text.length > 0

        Halo {
            anchors.fill: parent
            radius: pill.wrapped ? Theme.radius : height / 2
            color: root.accent
            strength: 0.45
            spread: 30
        }
        Rectangle {
            anchors.fill: parent
            radius: pill.wrapped ? Theme.radius : height / 2
            gradient: Gradient {
                GradientStop { position: 0.0; color: Theme.mix(Theme.alpha(Theme.glassTop, Math.max(0.94, Theme.glassTop.a)), Theme.alpha(root.accent, 1), 0.06) }
                GradientStop { position: 1.0; color: Theme.alpha(Theme.glassBottom, Math.max(0.94, Theme.glassBottom.a)) }
            }
            border.width: Theme.hairline
            border.color: Theme.alpha(root.accent, 0.6)
        }

        Row {
            id: row
            anchors.verticalCenter: parent.verticalCenter
            x: pill.lead
            spacing: Theme.s4

            Rectangle {
                id: badge
                visible: root._glyph !== null
                anchors.verticalCenter: parent.verticalCenter
                width: pill.badgeSize
                height: width
                radius: width / 2
                color: root.accent
                Icon {
                    id: arrow
                    anchors.centerIn: parent
                    size: parent.width * 0.62
                    name: root._glyph ? root._glyph.icon : ""
                    angle: root._glyph ? root._glyph.angle : 0
                    flipped: root._glyph ? root._glyph.flip : false
                    color: Theme.ink
                    weight: 3.6
                    // A gentle nudge along the arrow (0.7 Hz) - motion as a second signal besides colour.
                    property real nudge: 0
                    transform: Translate {
                        x: root._glyph && root._glyph.icon === "arrow" ? arrow.nudge * Math.cos(root._glyph.angle * Math.PI / 180) : 0
                        y: root._glyph && root._glyph.icon === "arrow" ? arrow.nudge * Math.sin(root._glyph.angle * Math.PI / 180) : 0
                    }
                    SequentialAnimation on nudge {
                        loops: Animation.Infinite
                        running: pill.visible
                        NumberAnimation { from: -5; to: 7; duration: 700; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 7; to: -5; duration: 700; easing.type: Easing.InOutSine }
                    }
                }
            }
            Text {
                id: label
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, pill.textRoom)
                text: root._text
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.weight: Theme.semibold
                font.pixelSize: Theme.textMd
                font.letterSpacing: Theme.tracking(Theme.textMd)
                wrapMode: Text.WordWrap
                maximumLineCount: Math.max(1, root.maxLines)
                elide: Text.ElideRight
                lineHeight: Theme.leadingTight
            }
        }
    }
}
