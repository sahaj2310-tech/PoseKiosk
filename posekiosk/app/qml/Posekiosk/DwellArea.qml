// DwellArea - selection logic shared by DwellTile, PillButton and interactive StarRow.
//
// Hover is decided geometrically: every active HandCursor registered in CursorHub (or the explicit `cursors` list)
// is mapped into this item by its canvas position. While a cursor hovers, `progress` rises linearly over `dwellMs`;
// at 1 the area emits chosen() once and stays latched until the cursor leaves. Leaving drains the progress quickly.
// Touch and mouse taps select immediately; mouse hover only highlights. Tones go through Theme.tone().
import QtQuick

Item {
    id: area

    property int dwellMs: Theme.dwellMs
    /** Explicit list of HandCursor items to react to; null = every registered cursor; [] = none. */
    property var cursors: null
    /** Extra margin a hovering cursor may drift outside the area before hover ends (canvas units). */
    property real hysteresis: 36
    /** Accept touch / mouse taps. */
    property bool acceptTaps: true
    property int cooldownMs: 700
    property string hoverTone: "tick"
    property string selectTone: "select"

    readonly property bool cursorHover: _cursor !== null
    readonly property bool mouseHover: hoverHandler.hovered
    readonly property bool hovered: cursorHover || mouseHover
    readonly property bool pressed: tapHandler.pressed
    readonly property real progress: _p
    readonly property Item hoverCursor: _cursor
    readonly property int hoverSlot: _cursor ? _cursor.slot : -1
    /** Slot of the cursor that made the last selection, -1 for touch / mouse. */
    property int chosenSlot: -1

    signal chosen()

    property real _p: 0
    property Item _cursor: null
    property bool _latched: false
    property double _lastFire: 0

    function check() {
        let found = null
        if (enabled && visible && width > 0 && height > 0) {
            const list = cursors === null || cursors === undefined ? CursorHub.cursors : cursors
            for (let i = 0; i < list.length; i++) {
                const c = list[i]
                if (!c || !c.active || !c.parent)
                    continue
                const pt = c.parent.mapToItem(area, c.x, c.y)
                const m = c === _cursor ? hysteresis : 0
                if (pt.x >= -m && pt.y >= -m && pt.x <= width + m && pt.y <= height + m) {
                    found = c
                    break
                }
            }
        }
        if (found === _cursor)
            return
        if (_cursor)
            _cursor.hubDwell = 0
        _cursor = found
        if (found) {
            drainAnim.stop()
            if (!_latched) {
                Theme.tone(hoverTone)
                fillAnim.duration = Math.max(1, (1 - _p) * dwellMs)
                fillAnim.restart()
            }
        } else {
            _latched = false
            fillAnim.stop()
            drainAnim.duration = Math.max(1, _p * Theme.normal)
            drainAnim.restart()
        }
    }

    /** Select now (also used by taps). */
    function select(slot) {
        const now = Date.now()
        if (!enabled || now - _lastFire < cooldownMs)
            return
        _lastFire = now
        chosenSlot = slot === undefined ? -1 : slot
        Theme.tone(selectTone)
        chosen()
    }

    on_PChanged: if (_cursor) _cursor.hubDwell = _p
    onEnabledChanged: check()
    onVisibleChanged: check()

    NumberAnimation {
        id: fillAnim
        target: area
        property: "_p"
        to: 1
        easing.type: Easing.Linear
        onFinished: {
            if (area._cursor && area._p >= 0.999 && !area._latched) {
                area._latched = true
                area.select(area._cursor.slot)
                releaseAnim.restart()
            }
        }
    }
    NumberAnimation {
        id: drainAnim
        target: area
        property: "_p"
        to: 0
        easing.type: Easing.OutCubic
    }
    SequentialAnimation {
        id: releaseAnim
        PauseAnimation { duration: Theme.normal }
        NumberAnimation { target: area; property: "_p"; to: 0; duration: Theme.slow; easing.type: Easing.OutCubic }
    }

    Connections {
        target: CursorHub
        function onRevisionChanged() { area.check() }
    }
    // Catches the area itself moving under a resting cursor (layout animations, scrolling).
    Timer {
        interval: 120
        repeat: true
        running: area.visible && CursorHub.cursors.length > 0
        onTriggered: area.check()
    }

    HoverHandler { id: hoverHandler; enabled: area.acceptTaps }
    TapHandler {
        id: tapHandler
        enabled: area.acceptTaps
        gesturePolicy: TapHandler.ReleaseWithinBounds
        onTapped: area.select(-1)
    }
}
