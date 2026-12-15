// Coach - the demonstrating mannequin (UI_DESIGN 4, CoachMannequin). Shows an exercise from the engine's library (its
// key poses travel in `hello`): neutral -> goal on a loop, mirrored like the visitor, with a soft glow on the region
// the move stretches. With `exercises` set it cycles through several moves (attract).
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: coach

    /** One exercise description from Kiosk.exercises ({id, poses, legs, region, ...}). */
    property var exercise: ({})
    /** Several exercises to cycle through (attract); overrides `exercise` when non-empty. */
    property var exercises: []
    property int cycleMs: 7000
    /** Seconds of one move from neutral to the goal pose. */
    property real seconds: 2.4
    /** Pause at either end of the move. */
    property real holdSeconds: 1.0
    /** false: move to the goal once and stay there (show a pose rather than demonstrate a movement). */
    property bool loop: true
    property color accent: Theme.aqua
    property real yaw: 0
    property real pitch: 6
    property real zoom: 1
    property bool floor: true
    /** Glow on the stretched region; null = derived from the exercise's region. */
    property var highlight: null
    /** Explicit pose path {from, to} (anatomical specs) instead of an exercise (e.g. a farewell wave). */
    property var path: null

    readonly property alias figure: man
    property int _index: 0
    readonly property var _current: exercises && exercises.length > 0 ? exercises[_index % exercises.length] : exercise
    readonly property var _regionParts: ({
        "neck": ["neck"], "shoulders": ["shoulders"], "trunk": ["trunk"], "hips": ["hips"], "legs": ["legs"],
        "balance": ["legs"]
    })
    readonly property var _highlight: highlight !== null ? highlight
                                       : (_current && _current.region && _regionParts[_current.region] ? _regionParts[_current.region] : [])

    function goalOf(ex) {
        if (!ex || !ex.poses)
            return ""
        if (ex.demo && ex.demo.to && ex.poses[ex.demo.to])  // the library's demonstration move (session package)
            return ex.demo.to
        if (ex.legs) {
            for (let i = 0; i < ex.legs.length; i++)
                if (ex.legs[i].goal && ex.legs[i].goal !== "neutral")
                    return ex.legs[i].goal
        }
        const keys = Object.keys(ex.poses)
        for (let j = 0; j < keys.length; j++)
            if (keys[j] !== "neutral")
                return keys[j]
        return ""
    }

    function replay() {
        if (path && path.to) {
            man.playPath(path.from || {}, path.to, seconds)
            return
        }
        const ex = _current
        const goal = goalOf(ex)
        if (!goal) {
            man.stop()
            man.setPoseSpec({})
            return
        }
        const start = ex.demo && ex.demo.from && ex.poses[ex.demo.from] ? ex.poses[ex.demo.from] : (ex.poses["neutral"] || {})
        man.playPath(start, ex.poses[goal], seconds)
    }

    // Restart the loop only when the move itself changes: bindings may hand over an equal exercise as a new object.
    readonly property string _key: path && path.to ? "path:" + JSON.stringify(path)
                                   : (_current && _current.id ? _current.id + "/" + goalOf(_current) : "")
    on_KeyChanged: replay()
    Component.onCompleted: replay()

    Timer {
        interval: coach.cycleMs
        repeat: true
        running: coach.visible && coach.exercises && coach.exercises.length > 1
        onTriggered: coach._index = (coach._index + 1) % coach.exercises.length
    }

    // A faded coach fades as one picture: without a layer every overlapping part would show through the next one.
    layer.enabled: opacity < 0.999 && visible
    layer.smooth: true

    MannequinItem {
        id: man
        anchors.fill: parent
        mirrored: true
        accent: coach.accent
        loop: coach.loop
        holdSeconds: coach.holdSeconds
        pitch: coach.pitch
        yaw: coach.yaw
        zoom: coach.zoom
        showFloor: coach.floor
        highlight: coach._highlight
    }
}
