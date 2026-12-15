// ScreenHost - one screen per Kiosk.mode, switched with an eased cross-fade (420 ms, cubic out) and a slight rise of
// the incoming screen. Two loaders alternate so the outgoing screen fades while the next one appears. Above the
// screens of a visit sits the session's pause veil (the visitor stepped out of the zone; posekiosk/app/session/qml).
//
// The incoming screen is built asynchronously (the window's incubation controller spreads it over idle time between
// frames): the outgoing screen stays `current` - and keeps the mirror where it asked for it - until the new one is
// Loader.Ready, then the two cross-fade. A frame is never blocked by building a whole screen at once.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../session/qml" as SessionUi

Item {
    id: host

    property QtObject layout: null
    readonly property Item current: _front ? _front.item : null
    property string currentMode: ""

    readonly property var files: ({
        "attract": "AttractScreen.qml", "approach": "ApproachScreen.qml", "join": "JoinScreen.qml",
        "menu": "MenuScreen.qml", "notice": "NoticeScreen.qml", "course": "CourseScreen.qml",
        "duel": "DuelScreen.qml", "wall": "WallScreen.qml", "results": "ResultsScreen.qml",
        "survey": "SurveyScreen.qml", "goodbye": "GoodbyeScreen.qml", "offline": "OfflineScreen.qml",
        "admin": "AdminScreen.qml", "studio": "StudioScreen.qml", "quiz": "QuizScreen.qml"
    })

    property Loader _front: loaderA
    property Loader _back: loaderB
    /** The loader building the next screen (null when none is under way). */
    property Loader _pending: null

    function show(mode) {
        if (mode === currentMode || !layout)
            return
        const file = files[mode] !== undefined ? files[mode] : files["attract"]
        const incoming = _back
        fade.stop()
        if (fade.outgoing && fade.outgoing !== _front && fade.outgoing !== incoming)
            fade.outgoing.source = ""
        incoming.opacity = 0
        incoming.lift = Theme.s6
        incoming.z = 1
        _front.z = 0
        currentMode = mode
        _pending = incoming
        incoming.setSource(Qt.resolvedUrl(file), { "layout": host.layout })
        if (incoming.status === Loader.Ready || incoming.status === Loader.Error)
            _commit(incoming)
    }

    function _commit(incoming) {
        if (_pending !== incoming)
            return
        _pending = null
        const outgoing = _front
        _front = incoming
        _back = outgoing
        fade.outgoing = outgoing
        fade.incoming = incoming
        fade.start()
    }

    component ScreenLoader: Loader {
        id: screenLoader
        property real lift: 0
        width: host.width
        height: host.height
        y: lift
        asynchronous: true
        onStatusChanged: if (status === Loader.Ready || status === Loader.Error) host._commit(screenLoader)
    }

    ScreenLoader { id: loaderA }
    ScreenLoader { id: loaderB }

    ParallelAnimation {
        id: fade
        property Loader incoming: null
        property Loader outgoing: null
        NumberAnimation { target: fade.incoming; property: "opacity"; to: 1; duration: Theme.slow; easing.type: Theme.easing }
        NumberAnimation { target: fade.incoming; property: "lift"; to: 0; duration: Theme.slow + 120; easing.type: Theme.easing }
        NumberAnimation { target: fade.outgoing; property: "opacity"; to: 0; duration: Theme.normal; easing.type: Theme.easingIn }
        onFinished: {
            if (fade.outgoing && fade.outgoing !== host._front && fade.outgoing !== host._pending)
                fade.outgoing.source = ""
        }
    }

    SessionUi.PauseVeil {
        anchors.fill: parent
        z: 5
        layout: host.layout
        enabledHere: ["menu", "notice", "course", "duel", "wall", "quiz"].indexOf(host.currentMode) >= 0
    }

    Connections {
        target: Kiosk
        function onModeChanged() { host.show(Kiosk.mode) }
    }
    onLayoutChanged: if (layout && currentMode === "") show(Kiosk.mode)
    Component.onCompleted: if (layout) show(Kiosk.mode)
}
