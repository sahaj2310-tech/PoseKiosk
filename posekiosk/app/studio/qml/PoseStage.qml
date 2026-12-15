// PoseStage - the studio's editing stage: the interactive mannequin large on a glass floor, the previous key pose as a
// faint violet onion skin, the overlays (selection ring, pins, limit arcs, "show me"), the name of the key pose being
// edited, and where the kiosk camera is. View presets (front / side / 3-4 / top) glide; dragging empty space turns
// the figure; the wheel zooms. `rightInset` keeps the figure clear of the numbers drawer.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "studio.js" as S
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: stage

    property string view: "front"
    property bool editable: true
    property bool onionSkin: true
    property real rightInset: 0
    readonly property alias figure: man
    signal renameRequested()

    readonly property var views: ({
        "front": { "yaw": 0, "pitch": 6 },
        "side": { "yaw": 90, "pitch": 6 },
        "three_quarter": { "yaw": 38, "pitch": 14 },
        "top": { "yaw": 0, "pitch": 80 }
    })
    readonly property real yawWrapped: ((man.yaw % 360) + 540) % 360 - 180
    readonly property var beat: Studio.beats[Studio.selectedBeat] || null

    /** The wheel zoomed by hand: automatic framing waits until the next view preset. */
    property bool userZoom: false

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function setView(name) {
        const v = views[name]
        if (!v)
            return
        view = name
        // Turn the short way round from wherever an orbit left the figure.
        const dy = ((v.yaw - man.yaw) % 360 + 540) % 360 - 180
        userZoom = false
        man.zoom = man.fitZoom(fitMargin, topReserve, bottomReserve, man.yaw + dy, v.pitch)
        man.yaw = man.yaw + dy
        man.pitch = v.pitch
    }
    // Framing: the figure stays clear of the captions above and the selection bar below. The top reserve also keeps
    // a handle's ring (MannequinItem.handleRadius, about 60) and a raised hand or foot under the captions.
    readonly property real fitMargin: 0.94
    readonly property real topReserve: captions.y + captions.height + 10 + (man ? Math.max(60, man.handleRadius || 0) : 60)
    readonly property real bottomReserve: 190
    /** Frame the figure: a standing pose fills the height, an arms-out pose the width (not while dragging). */
    function refit() {
        if (userZoom || Studio.dragging || Studio.playing || !stage.editable)
            return
        const z = man.fitZoom(fitMargin, topReserve, bottomReserve, NaN, NaN)
        if (Math.abs(z - man.zoom) / man.zoom > 0.04)
            man.zoom = z
    }
    /** Before a preview starts: one zoom that fits every key pose (and its mirror image), so nothing leaves the stage. */
    function fitForPlay() {
        if (userZoom)
            return
        let z = man.fitZoom(fitMargin, topReserve, bottomReserve, NaN, NaN)
        for (let i = 0; i < Studio.beatCount; i++) {
            const bytes = Studio.beatPose(i)
            if (bytes.byteLength > 0) {
                onion.setQuaternions(bytes)
                z = Math.min(z, 0.97 * onion.fitZoom(fitMargin, topReserve, bottomReserve, NaN, NaN))
            }
        }
        onion.load()
        man.zoom = z
    }
    property bool wasPlaying: false
    Timer { id: refitTimer; interval: 80; onTriggered: stage.refit() }
    // a newly loaded document and a resized stage are framed afresh (a view change frames itself in setView)
    onHeightChanged: refitTimer.restart()
    onWidthChanged: refitTimer.restart()
    onRightInsetChanged: refitTimer.restart()
    Connections {
        target: Studio
        function onDocumentChanged() { refitTimer.restart() }
        function onSelectionChanged() { refitTimer.restart() }
        function onPosesChanged() { refitTimer.restart() }
        function onDraggingChanged() { if (!Studio.dragging) refitTimer.restart() }
        function onPlayChanged() {
            if (Studio.playing && !stage.wasPlaying)
                stage.fitForPlay()
            else if (!Studio.playing && stage.wasPlaying)
                refitTimer.restart()
            stage.wasPlaying = Studio.playing
        }
    }

    // Glass floor panel behind the figure.
    Rectangle {
        anchors.fill: parent
        radius: Theme.radius
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.alpha(Theme.panel, 0.55) }
            GradientStop { position: 0.6; color: Theme.alpha(Theme.panel, 0.82) }
            GradientStop { position: 1.0; color: Theme.alpha(Theme.ink, 0.94) }
        }
        border.width: Theme.hairline
        border.color: Theme.glassEdge
    }

    Item {
        id: figureArea
        property real inset: stage.rightInset
        Behavior on inset { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        x: 6
        y: 6
        width: stage.width - 12 - inset
        height: stage.height - 12
        clip: true
        onWidthChanged: refitTimer.restart()
        onHeightChanged: refitTimer.restart()

        // Where the kiosk camera watches from: a sight line from the camera chip toward the figure (not in the
        // front view, where the camera is the viewer). Drawn here rather than by the figure, clipped to the stage.
        Item {
            id: camMarker
            anchors.fill: parent
            clip: true
            readonly property bool shown: stage.editable && !Studio.playing && (Math.abs(stage.yawWrapped) > 24 || man.pitch > 40)
            readonly property point cam: man ? (man.handlePositions, man.yaw, man.pitch, man.zoom, man.projectPoint(Qt.vector3d(0.0, 1.1, 1.15))) : Qt.point(0, 0)
            readonly property point aim: man ? (man.handlePositions, man.yaw, man.pitch, man.zoom, man.projectPoint(Qt.vector3d(0.0, 0.62, 0.08))) : Qt.point(0, 0)
            opacity: shown ? 1 : 0
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: Theme.normal } }
            Repeater {  // a dotted sight line toward the figure
                model: 7
                Rectangle {
                    required property int index
                    readonly property real f: 0.16 + 0.065 * index
                    x: camMarker.cam.x + f * (camMarker.aim.x - camMarker.cam.x) - width / 2
                    y: camMarker.cam.y + f * (camMarker.aim.y - camMarker.cam.y) - height / 2
                    width: 12
                    height: 12
                    radius: 6
                    color: Theme.aqua
                    opacity: 0.75 - 0.08 * index
                }
            }
            Rectangle {
                x: Math.max(12, Math.min(camMarker.width - width - 12, camMarker.cam.x - width / 2))
                y: Math.max(12, Math.min(camMarker.height - height - 12, camMarker.cam.y - height / 2))
                width: camRow.implicitWidth + 40
                height: 72
                radius: 36
                color: Theme.alpha(Theme.ink, 0.86)
                border.width: 3
                border.color: Theme.alpha(Theme.aqua, 0.75)
                Row {
                    id: camRow
                    anchors.centerIn: parent
                    spacing: 10
                    SIcon { anchors.verticalCenter: parent.verticalCenter; name: "camera"; size: 40; color: Theme.aqua }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: stage.t("studio.camera_tag")
                        color: Theme.aqua
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                        font.weight: Theme.semibold
                    }
                }
            }
        }

        // Onion skin: the previous key pose as a faint violet ghost behind the figure being edited.
        MannequinItem {
            id: onion
            anchors.fill: parent
            visible: stage.onionSkin && Studio.selectedBeat > 0 && !Studio.playing && !Studio.trying
            // drawn violet by the thumbnail style itself, faded by the item's opacity: no offscreen layer, no shader
            // effect (the stage redraws it on every drag step)
            opacity: 0.30
            drawStyle: "thumbnail"
            accent: Theme.violet
            showFloor: false
            mirrored: man.mirrored
            yaw: man.yaw
            pitch: man.pitch
            zoom: man.zoom
            readonly property string sig: Studio.selectedBeat + ":" + (Studio.selectedBeat > 0 ? Studio.beatPoseRevs[Studio.selectedBeat - 1] : -1)
            function load() {
                const bytes = Studio.selectedBeat > 0 ? Studio.beatPose(Studio.selectedBeat - 1) : null
                if (bytes && bytes.byteLength > 0)
                    setQuaternions(bytes)
            }
            onSigChanged: load()
            Component.onCompleted: load()
        }

        MannequinItem {
            id: man
            objectName: "studioFigure"
            anchors.fill: parent
            drawStyle: "studio"
            interactive: stage.editable && !Studio.playing
            showCamera: false  // the stage draws its own camera marker (camMarker)
            showFloor: true
            mirrored: true
            accent: Theme.aqua
            // initial values only: zoom, yaw and pitch are owned by setView / refit / the wheel / the orbit drag
            // (imperative on purpose; there is no binding here to lose)
            zoom: 0.96
            yaw: 0
            pitch: 6
            selectedHandle: Studio.selectedHandle
            Behavior on yaw { NumberAnimation { duration: 520; easing.type: Easing.InOutCubic } }
            Behavior on pitch { NumberAnimation { duration: 520; easing.type: Easing.InOutCubic } }
            Behavior on zoom { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }
            Component.onCompleted: Studio.attachStage(man)
            Component.onDestruction: Studio.detachStage(man)
        }

        HandleOverlay {
            anchors.fill: man
            figure: man
            visible: man.interactive
        }
    }

    WheelHandler {
        target: null
        onWheel: (event) => {
            const f = event.angleDelta.y > 0 ? 1.1 : 1 / 1.1
            stage.userZoom = true
            man.zoom = Math.max(0.5, Math.min(2.6, man.zoom * f))
        }
    }

    // ------------------------------------------------------------------ captions
    // Over the figure (z) on a glass pill: a raised hand that still reaches the caption column (the framing keeps the
    // handles below it, but a hand's fingers can reach further) never makes the captions unreadable.
    Rectangle {
        z: 3
        visible: captions.visible
        x: captions.x - 22
        y: captions.y - 14
        width: captions.width + 44
        height: captions.height + 28
        radius: 30
        color: Theme.alpha(Theme.ink, 0.72)
        border.width: Theme.hairline
        border.color: Theme.alpha(Theme.glassEdge, 0.8)
    }
    Column {
        id: captions
        z: 4
        x: 40
        y: 34
        spacing: 14
        visible: Studio.hasDocument && stage.editable
        // The key pose being edited (or the preview position); tap to rename it.
        Item {
            width: nameRow.implicitWidth
            height: nameRow.implicitHeight
            Row {
                id: nameRow
                spacing: 14
                Text {
                    id: poseName
                    text: Studio.playing ? stage.t("studio.hint.playing")
                          : stage.beat ? (I18n.revision, S.beatName(stage.beat, I18n.language, I18n.t)) : ""
                    color: nameArea.containsMouse ? Theme.aqua : Theme.text
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 52
                    font.weight: Theme.black
                }
                SIcon {
                    anchors.verticalCenter: poseName.verticalCenter
                    visible: !Studio.playing && stage.beat !== null
                    name: "pencil"
                    size: 40
                    color: nameArea.containsMouse ? Theme.aqua : Theme.muted
                }
            }
            MouseArea {
                id: nameArea
                anchors.fill: parent
                anchors.margins: -12
                hoverEnabled: true
                enabled: !Studio.playing && stage.beat !== null
                cursorShape: Qt.PointingHandCursor
                onClicked: stage.renameRequested()
            }
        }
        Text {
            visible: text.length > 0
            text: {
                if (Studio.playing) {
                    const side = Studio.playSide === "left" ? stage.t("studio.hint.side_left") + " · "
                               : Studio.playSide === "right" ? stage.t("studio.hint.side_right") + " · " : ""
                    return side + stage.t("studio.hint.rep", { "n": Studio.playRep + 1, "total": Studio.repetitions })
                }
                const b = stage.beat
                if (!b)
                    return ""
                const parts = []
                if (!b.first)
                    parts.push(stage.t("studio.hint.move_in", { "s": +b.moveS.toFixed(1) }))
                if (b.holdS > 0)
                    parts.push(stage.t("studio.hint.hold_for", { "s": +b.holdS.toFixed(1) }))
                return parts.join(" · ")
            }
            color: Theme.muted
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
            font.weight: Theme.semibold
            font.features: Theme.tabular
        }
        Rectangle {
            visible: Studio.sides !== "none" && !Studio.playing
            width: sideText.implicitWidth + 44
            height: 60
            radius: 30
            color: Theme.alpha(Theme.violet, 0.14)
            border.width: Theme.hairline
            border.color: Theme.alpha(Theme.violet, 0.7)
            Text {
                id: sideText
                anchors.centerIn: parent
                text: stage.t("studio.hint.left_side")
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
            }
        }
    }

    // How to start, while nothing is selected.
    Text {
        x: 60
        width: figureArea.width - 120
        y: stage.height - height - 48
        horizontalAlignment: Text.AlignHCenter
        visible: Studio.hasDocument && stage.editable && Studio.selectedHandle.length === 0 && !Studio.playing
        text: stage.t("studio.hint.drag") + "\n" + stage.t("studio.hint.orbit")
        color: Theme.alpha(Theme.muted, 0.95)
        textFormat: Text.PlainText
        wrapMode: Text.WordWrap
        lineHeight: 1.15
        font.family: Theme.fontFamily
        font.pixelSize: A.Adm.body
    }
}
