// StudioRoot - the Pose Studio (UI_DESIGN 8) on the 1337 x 3840 tower, re-flowed for portrait and landscape screens.
//
//   tower / portrait (top to bottom)          landscape (W x 2160)
//   zone A   header: back, name, status,       left:  the stage (the shared mirror's place)
//            undo / redo / save                right: header, views, tools, sequence, report
//            views + capture + try
//            editing tools
//   zone B   the stage: mannequin, handles, selection bar, numbers drawer
//   zone C   the sequence: key poses, moves and holds, repetitions and sides
//   C / D    the compile report (always visible, refreshed after every edit)
//
// "Try it" and "capture my pose" swap the stage for the live mirror (the shared MirrorStage, asked for through
// mirrorRect) with the visitor overlays; sheets (start, save, a pose from a photo, earlier versions, confirm) slide
// over everything.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "studio.js" as S
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Item {
    id: root
    objectName: "studioRoot"

    property QtObject layout: null

    readonly property bool landscape: layout ? layout.landscape : width > height
    readonly property real m: 60
    readonly property real gap: 24
    readonly property real colX: landscape ? (layout ? layout.infoX : width * 0.5 + m) : m
    readonly property real colW: landscape ? (layout ? layout.infoW : width * 0.5 - 2 * m) : width - 2 * m

    // Vertical budget of the tower / portrait stack (canvas units). Everything the author operates sits in the reach
    // band of a standing adult, y 400 - 3000 on the 3840 tower (about 0.5 - 1.8 m above the floor; the header's
    // first control row starts below 400): header, views, tools, the stage, the sequence. Only the compile report
    // (information) lives below it, at shin height.
    // tower canvas coordinates as they are (the screen area may be a little shorter than 3840: the band stays put);
    // a shorter portrait screen scales them
    readonly property real k: height > 3400 ? 1 : height / 3840
    readonly property real headerY: landscape ? 36 : Math.round(330 * k)
    readonly property real actionsY: landscape ? 190 : header.y + header.height + 16
    readonly property real toolsY: landscape ? 314 : actions.y + actions.height + 16
    readonly property real topH: landscape ? 460 : toolsY + 120 + gap
    readonly property real seqH: 660
    readonly property real reportMin: 420
    readonly property real bandBottom: Math.round(3040 * k)
    readonly property real stageH: Math.max(760, bandBottom - seqH - gap - topH)

    readonly property rect stageRect: landscape ? (layout ? layout.mirror : Qt.rect(m, m, width * 0.5 - m, height - 2 * m))
                                               : Qt.rect(m, topH, width - 2 * m, stageH)
    readonly property real seqY: landscape ? 460 : stageRect.y + stageRect.height + gap
    readonly property rect seqRect: Qt.rect(colX, seqY, colW, seqH)
    readonly property rect reportRect: {
        const y = seqRect.y + seqRect.height + gap
        return Qt.rect(colX, y, colW, Math.max(reportMin, height - (landscape ? 60 : 40) - y))
    }
    readonly property rect panelRect: Qt.rect(colX, seqY, colW, reportRect.y + reportRect.height - seqY)

    // What the screen asks of the shared mirror.
    readonly property bool capturing: Studio.captureState === "countdown" || Studio.captureState === "capturing"
    readonly property bool liveMirror: Studio.trying || capturing
    readonly property rect mirrorRect: liveMirror ? stageRect : Qt.rect(0, 0, 0, 0)
    readonly property bool showSkeleton: liveMirror
    readonly property bool showGhost: Studio.trying

    property bool numbersOpen: false
    property bool saveOpen: false
    property bool renameOpen: false
    property bool photoOpen: false
    property bool versionsOpen: false
    property string versionsFor: ""
    readonly property bool homeOpen: Studio.homeVisible
    // A popover belongs to the editing surface: a sheet that opens over it closes it (it stayed open, drawn above the
    // photo sheet, when the sheet was opened without a tap outside the popover - keyboard, the More menu, a script).
    readonly property bool anySheetOpen: numbersOpen || saveOpen || renameOpen || photoOpen || versionsOpen || homeOpen
    onAnySheetOpenChanged: if (anySheetOpen && popover.open) popover.close()

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    /** Run `action` now, or after the author agrees to drop unsaved changes. */
    function guard(action) {
        if (Studio.dirty)
            confirm.ask(action)
        else
            action()
    }

    // =========================================================================================== zone A
    StudioHeader {
        id: header
        x: root.colX
        y: root.headerY
        width: root.colW
        height: implicitHeight
        stacked: !root.landscape
        onBackRequested: root.guard(() => Studio.exit())
        onRenameRequested: root.saveOpen = true
        onSaveRequested: root.saveOpen = true
        onMoreRequested: (anchorItem) => root.openMore(anchorItem)
    }

    /** The header's overflow menu: open, earlier versions, and the rarely used actions on the selected key pose. */
    function moreActions() {
        const beatOk = Studio.hasDocument && Studio.selectedBeat >= 0 && !Studio.trying
        return [
            { "key": "open", "text": root.t("studio.more.open"), "icon": "open" },
            { "key": "versions", "text": root.t("studio.more.versions"), "icon": "history",
              "enabled": Studio.hasDocument && Studio.isSaved && Studio.historyCount > 0 && !Studio.trying },
            { "key": "rename", "text": root.t("studio.more.rename_pose"), "icon": "pencil", "enabled": beatOk },
            { "key": "earlier", "text": root.t("studio.strip.earlier"), "icon": "arrow_left",
              "enabled": beatOk && Studio.selectedBeat > 0 },
            { "key": "later", "text": root.t("studio.strip.later"), "icon": "arrow_right",
              "enabled": beatOk && Studio.selectedBeat < Studio.beatCount - 1 },
            { "key": "duplicate", "text": root.t("studio.strip.duplicate"), "icon": "copy", "enabled": beatOk },
            { "key": "delete", "text": root.t("studio.strip.delete"), "icon": "trash", "enabled": beatOk && Studio.beatCount > 1 }
        ]
    }
    function openMore(anchorItem) {
        popover.openAt(anchorItem, root.t("studio.header.more"), moreActions(), (k) => {
            const i = Studio.selectedBeat
            if (k === "open") Studio.showHome()
            else if (k === "versions") { root.versionsFor = Studio.exerciseId; root.versionsOpen = true }
            else if (k === "rename") root.renameOpen = true
            else if (k === "earlier") Studio.moveBeat(i, -1)
            else if (k === "later") Studio.moveBeat(i, 1)
            else if (k === "duplicate") Studio.duplicateBeat(i)
            else if (k === "delete") Studio.deleteBeat(i)
        })
    }

    // Views, capture, try. While trying, the views and capture give way to the one way back ("back to editing").
    Item {
        id: actions
        x: root.colX
        y: root.actionsY
        width: root.colW
        height: 104
        Segmented {
            id: views
            visible: !Studio.trying
            width: Math.min(560, parent.width - captureBtn.width - tryBtn.width - 2 * 16)
            height: parent.height
            current: stage.view
            textSize: 38
            options: (I18n.revision, [
                { "key": "front", "text": I18n.t("studio.view.front") },
                { "key": "side", "text": I18n.t("studio.view.side") },
                { "key": "three_quarter", "text": I18n.t("studio.view.three_quarter") },
                { "key": "top", "text": I18n.t("studio.view.top") }
            ])
            onChosen: (key) => stage.setView(key)
        }
        ToolButton {
            id: captureBtn
            visible: !Studio.trying
            anchors.right: tryBtn.left
            anchors.rightMargin: 16
            icon: "camera"
            textSize: 36
            text: root.t("studio.capture.title")
            checked: root.capturing
            enabled: Studio.hasDocument && !Studio.trying
            onClicked: root.capturing ? Studio.cancelCapture() : Studio.startCapture()
        }
        ToolButton {
            id: tryBtn
            objectName: "tryButton"
            anchors.right: parent.right
            icon: Studio.trying ? "back" : "try"
            kind: "solid"
            accent: Theme.violet
            textSize: 36
            text: Studio.trying ? root.t("studio.try.back") : root.t("studio.try.title")
            enabled: Studio.hasDocument && !root.capturing
            onClicked: Studio.trying ? Studio.stopTry() : Studio.tryIt()
        }
    }

    // Editing tools.
    Row {
        id: tools
        x: root.colX
        y: root.toolsY
        spacing: 14
        enabled: Studio.hasDocument && !root.liveMirror
        opacity: enabled ? 1 : 0.4
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        readonly property real bw: (root.colW - 5 * spacing) / 6
        ToolButton {
            width: tools.bw
            vertical: true
            icon: "symmetric"
            text: root.t("studio.tool.symmetric")
            checked: Studio.symmetric
            onClicked: Studio.symmetric = !Studio.symmetric
        }
        ToolButton {
            id: mirrorBtn
            width: tools.bw
            vertical: true
            icon: "mirror"
            text: root.t("studio.tool.mirror")
            onClicked: popover.openAt(mirrorBtn, root.t("studio.mirror.title"), [
                { "key": "l", "text": root.t("studio.mirror.l2r"), "icon": "arrow_right" },
                { "key": "r", "text": root.t("studio.mirror.r2l"), "icon": "arrow_left" },
                { "key": "flip", "text": root.t("studio.mirror.flip"), "icon": "mirror" }
            ], (k) => k === "flip" ? Studio.mirrorFlip() : Studio.mirrorCopy(k))
        }
        ToolButton {
            id: snapToolBtn
            width: tools.bw
            vertical: true
            icon: "snap"
            text: root.t("studio.tool.snap")
            onClicked: ["l_wrist", "r_wrist", "l_elbow", "r_elbow"].indexOf(Studio.selectedHandle) >= 0
                       ? popover.openAt(snapToolBtn, root.t("studio.snap.title"),
                                        Studio.snapTargets.map(k => ({ "key": k, "text": root.t("studio.snap." + k), "icon": "snap_" + k })),
                                        (k) => Studio.snapHand(k))
                       : popover.openAt(snapToolBtn, root.t("studio.snap.pick_hand"), [
                             { "key": "l", "text": root.t("studio.handle.l_wrist"), "icon": "hand" },
                             { "key": "r", "text": root.t("studio.handle.r_wrist"), "icon": "hand" }
                         ], (k) => { Studio.selectHandle(k + "_wrist"); snapToolBtn.clicked() })
        }
        ToolButton {
            id: presetBtn
            width: tools.bw
            vertical: true
            icon: "presets"
            text: root.t("studio.tool.presets")
            onClicked: popover.openAt(presetBtn, root.t("studio.preset.title"),
                                      Studio.presetIds.map(k => ({ "key": k, "text": root.t("studio.preset." + k), "icon": "person" })),
                                      (k) => Studio.applyPreset(k), true)
        }
        ToolButton {
            id: resetBtn
            width: tools.bw
            vertical: true
            icon: "reset"
            text: root.t("studio.tool.reset")
            onClicked: popover.openAt(resetBtn, root.t("studio.reset.title"), [
                { "key": "selected", "text": Studio.selectedHandle ? root.t("studio.reset.selected_named", { "part": root.t("studio.handle." + Studio.selectedHandle) })
                                                                    : root.t("studio.reset.selected"),
                  "icon": "reset", "enabled": Studio.selectedHandle.length > 0 },
                { "key": "pose", "text": root.t("studio.reset.pose"), "icon": "person" }
            ], (k) => k === "pose" ? Studio.resetPose() : Studio.resetSelected())
        }
        ToolButton {
            width: tools.bw
            vertical: true
            icon: "numbers"
            text: root.t("studio.tool.numbers")
            checked: root.numbersOpen
            onClicked: root.numbersOpen = !root.numbersOpen
        }
    }

    // =========================================================================================== zone B: the stage
    PoseStage {
        id: stage
        x: root.stageRect.x
        y: root.stageRect.y
        width: root.stageRect.width
        height: root.stageRect.height
        editable: Studio.hasDocument && !root.liveMirror
        rightInset: root.numbersOpen ? numbers.width + 30 : 0
        onRenameRequested: root.renameOpen = true
        opacity: root.liveMirror ? 0 : 1
        visible: opacity > 0.01
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    SelectionBar {
        id: selectionBar
        readonly property real room: root.stageRect.width - 60 - (root.numbersOpen ? numbers.width + 24 : 0)
        x: root.stageRect.x + 30 + Math.max(0, (room - width) / 2)
        y: root.stageRect.y + root.stageRect.height - height - 30
        width: Math.min(implicitWidth, room)
        compact: root.numbersOpen
        popover: popover
        visible: opacity > 0.01 && stage.visible
        Behavior on x { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
    }

    NumbersPanel {
        id: numbers
        readonly property real w: Math.min(700, root.stageRect.width * (root.landscape ? 0.40 : 0.5))
        x: root.stageRect.x + root.stageRect.width - (root.numbersOpen ? w + 24 : -40)
        y: root.stageRect.y + 24
        width: w
        height: root.stageRect.height - 48
        opacity: root.numbersOpen && stage.visible ? 1 : 0
        visible: opacity > 0.01
        Behavior on x { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
        onCloseRequested: root.numbersOpen = false
    }

    // =========================================================================================== zone C: sequence + report
    Item {
        id: editPanels
        anchors.fill: parent
        opacity: Studio.trying ? 0 : 1
        visible: opacity > 0.01 && Studio.hasDocument
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }

        SequencePanel {
            x: root.seqRect.x
            y: root.seqRect.y
            width: root.seqRect.width
            height: root.seqRect.height
            popover: popover
            onRenameRequested: root.renameOpen = true
            onPhotoRequested: root.photoOpen = true
        }
        ReportPanel {
            touchable: root.landscape
            x: root.reportRect.x
            y: root.reportRect.y
            width: root.reportRect.width
            height: root.reportRect.height
        }
    }

    // =========================================================================================== live modes
    TryOverlay {
        anchors.fill: parent
        mirror: root.stageRect
        panel: root.panelRect
    }
    CaptureOverlay {
        anchors.fill: parent
        area: root.stageRect
    }

    // =========================================================================================== sheets
    // Each sheet exists only while it is open (or still fading out): closed sheets cost no items, bindings or
    // pictures (the start sheet's library list and the photo grid are the largest parts of the studio).
    SheetSlot {
        open: root.homeOpen
        sourceComponent: HomeSheet {
            objectName: "homeSheet"
            open: root.homeOpen
            // with nothing open, closing the start sheet leaves the studio (back to the administrator area)
            onCloseRequested: Studio.hasDocument ? Studio.hideHome() : Studio.exit()
            onPicked: (action) => root.guard(() => { action(); Studio.hideHome() })
            onHistoryRequested: (exerciseId) => { root.versionsFor = exerciseId; root.versionsOpen = true }
        }
    }
    SheetSlot {
        open: root.saveOpen
        sourceComponent: SaveSheet {
            objectName: "saveSheet"
            open: root.saveOpen
            onCloseRequested: root.saveOpen = false
        }
    }
    SheetSlot {
        open: root.renameOpen
        sourceComponent: RenameSheet {
            objectName: "renameSheet"
            open: root.renameOpen
            onCloseRequested: root.renameOpen = false
        }
    }
    SheetSlot {
        open: root.photoOpen
        sourceComponent: PhotoSheet {
            objectName: "photoSheet"
            open: root.photoOpen
            onCloseRequested: { Studio.resetPhoto(); root.photoOpen = false }  // nothing is added
        }
    }
    SheetSlot {
        open: root.versionsOpen
        sourceComponent: VersionsSheet {
            objectName: "versionsSheet"
            open: root.versionsOpen
            exerciseId: root.versionsFor
            confirm: confirm
            onCloseRequested: root.versionsOpen = false
            onRestoreDone: { root.versionsOpen = false; Studio.hideHome() }
        }
    }
    Popover {
        id: popover
        anchors.fill: parent
    }
    ConfirmDialog {
        id: confirm
        anchors.fill: parent
    }
    // The administrator area closes itself after a while without input (Admin.idleLeft counts down its last
    // seconds); the studio says so where the author is looking. With unsaved changes the area waits longer and keeps a
    // recovery copy (the admin backend). "Keep working" resets the countdown.
    Item {
        id: idlePill
        objectName: "studioIdlePill"
        readonly property bool hasAdmin: typeof Admin !== "undefined" && Admin !== null
        readonly property int secondsLeft: hasAdmin ? Admin.idleLeft : -1
        z: 30
        visible: secondsLeft >= 0 && root.visible
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.landscape ? root.height - height - 60 : root.stageRect.y + 40
        width: Math.min(root.width - 2 * root.m, idleRow.implicitWidth + 2 * 44)
        height: 120
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: Theme.mix(Theme.glass, Theme.alpha(Theme.amber, 0.9), 0.16)
            border.width: Theme.hairline
            border.color: Theme.alpha(Theme.amber, 0.75)
        }
        MouseArea { anchors.fill: parent }  // a tap on the pill itself is not a tap on the stage
        Row {
            id: idleRow
            anchors.centerIn: parent
            spacing: 22
            SIcon { anchors.verticalCenter: parent.verticalCenter; name: "clock"; size: 52; color: Theme.amber }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, root.width - 2 * root.m - 2 * 44 - 52 - 44 - stayBtn.width)
                text: root.t(Studio.dirty ? "studio.idle.closing_dirty" : "studio.idle.closing", { "seconds": idlePill.secondsLeft })
                color: Theme.text
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.body
                font.weight: Theme.semibold
            }
            ToolButton {
                id: stayBtn
                objectName: "studioIdleStay"
                anchors.verticalCenter: parent.verticalCenter
                kind: "solid"
                accent: Theme.amber
                textSize: 38
                text: root.t("studio.idle.stay")
                onClicked: if (idlePill.hasAdmin) Admin.touch()
            }
        }
    }

    Toast {
        id: toast
        x: root.landscape ? root.colX : root.m
        width: root.landscape ? root.colW : root.width - 2 * root.m
        y: root.stageRect.y + 150
        z: 10
        Connections {
            target: Studio
            function onToast(key, kind) {
                toast.show(key.indexOf("studio.") === 0 ? I18n.t(key) : key, kind)
            }
        }
    }

    // =========================================================================================== keyboard
    readonly property bool keys: Studio.hasDocument && !root.saveOpen && !root.renameOpen && !root.homeOpen && !root.liveMirror
                                 && !root.photoOpen && !root.versionsOpen
    Shortcut { sequences: [StandardKey.Undo]; enabled: root.keys; onActivated: Studio.undo() }
    Shortcut { sequences: [StandardKey.Redo, "Ctrl+Y"]; enabled: root.keys; onActivated: Studio.redo() }
    Shortcut { sequence: "Ctrl+S"; enabled: Studio.hasDocument && !root.homeOpen; onActivated: root.saveOpen = true }
    Shortcut { sequence: "Space"; enabled: root.keys; onActivated: Studio.togglePlay() }
    Shortcut { sequence: "Delete"; enabled: root.keys; onActivated: Studio.deleteBeat(Studio.selectedBeat) }
    Shortcut { sequence: "M"; enabled: root.keys; onActivated: Studio.mirrorFlip() }
    Shortcut { sequence: "N"; enabled: root.keys; onActivated: root.numbersOpen = !root.numbersOpen }
    // One Escape for the whole studio: it closes the topmost layer (dialog, menu, sheet, live mode), else clears the
    // selection. On the start sheet with nothing open it leaves the studio, like its "back to admin" button.
    function escapeTop() {
        if (confirm.open) confirm.open = false
        else if (popover.open) popover.close()
        else if (root.versionsOpen) root.versionsOpen = false
        else if (root.photoOpen) { Studio.resetPhoto(); root.photoOpen = false }
        else if (root.renameOpen) { Studio.endGesture(); root.renameOpen = false }
        else if (root.saveOpen) root.saveOpen = false
        else if (root.homeOpen) Studio.hasDocument ? Studio.hideHome() : Studio.exit()
        else if (root.capturing) Studio.cancelCapture()
        else if (Studio.trying) Studio.stopTry()
        else if (root.numbersOpen) root.numbersOpen = false
        else Studio.clearSelection()
    }
    // Escape is a key handler, not a Shortcut: it must win over the application's own Escape shortcut (preview
    // windows quit on Escape) whenever the studio is on screen, so the studio takes the ShortcutOverride.
    focus: true
    Keys.onShortcutOverride: (event) => { if (event.key === Qt.Key_Escape) event.accepted = true }
    Keys.onEscapePressed: root.escapeTop()
    Component.onCompleted: forceActiveFocus()
    onVisibleChanged: if (visible) forceActiveFocus()
    Shortcut { sequence: "1"; enabled: root.keys; onActivated: stage.setView("front") }
    Shortcut { sequence: "2"; enabled: root.keys; onActivated: stage.setView("side") }
    Shortcut { sequence: "3"; enabled: root.keys; onActivated: stage.setView("three_quarter") }
    Shortcut { sequence: "4"; enabled: root.keys; onActivated: stage.setView("top") }
}
