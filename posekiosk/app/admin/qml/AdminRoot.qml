// AdminRoot - the administrator area (UI_DESIGN 7): the PIN gate, then the shell with navigation and the pages.
//
// Landscape (the dev monitor, a 3840 x 2160 surface): a navigation rail on the left and the page on the right.
// Tower and portrait (1337 units wide): the title (information only, above head height), then from y 400 the reach
// band of a standing administrator: a 3 x 3 grid of page tiles, the language / lock / exit row, and the page, whose
// viewport ends at y 3000 (about 0.5 m above the floor) and scrolls its last control up into the band (AdmPage's
// bottom margin). The bottom strip (shin height on the totem) only says what state the kiosk is in. Mouse, keyboard
// and touch work everywhere; text is never below 36 units.
//
// Unsaved drafts (Courses, Play zone): Admin asks before a page change, lock, leave or the Pose Studio
// (Admin.pending); the question is shown here with Save, Discard and Cancel.
import QtQuick
import QtQuick.Layouts
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native

FocusScope {
    id: root
    objectName: "adminRoot"

    property QtObject layout: null
    readonly property bool wide: width > 2000
    readonly property real margin: wide ? 64 : 60
    /** Tower canvas coordinates as they are; a shorter portrait screen scales them. */
    readonly property real k: height > 3400 ? 1 : height / 3840
    readonly property var pageFiles: ({
        "dashboard": "DashboardPage.qml", "camera": "CameraPage.qml", "zone": "ZonePage.qml",
        "library": "LibraryPage.qml", "courses": "CoursesPage.qml", "settings": "SettingsPage.qml",
        "data": "DataPage.qml", "diagnostics": "DiagnosticsPage.qml"
    })

    focus: true

    /** Ask a question in a modal sheet (see AdmConfirm.ask). */
    function ask(spec) { confirm.ask(spec) }
    /** Open an exercise in the Pose Studio ("" = the start sheet) - APP_CONTRACT 7: Admin.openStudio(id) tells the
     *  studio what to open (Studio.open(id)) after asking about unsaved drafts, then switches to mode studio. */
    function openStudio(exerciseId) { Admin.openStudio(exerciseId || "") }
    function exitToVisitors() { Admin.leave() }

    // ---- unsaved drafts: Admin.pending asks; the answer goes back with Admin.resolvePending
    property bool _askingDrafts: false
    function askDrafts() {
        const p = Admin.pending
        if (!p || !p.action) {
            if (_askingDrafts && confirm.shown)
                confirm._finish()  // answered elsewhere (or the area closed itself): no answer from here
            _askingDrafts = false
            return
        }
        const names = (p.drafts || []).map(d => Adm.t("admin.nav." + d)).join(" · ")
        _askingDrafts = true
        confirm.ask({
            "title": "admin.drafts.title",
            "bodyText": Adm.t("admin.drafts.body", { "pages": names }),
            "tone": "info",
            "icon": "warn",
            "confirm": "admin.drafts.save",
            "confirmIcon": "check",
            "alt": "admin.drafts.discard",
            "altIcon": "refresh",
            "onConfirm": () => { root._askingDrafts = false; Admin.resolvePending("save") },
            "onAlt": () => { root._askingDrafts = false; Admin.resolvePending("discard") },
            "onCancel": () => { root._askingDrafts = false; Admin.resolvePending("cancel") }
        })
    }
    Connections {
        target: Admin
        function onPendingChanged() { root.askDrafts() }
    }

    // ------------------------------------------------------------------------------------------------ backdrop
    // the Aurora Night sky, calmer than the stage's: no drift, two still pools of light (off in high contrast)
    Rectangle {
        anchors.fill: parent
        gradient: Gradient {
            GradientStop { position: 0.0; color: Theme.ink }
            GradientStop { position: 1.0; color: Theme.mix(Theme.ink, Theme.sky, 0.8) }
        }
    }
    Repeater {
        model: Theme.haloScale > 0 ? [
            { "c": Theme.aqua, "fx": 0.92, "fy": 0.04, "a": 0.10 },
            { "c": Theme.grape, "fx": 0.04, "fy": 0.92, "a": 0.18 }
        ] : []
        Shape {
            id: pool
            required property var modelData
            readonly property real rad: Math.max(root.width, root.height) * 0.55
            width: rad * 2
            height: rad * 2
            x: root.width * modelData.fx - rad
            y: root.height * modelData.fy - rad
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: "transparent"
                fillGradient: RadialGradient {
                    centerX: pool.rad; centerY: pool.rad; centerRadius: pool.rad
                    focalX: pool.rad; focalY: pool.rad
                    GradientStop { position: 0.0; color: Theme.alpha(pool.modelData.c, pool.modelData.a) }
                    GradientStop { position: 0.45; color: Theme.alpha(pool.modelData.c, pool.modelData.a * 0.35) }
                    GradientStop { position: 1.0; color: Theme.alpha(pool.modelData.c, 0) }
                }
                PathAngleArc { centerX: pool.rad; centerY: pool.rad; radiusX: pool.rad; radiusY: pool.rad; startAngle: 0; sweepAngle: 360 }
            }
        }
    }
    // a faint technical grid behind everything: this is the workshop, not the stage
    Repeater {
        model: Math.ceil(root.width / 160)
        Rectangle {
            required property int index
            x: index * 160
            width: 1
            height: root.height
            color: Theme.alpha(Theme.muted, 0.035)
        }
    }

    // ------------------------------------------------------------------------------------------------ PIN gate
    Loader {
        id: gate
        anchors.fill: parent
        active: !Admin.unlocked
        opacity: active ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.slow } }
        sourceComponent: Item {
            Wordmark {
                enabled: false  // (its hold-to-open-admin gesture means nothing here)
                x: root.margin
                y: root.wide ? root.margin : 150
                size: Theme.textSm
                color: Theme.alpha(Theme.text, 0.72)
            }
            PinPad {
                anchors.fill: parent
                wide: root.wide
                focus: true
                onExitRequested: root.exitToVisitors()
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ the shell
    Item {
        id: shell
        anchors.fill: parent
        visible: opacity > 0.01
        opacity: Admin.unlocked ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }

        // ---------------- landscape rail
        Item {
            id: rail
            visible: root.wide
            x: 0
            y: 0
            width: 620
            height: parent.height
            Rectangle {
                anchors.fill: parent
                color: Theme.alpha(Theme.panel, 0.65)
                Rectangle { anchors.right: parent.right; width: Adm.hairline; height: parent.height; color: Theme.line }
            }
            Column {
                x: root.margin
                y: root.margin
                spacing: 10
                Wordmark { enabled: false; size: Theme.textSm; color: Theme.alpha(Theme.text, 0.8) }
                AdmText { role: "heading"; key: "admin.shell.title" }
            }
            AdmNav {
                id: railNav
                x: 40
                y: 300
                width: rail.width - 80
                vertical: true
                onStudioRequested: root.openStudio("")
            }
            Column {
                x: 40
                width: rail.width - 80
                anchors.bottom: parent.bottom
                anchors.bottomMargin: root.margin
                spacing: Adm.gapSm
                KioskModeChip { width: parent.width }
                Row {
                    spacing: Adm.gapSm
                    AdmButton {
                        compact: true
                        icon: "language"
                        text: Adm.t("app.other_language_name")
                        kind: "ghost"
                        onClicked: Kiosk.choose("language")
                    }
                    AdmButton { compact: true; icon: "lock"; key: "admin.shell.lock"; kind: "ghost"; onClicked: Admin.lock() }
                }
                AdmButton {
                    width: parent.width
                    icon: "exit"
                    key: "admin.shell.exit"
                    kind: "secondary"
                    onClicked: root.exitToVisitors()
                }
            }
        }

        // ---------------- tower: title (information), then the reach band: tiles, shell actions, the page
        Item {
            id: towerTop
            visible: !root.wide
            x: root.margin
            y: 150
            width: parent.width - 2 * root.margin
            // the band starts at canvas y 400: the first row of tiles is centred just below it
            readonly property real bandY: Math.round(345 * root.k)
            height: shellRow.y + shellRow.height
            ColumnLayout {
                id: header
                width: parent.width
                spacing: 4
                Wordmark { enabled: false; size: Adm.caption + 4; color: Theme.alpha(Theme.text, 0.72) }
                AdmText { role: "title"; key: "admin.shell.title" }
            }
            AdmNav {
                id: towerNav
                y: Math.max(header.height + Adm.gap, towerTop.bandY - towerTop.y)
                width: parent.width
                vertical: false
                onStudioRequested: root.openStudio("")
            }
            // language, lock and exit: in reach, under the tiles (never at the top edge of the totem)
            Grid {
                id: shellRow
                y: towerNav.y + towerNav.height + Adm.gapSm
                width: parent.width
                columns: 3
                columnSpacing: Adm.gapSm
                readonly property real cellW: (width - 2 * columnSpacing) / 3
                AdmButton {
                    width: shellRow.cellW
                    compact: true
                    icon: "language"
                    text: Adm.t("app.other_language_name")
                    kind: "ghost"
                    onClicked: Kiosk.choose("language")
                }
                AdmButton { width: shellRow.cellW; compact: true; icon: "lock"; key: "admin.shell.lock"; kind: "ghost"; onClicked: Admin.lock() }
                AdmButton { width: shellRow.cellW; compact: true; icon: "exit"; key: "admin.shell.exit"; kind: "secondary"; onClicked: root.exitToVisitors() }
            }
        }

        // ---------------- the page
        Item {
            id: pageArea
            x: root.wide ? rail.width + root.margin : root.margin
            y: root.wide ? root.margin : towerTop.y + towerTop.height + Adm.gap
            width: parent.width - x - root.margin
            // tower: the viewport ends at canvas y 3000 (below it is shin height)
            height: root.wide ? parent.height - y - root.margin : Math.min(parent.height - 200, Math.round(3000 * root.k)) - y

            Loader {
                id: pageLoader
                anchors.fill: parent
                opacity: 0
                property string shown: ""
                function load(page) {
                    const file = root.pageFiles[page]
                    if (!file || page === shown)
                        return
                    shown = page
                    swap.stop()
                    swap.file = file
                    swap.start()
                }
                SequentialAnimation {
                    id: swap
                    property string file: ""
                    NumberAnimation { target: pageLoader; property: "opacity"; to: 0; duration: pageLoader.item ? Theme.fast : 0 }
                    ScriptAction { script: pageLoader.setSource(Qt.resolvedUrl(swap.file), { "host": root }) }
                    ParallelAnimation {
                        NumberAnimation { target: pageLoader; property: "opacity"; to: 1; duration: Theme.slow; easing.type: Theme.easing }
                        NumberAnimation { target: pageLoader; property: "y"; from: 30; to: 0; duration: Theme.slow; easing.type: Theme.easing }
                    }
                }
            }
            Connections {
                target: Admin
                function onPageChanged() { if (Admin.unlocked) pageLoader.load(Admin.page) }
                function onUnlockedChanged() { if (Admin.unlocked) pageLoader.load(Admin.page) }
            }
            Component.onCompleted: if (Admin.unlocked) pageLoader.load(Admin.page)
        }

        // ---------------- tower status strip (below the reach band: information only)
        Item {
            visible: !root.wide
            x: root.margin
            width: parent.width - 2 * root.margin
            y: pageArea.y + pageArea.height + Adm.gap
            height: 120
            Rectangle { width: parent.width; height: Adm.hairline; color: Theme.line }
            KioskModeChip { y: 30; width: parent.width }
        }
    }

    // ------------------------------------------------------------------------------------------------ overlays
    // a voluntary PIN change (from Settings) runs over the shell
    Loader {
        anchors.fill: parent
        active: Admin.unlocked && Admin.pin.changing && Admin.pin.voluntary
        z: 40
        sourceComponent: Item {
            Rectangle { anchors.fill: parent; color: Theme.alpha(Theme.ink, 0.94) }
            TapHandler { }
            PinPad { anchors.fill: parent; wide: root.wide; focus: true; onExitRequested: Admin.pin.cancel() }
        }
    }

    // closing-soon notice
    Item {
        z: 45
        visible: Admin.unlocked && Admin.idleLeft >= 0
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.wide ? root.height - 220 : pageArea.y + 30
        width: idleRow.implicitWidth + 2 * Adm.pad
        height: 120
        Rectangle {
            anchors.fill: parent
            radius: height / 2
            color: Theme.mix(Theme.glass, Theme.alpha(Adm.warn, 0.9), 0.14)
            border.width: Adm.hairline
            border.color: Theme.alpha(Adm.warn, 0.7)
        }
        Row {
            id: idleRow
            anchors.centerIn: parent
            spacing: Adm.gapSm
            AdmIcon { anchors.verticalCenter: parent.verticalCenter; name: "clock"; size: 52; color: Adm.warn }
            AdmText {
                anchors.verticalCenter: parent.verticalCenter
                role: "label"
                text: Adm.t("admin.shell.closing", { "seconds": Admin.idleLeft })
            }
            AdmButton { compact: true; key: "admin.shell.stay"; kind: "ghost"; accent: Adm.warn; onClicked: Admin.touch() }
        }
    }

    Toast {
        id: toast
        z: 60
        anchors.horizontalCenter: parent.horizontalCenter
        y: root.wide ? 60 : 60
        width: Math.min(parent.width - 2 * root.margin, 2200)
        duration: 3200
    }
    Connections {
        target: Admin
        function onToast(key, args, tone) {
            toast.show(Adm.t(key, args), tone === "error" ? "warning" : (tone === "warn" ? "warning" : (tone === "success" ? "success" : "info")))
        }
    }

    AdmConfirm { id: confirm }
}
