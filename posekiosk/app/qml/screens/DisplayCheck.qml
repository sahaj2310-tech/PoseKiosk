// DisplayCheck - the start-up display check (posekiosk/app/displayfit.py, docs/HANDOVER.md 2.1), over everything on the
// kiosk display while Shell.displayFit.open: which screen was found (name, resolution, orientation, layout), a diagram
// of how the interface will sit on it, and four ways to fit it - Fit to this screen (recommended), Keep the tower
// layout, Rotate 90, Rotate 270 - plus "Remember for this screen".
//
// The check draws on its own re-flowed KioskCanvas that turns with the highlighted choice, so a rotation is previewed
// before it is confirmed (the kiosk canvas behind changes only on confirmation). The countdown runs in Python and
// confirms the default by itself. Mouse, touch and keyboard: tap a choice (double-tap confirms), arrows / Tab move,
// Enter or Space confirm, Esc takes the default now, R toggles "remember", L switches the language. Every input
// restarts the countdown. Sizes, colours and type come from Theme only.
import QtQuick
import Posekiosk
import Posekiosk.Native

FocusScope {
    id: root
    objectName: "displayCheck"

    readonly property QtObject fit: Shell.displayFit
    readonly property var choices: fit ? fit.choices : []
    readonly property var cur: {
        for (let i = 0; i < choices.length; i++)
            if (fit && choices[i].id === fit.current)
                return choices[i]
        return choices.length > 0 ? choices[0] : ({ "id": "auto", "rotation": 0, "reflow": true, "enabled": true })
    }
    readonly property var screenInfo: fit ? fit.screen : ({})
    /** Side by side (landscape and squarish surfaces) or stacked (tower, portrait). */
    readonly property bool wide: canvas.surfaceHeight < canvas.surfaceWidth * 1.1
    /** The highlighted choice keeps the fixed 1337 x 3840 surface (tower mode, or a tower-shaped screen). */
    readonly property bool fixedSurface: !cur.reflow || canvas.aspectClass === "tower"

    function title(id) { return I18n.revision, I18n.t("fit.option." + id + ".title") }
    function poke() { if (fit) fit.touch() }

    focus: true
    Component.onCompleted: forceActiveFocus()

    // Esc is ours while the check is open (Main.qml's preview Escape shortcut quits otherwise).
    Keys.onShortcutOverride: (event) => { event.accepted = event.key === Qt.Key_Escape }
    Keys.onPressed: (event) => {
        if (!fit)
            return
        const k = event.key
        const plain = !(event.modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
        if (k === Qt.Key_Up || k === Qt.Key_Left || k === Qt.Key_Backtab)
            fit.step(-1)
        else if (k === Qt.Key_Down || k === Qt.Key_Right || k === Qt.Key_Tab)
            fit.step(1)
        else if (k === Qt.Key_Return || k === Qt.Key_Enter || k === Qt.Key_Space)
            fit.confirm()
        else if (k === Qt.Key_Escape)
            fit.chooseDefault()
        else if (k === Qt.Key_R && plain)
            fit.setRemember(!fit.remember)
        else if (k === Qt.Key_L && plain) {
            Kiosk.setLanguage(I18n.otherLanguage())
            fit.touch()
        } else
            return
        event.accepted = true
    }

    // Nothing reaches the visitor screens underneath; any press restarts the countdown.
    MouseArea {
        anchors.fill: parent
        acceptedButtons: Qt.AllButtons
        hoverEnabled: true
        onPressed: root.poke()
        onWheel: (wheel) => { wheel.accepted = true }
    }

    KioskCanvas {
        id: canvas
        anchors.fill: parent
        reflow: true
        rotationDeg: root.cur.rotation
        letterboxColor: Theme.ink
        backgroundColor: Theme.ink

        Item {
            id: page
            width: canvas.surfaceWidth
            height: canvas.surfaceHeight

            // a soft light from the top edge
            Rectangle {
                width: parent.width
                height: Math.min(parent.height * 0.45, 1100)
                gradient: Gradient {
                    GradientStop { position: 0.0; color: Theme.alpha(Theme.aqua, 0.10) }
                    GradientStop { position: 1.0; color: Theme.alpha(Theme.aqua, 0.0) }
                }
            }

            Item {
                id: box
                readonly property bool tower: canvas.aspectClass === "tower"
                x: Theme.margin
                y: tower ? Theme.safeTop : Theme.s6
                width: page.width - 2 * Theme.margin
                height: (tower ? Theme.safeBottom : page.height - Theme.s6) - y

                Item {
                    id: content
                    readonly property real colW: Theme.canvasWidth - 2 * Theme.margin  // 1225
                    width: root.wide ? 2 * colW + Theme.s7 : colW
                    height: header.height + Theme.s5 + body.height + Theme.s5 + keys.height
                    scale: Math.min(1, box.width / width, box.height / height)
                    transformOrigin: Item.TopLeft
                    x: (box.width - width * scale) / 2
                    y: (box.height - height * scale) / 2

                    // ---------------------------------------------------------------------------- header
                    Item {
                        id: header
                        width: parent.width
                        height: Theme.pillHeight
                        Wordmark {
                            anchors.verticalCenter: parent.verticalCenter
                            size: Theme.textMd
                        }
                        PillButton {
                            objectName: "fitLanguage"
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            kind: "ghost"
                            icon: "language"
                            text: (I18n.revision, I18n.t("app.other_language_name"))
                            dwellEnabled: false
                            onClicked: {
                                Kiosk.setLanguage(I18n.otherLanguage())
                                root.poke()
                            }
                        }
                    }

                    Item {
                        id: body
                        y: header.height + Theme.s5
                        width: parent.width
                        height: root.wide ? Math.max(colA.height, colB.height) : colA.height + Theme.s6 + colB.height

                        // ------------------------------------------------------------ what was found
                        Column {
                            id: colA
                            width: content.colW
                            spacing: Theme.s5

                            Label {
                                width: parent.width
                                key: "fit.title"
                                role: "heading"
                            }
                            Label {
                                width: parent.width
                                key: "fit.reason." + (root.fit ? root.fit.reason : "first")
                                role: "instruction"
                            }

                            Panel {
                                id: card
                                objectName: "fitScreenCard"
                                width: parent.width
                                height: cardCol.height + 2 * padding
                                padding: Theme.s5
                                Column {
                                    id: cardCol
                                    width: card.width - 2 * card.padding
                                    spacing: Theme.s3
                                    Label {
                                        key: "fit.found"
                                        color: Theme.muted
                                    }
                                    Label {
                                        objectName: "fitScreenName"
                                        width: parent.width
                                        text: root.screenInfo.virtual ? (I18n.revision, I18n.t("fit.preview_window"))
                                                                      : String(root.screenInfo.name || "")
                                        size: Theme.textMd
                                        weight: Theme.semibold
                                        maximumLineCount: 2
                                        elide: Text.ElideRight
                                    }
                                    Row {
                                        id: facts
                                        width: parent.width
                                        spacing: Theme.s4
                                        readonly property real cell: (width - 2 * spacing) / 3
                                        Fact {
                                            width: facts.cell
                                            labelKey: "fit.resolution"
                                            value: (root.screenInfo.width || 0) + " × " + (root.screenInfo.height || 0)
                                        }
                                        Fact {
                                            width: facts.cell
                                            labelKey: "fit.orientation"
                                            value: (I18n.revision, I18n.t("fit.orient." + (root.screenInfo.orientation || "landscape")))
                                        }
                                        Fact {
                                            objectName: "fitLayoutClass"
                                            width: facts.cell
                                            labelKey: "fit.layout"
                                            value: (I18n.revision, I18n.t("fit.class." + (root.cur.reflow ? canvas.aspectClass : "fixed")))
                                            accent: true
                                        }
                                    }
                                    Label {
                                        visible: (root.screenInfo.windowsDeg || 0) !== 0
                                        width: parent.width
                                        key: "fit.windows_turned"
                                        args: ({ "deg": root.screenInfo.windowsDeg || 0 })
                                        color: Theme.muted
                                    }
                                }
                            }

                            Panel {
                                id: diagramPanel
                                width: parent.width
                                height: root.wide ? 900 : 700
                                padding: Theme.s4
                                Diagram {
                                    anchors.fill: parent
                                }
                            }
                        }

                        // ------------------------------------------------------------ the choices
                        Column {
                            id: colB
                            x: root.wide ? content.colW + Theme.s7 : 0
                            y: root.wide ? 0 : colA.height + Theme.s6
                            width: content.colW
                            spacing: Theme.s4

                            Label {
                                width: parent.width
                                key: "fit.choose"
                                size: Theme.textMd
                                weight: Theme.semibold
                            }
                            Repeater {
                                model: root.choices
                                delegate: OptionRow {}
                            }
                            Label {
                                visible: root.fit !== null && root.fit.pinnedRotation >= 0
                                width: parent.width
                                key: "fit.pinned"
                                args: ({ "deg": root.fit ? root.fit.pinnedRotation : 0 })
                                color: Theme.amber
                            }
                            RememberRow {
                                width: parent.width
                            }
                            PillButton {
                                objectName: "fitConfirm"
                                width: parent.width
                                kind: "solid"
                                accent: Theme.aqua
                                icon: "check"
                                text: (I18n.revision, I18n.t("fit.confirm"))
                                textSize: Theme.textMd
                                dwellEnabled: false
                                onClicked: if (root.fit) root.fit.confirm()
                            }
                            Column {
                                objectName: "fitCountdown"
                                width: parent.width
                                spacing: Theme.s2
                                Label {
                                    width: parent.width
                                    horizontalAlignment: Text.AlignHCenter
                                    key: "fit.countdown"
                                    args: ({ "seconds": root.fit ? root.fit.secondsLeft : 0,
                                             "choice": root.title(root.fit ? root.fit.defaultChoice : "auto") })
                                    color: Theme.textSoft
                                }
                                Rectangle {
                                    width: parent.width
                                    height: Theme.s2
                                    radius: height / 2
                                    color: Theme.track
                                    Rectangle {
                                        height: parent.height
                                        radius: height / 2
                                        color: Theme.aqua
                                        width: parent.width * Theme.clamp(root.fit ? root.fit.secondsLeft / Math.max(1, root.fit.seconds) : 0, 0, 1)
                                        Behavior on width { NumberAnimation { duration: 950; easing.type: Easing.Linear } }
                                    }
                                }
                            }
                            Label {
                                width: parent.width
                                key: "fit.later"
                                color: Theme.muted
                            }
                        }
                    }

                    // ---------------------------------------------------------------------------- keys
                    Label {
                        id: keys
                        y: body.y + body.height + Theme.s5
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        key: "fit.keys"
                        color: Theme.muted
                    }
                }
            }
        }
    }

    // ========================================================================================================== parts
    /** A labelled value of the screen card. */
    component Fact: Column {
        id: fact
        property string labelKey: ""
        property string value: ""
        property bool accent: false
        spacing: Theme.s1
        Label {
            width: fact.width
            key: fact.labelKey
            color: Theme.muted
        }
        Label {
            width: fact.width
            text: fact.value
            size: Theme.textMd
            weight: Theme.semibold
            color: fact.accent ? Theme.aqua : Theme.text
            wrapMode: Text.NoWrap
            fontSizeMode: Text.HorizontalFit
            minimumPixelSize: Theme.textXs
        }
    }

    /** One of the four choices: radio, a small picture of the mode, its name and what it does. */
    component OptionRow: Item {
        id: opt
        required property var modelData
        required property int index
        readonly property bool selected: root.fit !== null && root.fit.current === modelData.id
        objectName: "fitOption_" + modelData.id
        width: colB.width
        height: Math.max(Theme.pillHeight + Theme.s5, texts.height + 2 * Theme.s4)
        enabled: modelData.enabled === true
        opacity: enabled ? 1 : 0.4

        Rectangle {
            anchors.fill: parent
            radius: Theme.radiusMd
            color: opt.selected ? Theme.alpha(Theme.aqua, 0.14)
                 : hover.hovered ? Theme.alpha(Theme.text, 0.06) : Theme.alpha(Theme.panel, 0.92)
            border.width: opt.selected ? Theme.stroke - 2 : Theme.hairline
            border.color: opt.selected ? Theme.aqua : Theme.edge
            Behavior on color { ColorAnimation { duration: Theme.fast } }
        }
        Rectangle {
            id: radio
            x: Theme.s4
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.s5
            height: width
            radius: width / 2
            color: "transparent"
            border.width: Theme.stroke - 1
            border.color: opt.selected ? Theme.aqua : Theme.edge
            Rectangle {
                anchors.centerIn: parent
                width: parent.width / 2
                height: width
                radius: width / 2
                color: Theme.aqua
                visible: opt.selected
            }
        }
        Glyph {
            id: glyph
            x: radio.x + radio.width + Theme.s4
            anchors.verticalCenter: parent.verticalCenter
            width: 112
            height: 112
            mode: opt.modelData.id
            active: opt.selected
        }
        Column {
            id: texts
            x: glyph.x + glyph.width + Theme.s4
            width: opt.width - x - Theme.s4
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.s1
            Item {
                width: parent.width
                height: optTitle.height
                Label {
                    id: optTitle
                    width: parent.width - (badge.visible ? badge.width + Theme.s3 : 0)
                    text: root.title(opt.modelData.id)
                    size: Theme.textMd
                    weight: Theme.semibold
                    wrapMode: Text.NoWrap
                    fontSizeMode: Text.HorizontalFit
                    minimumPixelSize: Theme.textSm
                }
                Rectangle {
                    id: badge
                    visible: opt.modelData.recommended === true
                    anchors.right: parent.right
                    anchors.verticalCenter: optTitle.verticalCenter
                    width: badgeText.implicitWidth + 2 * Theme.s3
                    height: badgeText.implicitHeight + Theme.s2
                    radius: height / 2
                    color: Theme.alpha(Theme.aqua, 0.16)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.aqua, 0.7)
                    Label {
                        id: badgeText
                        anchors.centerIn: parent
                        key: "fit.recommended"
                        size: Theme.textXs
                        weight: Theme.semibold
                        color: Theme.aqua
                    }
                }
            }
            Label {
                width: parent.width
                key: "fit.option." + opt.modelData.id + ".desc"
                color: Theme.muted
                maximumLineCount: 2
                elide: Text.ElideRight
            }
        }
        HoverHandler { id: hover; enabled: opt.enabled }
        TapHandler {
            enabled: opt.enabled
            gesturePolicy: TapHandler.ReleaseWithinBounds
            onTapped: {
                Theme.tone("select")
                root.fit.highlight(opt.modelData.id)
            }
            onDoubleTapped: root.fit.choose(opt.modelData.id)
        }
    }

    /** A small picture of a fit mode: fill the screen, a tower with bars, or a quarter turn. */
    component Glyph: Item {
        id: g
        property string mode: "auto"
        property bool active: false
        readonly property color tint: active ? Theme.aqua : Theme.muted
        readonly property bool turn: mode === "rotate_90" || mode === "rotate_270"

        Rectangle {  // a landscape screen
            visible: !g.turn
            anchors.centerIn: parent
            width: g.width
            height: g.width * 0.62
            radius: Theme.radiusSm / 2
            color: "transparent"
            border.width: Theme.stroke - 2
            border.color: g.tint
            Rectangle {
                anchors.centerIn: parent
                width: g.mode === "tower" ? parent.height * 0.42 : parent.width - 4 * Theme.stroke
                height: parent.height - 4 * Theme.stroke
                radius: 4
                color: Theme.alpha(g.tint, g.active ? 0.55 : 0.35)
            }
        }
        Icon {
            visible: g.turn
            anchors.centerIn: parent
            size: g.width * 0.9
            name: "turn"
            flipped: g.mode === "rotate_270"
            color: g.tint
        }
        Text {
            visible: g.turn
            anchors.centerIn: parent
            text: g.mode === "rotate_90" ? "90" : "270"
            color: g.tint
            font.family: Theme.fontFamily
            font.pixelSize: Theme.textXs * 0.8
            font.weight: Theme.black
        }
    }

    /** "Remember for this screen" (on by default). */
    component RememberRow: Item {
        id: rem
        readonly property bool on: root.fit !== null && root.fit.remember
        objectName: "fitRemember"
        height: Math.max(Theme.pillHeight, remTexts.height + 2 * Theme.s2)
        Rectangle {
            id: tick
            x: Theme.s4
            anchors.verticalCenter: parent.verticalCenter
            width: Theme.s5 + Theme.s1
            height: width
            radius: Theme.radiusSm
            color: rem.on ? Theme.aqua : "transparent"
            border.width: Theme.stroke - 1
            border.color: rem.on ? Theme.aqua : Theme.edge
            Icon {
                anchors.centerIn: parent
                size: parent.width * 0.8
                name: "check"
                color: Theme.ink
                visible: rem.on
            }
        }
        Column {
            id: remTexts
            x: tick.x + tick.width + Theme.s4
            width: rem.width - x
            anchors.verticalCenter: parent.verticalCenter
            spacing: Theme.s1
            Label {
                width: parent.width
                key: "fit.remember"
                size: Theme.textMd
                weight: Theme.semibold
                maximumLineCount: 2
            }
            Label {
                width: parent.width
                key: rem.on ? "fit.remember_on" : "fit.remember_off"
                color: Theme.muted
            }
        }
        TapHandler {
            onTapped: {
                Theme.tone("tick")
                root.fit.setRemember(!rem.on)
            }
        }
    }

    /** The screen as the viewer will see it with the highlighted choice, and where the interface sits on it: the
     *  zones of the surface (screens/Layout.qml), black bars where the fixed tower surface does not fill it. */
    component Diagram: Item {
        id: dg
        objectName: "fitDiagram"
        readonly property real sw: Math.max(1, canvas.availableWidth)
        readonly property real sh: Math.max(1, canvas.availableHeight)
        readonly property real k: Math.min(width / sw, (height - caption.height - Theme.s4) / sh) * 0.94
        readonly property string cls: canvas.aspectClass
        // the surface the kiosk will use (KioskCanvas rules), in canvas units
        readonly property real surfW: root.fixedSurface ? Theme.canvasWidth : (cls === "portrait" ? Theme.canvasWidth : sw / sh * canvas.landscapeHeight)
        readonly property real surfH: root.fixedSurface ? Theme.canvasHeight : (cls === "portrait" ? sh / sw * Theme.canvasWidth : canvas.landscapeHeight)
        readonly property bool bars: Math.abs(surfW / surfH - sw / sh) > 0.02

        Rectangle {  // the panel's frame
            id: bezel
            anchors.horizontalCenter: parent.horizontalCenter
            y: (dg.height - caption.height - Theme.s4 - height) / 2
            width: dg.sw * dg.k + 2 * Theme.s2
            height: dg.sh * dg.k + 2 * Theme.s2
            radius: Theme.radiusSm
            color: Theme.panel
            border.width: Theme.hairline
            border.color: Theme.edge
        }
        Item {
            id: glass
            anchors.centerIn: bezel
            width: dg.sw * dg.k
            height: dg.sh * dg.k
            clip: true
            Rectangle { anchors.fill: parent; color: Theme.ink }

            Item {
                id: ui
                readonly property real s: Math.min(glass.width / dg.surfW, glass.height / dg.surfH)
                width: dg.surfW * s
                height: dg.surfH * s
                anchors.centerIn: parent
                Rectangle { anchors.fill: parent; color: Theme.panel }
                Layout {
                    id: lay
                    w: dg.surfW
                    h: dg.surfH
                    aspect: root.fixedSurface ? "tower" : dg.cls
                }
                Zone { r: lay.crown; s: ui.s; fill: Theme.alpha(Theme.text, 0.08) }
                Zone {
                    r: lay.mirror; s: ui.s; fill: Theme.alpha(Theme.aqua, 0.12); edge: Theme.alpha(Theme.aqua, 0.6)
                    icon: "person"; tint: Theme.aqua; labelKey: "fit.zone.mirror"
                }
                Zone {
                    r: lay.coach; s: ui.s; fill: Theme.alpha(Theme.violet, 0.14); edge: Theme.alpha(Theme.violet, 0.5)
                    icon: "stretch"; tint: Theme.violet; labelKey: "fit.zone.coach"
                }
                Zone { r: lay.plinth; s: ui.s; fill: Theme.alpha(Theme.text, 0.08) }
                Rectangle {
                    anchors.fill: parent
                    color: "transparent"
                    border.width: Theme.hairline
                    border.color: Theme.alpha(Theme.aqua, 0.8)
                }
            }
        }
        Label {
            id: caption
            objectName: "fitDiagramCaption"
            anchors.bottom: parent.bottom
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: (I18n.revision, I18n.t(dg.bars ? "fit.result.bars" : "fit.result.fill"))
                  + (root.cur.rotation !== 0 ? " · " + I18n.t("fit.result.turned", { "deg": root.cur.rotation }) : "")
            color: Theme.textSoft
        }
    }

    /** One zone of the interface in the diagram. */
    component Zone: Rectangle {
        id: zone
        property rect r
        property real s: 1
        property color fill: Theme.panel
        property color edge: "transparent"
        property string icon: ""
        property color tint: Theme.muted
        property string labelKey: ""
        x: r.x * s + Theme.hairline
        y: r.y * s + Theme.hairline
        width: Math.max(0, r.width * s - 2 * Theme.hairline)
        height: Math.max(0, r.height * s - 2 * Theme.hairline)
        radius: Math.min(width, height) > 40 ? 6 : 2
        color: fill
        border.width: edge.a > 0 ? Theme.hairline : 0
        border.color: edge
        Column {
            anchors.centerIn: parent
            spacing: Theme.s1
            visible: zone.icon.length > 0 && zone.height > 90 && zone.width > 70
            Icon {
                anchors.horizontalCenter: parent.horizontalCenter
                name: zone.icon
                color: zone.tint
                size: Math.min(zone.width, zone.height) * 0.42
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                visible: zone.labelKey.length > 0 && zone.width > 100 && zone.height > 130
                text: (I18n.revision, I18n.t(zone.labelKey))
                color: zone.tint
                font.family: Theme.fontFamily
                font.pixelSize: Theme.textXs
                font.weight: Theme.semibold
            }
        }
    }
}
