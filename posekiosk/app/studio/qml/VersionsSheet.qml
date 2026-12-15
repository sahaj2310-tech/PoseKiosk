// VersionsSheet - the kept older versions of an exercise (the last five saves): when each was in use, a preview of
// its most telling key pose, and "restore" after a confirmation. A restore is a new save - the version in use now goes
// to the history like any save, so it can be undone the same way.
//
// Tower: in the reach band (y 400 - 3000), "restore" in the title row, the preview above the list. Landscape: the list
// (40 %) with "restore" under it, a tall preview beside it (60 %).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Sheet {
    id: root

    /** Exercise whose versions are shown ("" = the open one). */
    property string exerciseId: ""
    property var confirm: null
    property int selected: 0

    signal restoreDone()

    title: (I18n.revision, I18n.t("studio.versions.title"))
    // Portrait: as tall as its content (at most five versions), at most the whole screen; the height is set, not
    // bound, as in PhotoSheet (the content's height follows the width, which lives in the same `frame`).
    readonly property real _chrome: 2 * 48 + 134  // the panel's padding, the title row and its gap (Sheet)
    readonly property real _room: tall ? bandBottom - bandTop : height - 240
    readonly property real maxBodyH: _room - _chrome
    readonly property real rowH: 150
    readonly property real previewH: Math.min(700, maxBodyH * 0.4)
    property real _fitH: _room
    function _fit() { _fitH = Math.max(700, Math.min(_room, body.neededH + _chrome)) }
    frame: wide ? Qt.rect(40, 180, width - 80, height - 240) : band(_fitH)
    onHeightChanged: Qt.callLater(_fit)
    onWidthChanged: Qt.callLater(_fit)
    Component.onCompleted: { Qt.callLater(_fit); if (open) _start() }  // (created open: StudioRoot loads sheets on demand)

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function pick(v) { return (I18n.revision, I18n.pick(v)) }

    readonly property bool wide: width > height
    readonly property var rows: Studio.versions
    readonly property var current: rows.length > 0 ? rows[Math.min(selected, rows.length - 1)] : null

    function _start() { selected = 0; Studio.listVersions(exerciseId) }
    onOpenChanged: if (open) _start()

    readonly property bool canRestore: root.current !== null && root.current.ok && !Studio.restoring
    actions: [
        ToolButton {
            objectName: root.wide ? "restoreTitle" : "restoreButton"
            visible: !root.wide
            icon: "history"
            kind: "solid"
            accent: Theme.violet
            textSize: 40
            text: root.t("studio.versions.restore")
            enabled: root.canRestore
            onClicked: root.restore()
        }
    ]

    function restore() {
        const row = root.current
        if (!row || !row.ok)
            return
        const id = Studio.versionsFor
        const unsaved = Studio.dirty && Studio.exerciseId === id
        const body = root.t("studio.versions.restore_body") + (unsaved ? "\n" + root.t("studio.versions.unsaved") : "")
        const run = () => { Studio.restoreVersion(id, row.version) }
        if (root.confirm)
            root.confirm.ask(run, root.t("studio.versions.restore_q", { "date": row.saved }),
                             root.t("studio.versions.restore_yes"), body)
        else
            run()
    }

    Connections {
        target: Studio
        function onToast(key, kind) {
            if (key === "studio.versions.restored" && root.open)
                root.restoreDone()
        }
    }

    Item {
        id: body
        anchors.fill: parent
        /** (portrait) what the sheet's content needs: the lead, the preview, every version (or the empty line). */
        readonly property real neededH: lead.height + 30
                                        + (root.rows.length > 0 ? root.previewH + 30 + root.rows.length * (root.rowH + 14)
                                                                : 10 + emptyText.height + 40)
        onNeededHChanged: Qt.callLater(root._fit)

        Text {
            id: lead
            width: parent.width
            text: root.t("studio.versions.kept")
            color: Theme.muted
            wrapMode: Text.WordWrap
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
        }
        Text {
            id: emptyText
            y: lead.height + 40
            width: parent.width
            visible: Studio.versionsLoading || root.rows.length === 0
            text: root.t(Studio.versionsLoading ? "studio.versions.loading" : "studio.versions.empty")
            color: Theme.textSoft
            wrapMode: Text.WordWrap
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.label
        }

        // ------------------------------------------------------------ preview of the selected version
        Item {
            id: preview
            visible: root.current !== null
            x: root.wide ? parent.width * 0.4 + 24 : 0
            y: lead.height + 30
            width: root.wide ? parent.width * 0.6 - 24 : parent.width
            height: root.wide ? parent.height - y : root.previewH
            Rectangle {
                anchors.fill: parent
                radius: 40
                color: Theme.alpha(Theme.panel, 0.7)
                border.width: Theme.hairline
                border.color: Theme.glassEdge
            }
            MannequinItem {
                id: figure
                x: 24
                y: 24
                width: parent.width * 0.42
                height: parent.height - 48
                drawStyle: "thumbnail"
                mirrored: true
                showFloor: true
                accent: Theme.violet
                zoom: 0.92
                pitch: 6
                property real sway: 0
                yaw: sway
                SequentialAnimation on sway {
                    loops: Animation.Infinite
                    running: preview.visible && root.open
                    NumberAnimation { from: 0; to: 18; duration: 1800; easing.type: Easing.OutSine }
                    NumberAnimation { from: 18; to: -18; duration: 3600; easing.type: Easing.InOutSine }
                    NumberAnimation { from: -18; to: 0; duration: 1800; easing.type: Easing.InSine }
                }
                readonly property var thumb: root.current && root.current.thumb ? root.current.thumb : []
                function show() { if (thumb.length === 96) setPoseSpec(thumb); else setPoseSpec({}) }
                onThumbChanged: show()
                Component.onCompleted: show()
            }
            Column {
                x: figure.x + figure.width + 24
                width: parent.width - x - 32
                anchors.verticalCenter: parent.verticalCenter
                spacing: 18
                Text {
                    width: parent.width
                    text: root.current ? root.pick(root.current.name) : ""
                    color: Theme.text
                    wrapMode: Text.WordWrap
                    maximumLineCount: 2
                    elide: Text.ElideRight
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 52
                    font.weight: Theme.black
                }
                Text {
                    width: parent.width
                    text: root.current ? root.t("studio.versions.until", { "date": root.current.saved }) : ""
                    color: Theme.violet
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.body
                    font.weight: Theme.semibold
                    wrapMode: Text.WordWrap
                }
                Text {
                    width: parent.width
                    text: !root.current ? "" : root.current.ok
                          ? root.t("studio.versions.poses", { "n": root.current.keyframes, "s": Math.round(root.current.seconds) })
                          : root.t("studio.versions.broken")
                    color: root.current && root.current.ok ? Theme.muted : Theme.amber
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 38
                    wrapMode: Text.WordWrap
                }
            }
        }

        // ------------------------------------------------------------ the versions
        ListView {
            id: list
            x: 0
            y: root.wide ? lead.height + 30 : preview.y + preview.height + 30
            width: root.wide ? parent.width * 0.4 - 24 : parent.width
            height: parent.height - y - (root.wide ? restoreBelow.height + 30 : 0)
            clip: true
            spacing: 14
            boundsBehavior: Flickable.StopAtBounds
            model: root.rows
            delegate: Item {
                id: row
                required property var modelData
                required property int index
                width: list.width
                height: root.rowH
                readonly property bool chosen: index === root.selected
                Rectangle {
                    anchors.fill: parent
                    radius: 36
                    color: row.chosen ? Theme.alpha(Theme.violet, 0.14) : (rowArea.containsMouse ? Theme.alpha(Theme.aqua, 0.07) : Theme.alpha(Theme.panel, 0.7))
                    border.width: Theme.hairline + (row.chosen ? 1 : 0)
                    border.color: row.chosen ? Theme.violet : Theme.glassEdge
                }
                MannequinItem {
                    x: 12
                    y: 6
                    width: 120
                    height: parent.height - 12
                    drawStyle: "thumbnail"
                    mirrored: true
                    showFloor: false
                    accent: Theme.violet
                    zoom: 0.92
                    pitch: 6
                    Component.onCompleted: if (row.modelData.thumb && row.modelData.thumb.length === 96) setPoseSpec(row.modelData.thumb)
                }
                Column {
                    x: 150
                    width: parent.width - x - 30
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 6
                    Text {
                        width: parent.width
                        text: root.t("studio.versions.until", { "date": row.modelData.saved })
                        color: Theme.text
                        elide: Text.ElideRight
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.label
                        font.weight: Theme.semibold
                    }
                    Text {
                        width: parent.width
                        text: row.modelData.ok ? root.pick(row.modelData.name) + " · "
                                                 + root.t("studio.versions.poses", { "n": row.modelData.keyframes, "s": Math.round(row.modelData.seconds) })
                                               : root.t("studio.versions.broken")
                        color: row.modelData.ok ? Theme.muted : Theme.amber
                        elide: Text.ElideRight
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                    }
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.selected = row.index
                }
            }
        }
        // landscape: "restore" right under the list
        ToolButton {
            id: restoreBelow
            objectName: root.wide ? "restoreButton" : "restoreBelow"
            visible: root.wide
            x: 0
            y: parent.height - height
            icon: "history"
            kind: "solid"
            accent: Theme.violet
            textSize: 40
            text: root.t("studio.versions.restore")
            enabled: root.canRestore
            onClicked: root.restore()
        }
    }
}
