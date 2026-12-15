// PhotoSheet - "import from a photo" (UI_DESIGN 8): a picker restricted to the administrator's Pictures and Downloads
// folders (the studio itself is behind the admin PIN), the photo read once by the engine (pose_from_image) and the
// pose found in it shown as a preview; it becomes a new key pose only with "use this pose" (Studio.usePhoto). Says on
// screen, before anything else, that the photo is not stored.
//
// Top to bottom (tower, inside the reach band y 400 - 3000): the privacy line, the folders and the selfie switch, the
// photos (the grid is as tall as its photos, up to what the sheet can spare), then one card with the chosen photo, an
// arrow and the pose found in it, how well it fitted (a meter), the engine's warnings, and "discard" / "another
// photo". The primary action sits in the title row: "use this photo" while choosing, "use this pose" once a pose is
// found. Discard, another photo and closing the sheet add nothing. On a landscape screen the card sits beside the
// photos (five columns, up to three rows).
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Sheet {
    id: root

    property string chosen: ""
    /** file: URL of the chosen photo (the grid's), for the card's preview. */
    property string chosenUrl: ""

    title: (I18n.revision, I18n.t("studio.photo.title"))
    // Portrait: as tall as its content (a short folder leaves no empty half sheet), at most the whole screen. The
    // height is set, not bound: the content's height follows the sheet's width, which lives in the same `frame`.
    readonly property real _chrome: 2 * 48 + 134  // the panel's padding, the title row and its gap (Sheet)
    // the most the sheet may take: on the tower the reach band (y 400 - 3000), else the screen
    readonly property real _room: tall ? bandBottom - bandTop : height - 240
    readonly property real maxBodyH: _room - _chrome
    property real _fitH: _room
    function _fit() { _fitH = Math.max(600, Math.min(_room, body.neededH + _chrome)) }
    frame: wide ? Qt.rect(40, 180, width - 80, height - 240) : band(_fitH)
    onHeightChanged: Qt.callLater(_fit)
    onWidthChanged: Qt.callLater(_fit)
    Component.onCompleted: { Qt.callLater(_fit); if (open) _start() }  // (created open: StudioRoot loads sheets on demand)

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function pick(v) { return (I18n.revision, I18n.pick(v)) }

    readonly property bool wide: width > height
    readonly property bool reading: Studio.photoState === "reading"
    readonly property bool done: Studio.photoState === "done"
    readonly property bool failed: Studio.photoState === "error" && Studio.photoMessage.length > 0
    readonly property var result: Studio.photoResult
    /** The photo the card shows: the one being read or read last, else the one chosen in the grid. */
    readonly property string previewUrl: (root.reading || root.done || root.failed) && root.result.url
                                         ? root.result.url : root.chosenUrl
    readonly property real quality: root.result.quality !== undefined && root.result.quality !== null
                                    ? Math.max(0, Math.min(1, +root.result.quality)) : -1
    readonly property color qualityColor: root.result.qualityKey === "good" ? Theme.aqua
                                          : root.result.qualityKey === "poor" ? Theme.coral : Theme.amber

    function _start() { chosen = ""; chosenUrl = ""; Studio.resetPhoto(); Studio.browsePhotos(Studio.photoFolder) }
    onOpenChanged: if (open) _start()
    onCloseRequested: chosen = ""

    /** The sheet's primary action (title row): read the chosen photo, then use the pose found in it. */
    function primary() {
        if (root.done) {
            if (Studio.usePhoto())
                root.closeRequested()  // the new key pose is selected on the stage, ready to refine
        } else if (root.chosen.length > 0 && !root.reading) {
            Studio.importPhoto(root.chosen)
        }
    }
    actions: [
        ToolButton {
            id: primaryBtn
            objectName: root.done ? "usePoseButton" : "usePhotoButton"
            icon: root.done ? "check" : "photo"
            kind: "solid"
            accent: root.done ? root.qualityColor : Theme.aqua
            textSize: 40
            text: root.t(root.done ? "studio.photo.use_pose" : "studio.photo.use")
            enabled: root.done || (root.chosen.length > 0 && !root.reading)
            onClicked: root.primary()
        }
    ]

    Item {
        id: body
        anchors.fill: parent
        onNeededHChanged: Qt.callLater(root._fit)

        // Privacy first: the photo is read once and never stored.
        Rectangle {
            id: privacy
            width: parent.width
            height: privacyRow.implicitHeight + 36
            radius: 30
            color: Theme.alpha(Theme.aqua, 0.10)
            border.width: Theme.hairline
            border.color: Theme.alpha(Theme.aqua, 0.5)
            Row {
                id: privacyRow
                x: 28
                anchors.verticalCenter: parent.verticalCenter
                spacing: 20
                SIcon { anchors.verticalCenter: parent.verticalCenter; name: "eye"; size: 52; color: Theme.aqua }
                Text {
                    objectName: "photoPrivacy"
                    anchors.verticalCenter: parent.verticalCenter
                    width: privacy.width - 130
                    text: root.t("studio.photo.privacy")
                    color: Theme.text
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 42
                    font.weight: Theme.semibold
                }
            }
        }

        // Folders (Pictures, Downloads) and the selfie switch.
        Flow {
            id: folders
            y: privacy.height + 26
            width: parent.width
            spacing: 16
            Repeater {
                model: Studio.photoFolders
                ToolButton {
                    required property var modelData
                    kind: Studio.photoFolder === modelData.key ? "solid" : "ghost"
                    textSize: 38
                    text: (I18n.revision, I18n.has("studio.photo.folder." + modelData.key))
                          ? root.t("studio.photo.folder." + modelData.key) : modelData.path.split(/[\\/]/).pop()
                    enabled: !root.reading
                    onClicked: { root.chosen = ""; root.chosenUrl = ""; Studio.browsePhotos(modelData.key) }
                }
            }
            ToolButton {
                icon: "mirror"
                kind: "ghost"
                checked: Studio.photoMirror
                textSize: 38
                text: root.t("studio.photo.mirror")
                enabled: !root.reading
                onClicked: Studio.setPhotoMirror(!Studio.photoMirror)
            }
        }
        Text {
            id: hint
            y: folders.y + folders.height + 18
            width: parent.width
            text: Studio.photoState === "listing" ? root.t("studio.photo.listing")
                  : Studio.photoMessage === "studio.photo.no_folders" ? root.t(Studio.photoMessage)
                  : Studio.photoFiles.length === 0 ? root.t("studio.photo.empty")
                  : root.t(root.wide ? "studio.photo.pick_left" : "studio.photo.pick")
            color: Studio.photoMessage === "studio.photo.no_folders" ? Theme.amber : Theme.muted
            wrapMode: Text.WordWrap
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 38
        }

        // ------------------------------------------------------------ the photos, newest first
        readonly property real gridTop: hint.y + hint.height + 18
        // (portrait) the card's height, the photos' height and what the two need: computed from the largest the
        // sheet may be, never from its current height (which follows them)
        readonly property real cardH: card.contentH
        readonly property real gridH: Math.max(grid.cellHeight, Math.min(grid.rows * grid.cellHeight,
                                                                          root.maxBodyH - gridTop - cardH - 32))
        readonly property real neededH: gridTop + gridH + 32 + cardH
        GridView {
            id: grid
            objectName: "photoGrid"
            y: body.gridTop
            width: root.wide ? body.width * 0.56 : body.width
            readonly property int cols: root.wide ? 5 : 4
            readonly property int rows: Math.max(1, Math.ceil(count / cols))
            // landscape: up to three rows of photos fill the height (the rest scrolls)
            height: root.wide ? body.height - y : body.gridH
            clip: true
            cellWidth: Math.floor(width / cols)
            // (from the body's room, not this view's height: no binding loop)
            cellHeight: root.wide ? Math.max(cellWidth, Math.floor((body.height - body.gridTop) / Math.min(3, rows))) : cellWidth
            boundsBehavior: Flickable.StopAtBounds
            model: Studio.photoFiles
            delegate: Item {
                id: cell
                required property var modelData
                width: grid.cellWidth
                height: grid.cellHeight
                readonly property bool picked: root.chosen === modelData.path
                Rectangle {
                    anchors.fill: parent
                    anchors.margins: 8
                    radius: 24
                    color: Theme.alpha(Theme.panel, 0.9)
                    border.width: cell.picked ? 6 : Theme.hairline
                    border.color: cell.picked ? Theme.aqua : Theme.glassEdge
                    clip: true
                    // the whole photo, letterboxed (a crop could hide the very pose to read)
                    Image {
                        id: thumbImage
                        anchors.fill: parent
                        anchors.margins: cell.picked ? 6 : 2
                        source: cell.modelData.url
                        sourceSize.width: 320
                        sourceSize.height: 320
                        asynchronous: true
                        cache: false
                        fillMode: Image.PreserveAspectFit
                        autoTransform: true
                    }
                    // still loading: a quiet pulsing picture icon
                    SIcon {
                        anchors.centerIn: parent
                        visible: thumbImage.status === Image.Loading
                        name: "photo"
                        size: 72
                        color: Theme.alpha(Theme.muted, 0.7)
                        SequentialAnimation on opacity {
                            running: thumbImage.status === Image.Loading && root.open
                            loops: Animation.Infinite
                            NumberAnimation { from: 1; to: 0.35; duration: 600 }
                            NumberAnimation { from: 0.35; to: 1; duration: 600 }
                        }
                    }
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    enabled: !root.reading
                    onClicked: {
                        root.chosen = cell.modelData.path
                        root.chosenUrl = cell.modelData.url
                        if (root.done || root.failed)
                            Studio.resetPhoto()
                    }
                    onDoubleClicked: { root.chosen = cell.modelData.path; root.chosenUrl = cell.modelData.url; Studio.importPhoto(root.chosen) }
                }
            }
            // Nothing to show: a quiet frame with the picture icon (the hint above says why).
            Rectangle {
                anchors.fill: parent
                anchors.margins: 8
                visible: grid.count === 0
                radius: 24
                color: "transparent"
                border.width: Theme.hairline
                border.color: Theme.glassEdge
                SIcon { anchors.centerIn: parent; name: "photo"; size: 120; color: Theme.alpha(Theme.muted, 0.6) }
            }
        }

        // ------------------------------------------------------------ the chosen photo and the pose found in it
        Rectangle {
            id: card
            objectName: "photoResultCard"
            x: root.wide ? grid.width + 32 : 0
            y: root.wide ? body.gridTop : grid.y + grid.height + 32
            width: root.wide ? body.width - x : body.width
            height: root.wide ? body.height - y : Math.min(body.height - y, contentH)
            radius: 40
            color: Theme.alpha(Theme.panel, 0.7)
            border.width: Theme.hairline
            border.color: root.done ? Theme.alpha(root.qualityColor, 0.6) : Theme.glassEdge

            readonly property real pad: 32
            // the pictures' size follows the room the sheet may take (never the card's own height); in portrait the
            // card is as tall as what it holds
            readonly property real picH: root.wide ? Math.max(260, Math.min(900, (root.maxBodyH - body.gridTop - 2 * pad) * 0.62))
                                                   : Math.max(360, Math.min(560, root.maxBodyH * 0.18))
            readonly property real picW: Math.min(picH * 0.75, (width - 2 * pad - 120) / 2)
            readonly property real contentH: pad + picH + 28 + info.implicitHeight + pad

            // the photo
            Rectangle {
                id: picFrame
                x: card.pad
                y: card.pad
                width: card.picW
                height: card.picH
                radius: 28
                color: Theme.alpha(Theme.ink, 0.6)
                border.width: Theme.hairline
                border.color: Theme.glassEdge
                clip: true
                Image {
                    anchors.fill: parent
                    anchors.margins: 4
                    visible: root.previewUrl.length > 0
                    source: root.previewUrl
                    sourceSize.width: 480
                    sourceSize.height: 640
                    asynchronous: true
                    cache: false
                    fillMode: Image.PreserveAspectFit
                    autoTransform: true
                }
                Text {
                    anchors.centerIn: parent
                    width: parent.width - 40
                    visible: root.previewUrl.length === 0
                    horizontalAlignment: Text.AlignHCenter
                    text: root.t(root.wide ? "studio.photo.choose_left" : "studio.photo.choose_first")
                    color: Theme.muted
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.caption
                }
            }
            SIcon {
                x: picFrame.x + picFrame.width + (120 - size) / 2
                y: picFrame.y + (picFrame.height - size) / 2
                name: "arrow_right"
                size: 64
                color: root.done ? root.qualityColor : Theme.alpha(Theme.muted, 0.7)
            }
            // the pose found (a quiet figure while nothing is read yet)
            Rectangle {
                id: poseFrame
                x: picFrame.x + picFrame.width + 120
                y: card.pad
                width: card.picW
                height: card.picH
                radius: 28
                color: Theme.alpha(Theme.ink, 0.6)
                border.width: Theme.hairline
                border.color: root.done ? Theme.alpha(root.qualityColor, 0.6) : Theme.glassEdge
                MannequinItem {
                    id: found
                    anchors.fill: parent
                    anchors.margins: 12
                    drawStyle: "thumbnail"
                    mirrored: true
                    showFloor: true
                    accent: root.done ? root.qualityColor : Theme.muted
                    opacity: root.done ? 1 : 0.28
                    zoom: 0.95
                    pitch: 6
                    readonly property var spec: root.done && root.result.pose ? root.result.pose : ({})
                    onSpecChanged: setPoseSpec(spec)
                    Component.onCompleted: setPoseSpec(spec)
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 24
                    width: parent.width - 32
                    visible: root.reading
                    horizontalAlignment: Text.AlignHCenter
                    text: root.t("studio.photo.reading")
                    color: Theme.text
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.caption
                    font.weight: Theme.semibold
                    SequentialAnimation on opacity {
                        running: root.reading && root.open
                        loops: Animation.Infinite
                        NumberAnimation { from: 1; to: 0.45; duration: 700; easing.type: Easing.InOutSine }
                        NumberAnimation { from: 0.45; to: 1; duration: 700; easing.type: Easing.InOutSine }
                    }
                }
            }

            // what happened, how well it fitted, the warnings and the actions
            Column {
                id: info
                x: card.pad
                y: picFrame.y + picFrame.height + 28
                width: card.width - 2 * card.pad
                spacing: 14
                Text {
                    objectName: "photoMessage"
                    width: parent.width
                    visible: text.length > 0
                    // (nothing chosen yet: the hint above the photos and the empty frame say what to do)
                    text: root.done || root.failed ? root.t(Studio.photoMessage)
                          : root.reading ? root.t("studio.photo.reading")
                          : root.chosen.length > 0 ? root.t("studio.photo.ready") : ""
                    color: root.done ? root.qualityColor : root.failed ? Theme.amber : Theme.text
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: 42
                    font.weight: Theme.semibold
                }
                // fit meter
                Item {
                    width: parent.width
                    height: 44
                    visible: root.done && root.quality >= 0
                    Text {
                        id: fitText
                        anchors.verticalCenter: parent.verticalCenter
                        text: root.t("studio.photo.quality", { "q": Math.round(100 * Math.max(0, root.quality)) + "%" })
                        color: Theme.textSoft
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                        font.features: Theme.tabular
                    }
                    Rectangle {
                        x: fitText.width + 24
                        anchors.verticalCenter: parent.verticalCenter
                        width: Math.max(0, parent.width - x)
                        height: 14
                        radius: 7
                        color: Theme.alpha(Theme.text, 0.10)
                        Rectangle {
                            width: parent.width * Math.max(0, root.quality)
                            height: parent.height
                            radius: parent.radius
                            color: root.qualityColor
                        }
                    }
                }
                Text {
                    width: parent.width
                    visible: root.done && (root.result.people || 0) > 1
                    text: root.t("studio.photo.people", { "n": root.result.people || 0 })
                    color: Theme.textSoft
                    wrapMode: Text.WordWrap
                    textFormat: Text.PlainText
                    font.family: Theme.fontFamily
                    font.pixelSize: A.Adm.caption
                }
                Repeater {
                    model: (root.done || root.failed) && root.result.warnings ? root.result.warnings : []
                    Text {
                        required property var modelData
                        width: info.width
                        text: "· " + (root.pick(modelData) || modelData.code)
                        color: Theme.amber
                        wrapMode: Text.WordWrap
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.caption
                    }
                }
                Item { width: 1; height: 6 }
                // (the primary action - read the photo, use the pose - is in the title row)
                Flow {
                    width: parent.width
                    spacing: 16
                    visible: root.done || root.failed
                    ToolButton {
                        objectName: "discardPhotoButton"
                        visible: root.done
                        icon: "trash"
                        kind: "ghost"
                        textSize: 40
                        text: root.t("studio.photo.discard")
                        onClicked: { root.chosen = ""; root.chosenUrl = ""; Studio.discardPhoto() }
                    }
                    ToolButton {
                        objectName: "anotherPhotoButton"
                        icon: "photo"
                        kind: "ghost"
                        textSize: 40
                        text: root.t("studio.photo.another")
                        onClicked: { root.chosen = ""; root.chosenUrl = ""; Studio.resetPhoto() }
                    }
                }
            }
        }
    }
}
