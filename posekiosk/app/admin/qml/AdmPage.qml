// AdmPage - frame of one admin page: title and subtitle (with optional actions on the right), and a scrolling
// content column. `wide` (landscape / wide screens) lets pages lay cards out in columns; narrow screens stack them.
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: page

    /** The AdminRoot: ask(spec) for confirmations, wide, openStudio(id). */
    property var host: null
    property string titleKey: ""
    property string subtitleKey: ""
    property var subtitleArgs: undefined
    property alias actions: actionRow.data
    default property alias content: col.data
    readonly property bool wide: host ? host.wide : false
    readonly property real contentWidth: flick.width - (scrollbar.visible ? 28 : 0)
    readonly property alias flickable: flick

    /** Scroll (animated) so that `item`, anything inside the content, is in view - as much of it as fits, top first. */
    function reveal(item) {
        if (!item)
            return
        const p = item.mapToItem(col, 0, 0)
        const top = p.y - Adm.gapSm
        const bottom = p.y + item.height + Adm.gapSm
        let y = flick.contentY
        if (top < y || item.height > flick.height)
            y = top
        else if (bottom > y + flick.height)
            y = bottom - flick.height
        scrollTo.to = Math.max(0, Math.min(y, flick.contentHeight + flick.bottomMargin - flick.height))
        scrollTo.restart()
    }
    /** Scroll (animated) to the top of `item` (a section switch: the section's first line under the page title). */
    function scrollToItem(item) {
        if (!item)
            return
        const p = item.mapToItem(col, 0, 0)
        scrollTo.to = Math.max(0, Math.min(p.y - Adm.gapSm, flick.contentHeight + flick.bottomMargin - flick.height))
        scrollTo.restart()
    }
    NumberAnimation { id: scrollTo; target: flick; property: "contentY"; duration: Theme.slow; easing.type: Theme.easing }

    // Title and actions side by side; when the actions leave the title too little room (a narrow tower page with
    // several actions) the actions go under the title instead of cutting it short.
    GridLayout {
        id: head
        width: parent.width
        columnSpacing: Adm.gap
        rowSpacing: Adm.gapSm
        readonly property bool stacked: actionRow.implicitWidth > 0
                                        && width - actionRow.implicitWidth - Adm.gap < titleText.implicitWidth
        columns: stacked ? 1 : 2
        ColumnLayout {
            spacing: 6
            Layout.fillWidth: true
            AdmText {
                id: titleText
                role: "title"
                text: Adm.t(page.titleKey)
                Layout.fillWidth: true
            }
            AdmText {
                visible: text.length > 0
                role: "body"
                text: page.subtitleKey.length ? Adm.t(page.subtitleKey, page.subtitleArgs) : ""
                color: Theme.muted
                wrapMode: Text.WordWrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }
        Row {
            id: actionRow
            spacing: Adm.gapSm
            Layout.alignment: head.stacked ? Qt.AlignLeft : Qt.AlignBottom
        }
    }

    Flickable {
        id: flick
        anchors.top: head.bottom
        anchors.topMargin: Adm.gap + 8
        anchors.bottom: parent.bottom
        width: parent.width
        clip: true
        contentWidth: width
        contentHeight: col.implicitHeight + Adm.pad
        // tower: the last control can always be scrolled up into the reach band (about 0.9 - 1.6 m above the floor)
        bottomMargin: page.wide || contentHeight <= height - 60 ? 0 : Math.min(900, height * 0.45)
        boundsBehavior: Flickable.StopAtBounds
        flickableDirection: Flickable.VerticalFlick
        ColumnLayout {
            id: col
            width: page.contentWidth
            spacing: Adm.gap
        }
    }

    // slim scroll indicator
    Rectangle {
        id: scrollbar
        visible: flick.contentHeight + flick.bottomMargin > flick.height + 2
        anchors.right: parent.right
        readonly property real total: Math.max(1, flick.contentHeight + flick.bottomMargin)
        y: flick.y + Math.max(0, Math.min(1, flick.contentY / total)) * flick.height
        width: 10
        height: Math.max(80, Math.min(1, flick.height / total) * flick.height)
        radius: 5
        color: Theme.alpha(Theme.text, flick.moving ? 0.35 : 0.16)
        Behavior on color { ColorAnimation { duration: Theme.normal } }
    }
}
