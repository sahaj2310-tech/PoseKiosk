// ReportPanel - the compile report, always visible and refreshed ~300 ms after every edit (UI_DESIGN 8): where the
// visitor should face (top view with the turn arrow) and what the camera then sees of the selected pose, a bar per
// moving body part showing how much of its movement the camera will see from there, the compiler's findings in plain
// language with "show me", and the estimated difficulty.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "studio.js" as S
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Panel {
    id: root

    readonly property var rep: Studio.report
    readonly property bool ready: rep.ok === true
    readonly property var warnings: rep.warnings || []
    readonly property var elements: rep.elements || []
    readonly property bool busy: rep.state === "pending" || rep.state === "stale"
    readonly property bool roomy: width > 1500

    padding: 40
    accent: warnings.length > 0 ? Theme.amber : Theme.aqua
    accentStrength: 0.22

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    /** Tap a bar to see that part on the stage. Off on the tower, where the report sits below the reach band and is
     *  read, not operated (its warnings keep their "show me" buttons). */
    property bool touchable: true

    // ---------------------------------------------------------------- header
    Item {
        id: header
        width: parent.width
        height: 64
        Text {
            id: title
            anchors.verticalCenter: parent.verticalCenter
            text: root.t("studio.report.title")
            color: Theme.text
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: 50
            font.weight: Theme.black
        }
        Rectangle {
            anchors.left: title.right
            anchors.leftMargin: 22
            anchors.verticalCenter: parent.verticalCenter
            visible: root.busy || root.rep.nominal === true
            width: chipText.implicitWidth + 40
            height: 56
            radius: 28
            color: Theme.alpha(root.busy ? Theme.violet : Theme.muted, 0.14)
            border.width: Theme.hairline
            border.color: Theme.alpha(root.busy ? Theme.violet : Theme.muted, 0.6)
            Text {
                id: chipText
                anchors.centerIn: parent
                text: root.t(root.busy ? "studio.report.updating" : "studio.report.nominal")
                color: root.busy ? Theme.violet : Theme.muted
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
            }
            SequentialAnimation on opacity {
                running: root.busy
                loops: Animation.Infinite
                alwaysRunToEnd: true
                NumberAnimation { from: 1; to: 0.5; duration: 600; easing.type: Easing.InOutSine }
                NumberAnimation { from: 0.5; to: 1; duration: 600; easing.type: Easing.InOutSine }
            }
        }
        Row {
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            spacing: 10
            visible: root.ready
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: root.t("studio.report.difficulty")
                color: Theme.muted
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
                rightPadding: 8
            }
            Repeater {
                model: 5
                Rectangle {
                    required property int index
                    anchors.verticalCenter: parent.verticalCenter
                    width: 26
                    height: 26
                    radius: 13
                    color: index < (root.rep.difficulty || 0) ? Theme.amber : "transparent"
                    border.width: 3
                    border.color: index < (root.rep.difficulty || 0) ? Theme.amber : Theme.alpha(Theme.muted, 0.5)
                }
            }
        }
    }

    // ---------------------------------------------------------------- facing + camera view + bars
    Item {
        id: top
        y: header.height + 26
        width: parent.width
        height: Math.min(380, Math.max(300, (root.height - 2 * root.padding - header.height) * 0.56))

        Column {
            id: facingCol
            width: top.height - 80
            spacing: 4
            FacingDial {
                width: parent.width
                height: parent.width
                ready: root.ready
                facingDeg: root.ready ? root.rep.facingDeg : 0
                rangeLo: root.ready ? root.rep.rangeLo : -30
                rangeHi: root.ready ? root.rep.rangeHi : 30
                headingsDeg: root.ready ? root.rep.headingsDeg : []
                omega: root.ready ? root.rep.omega : []
            }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                text: root.ready ? (I18n.revision, S.facingWords(root.rep.facingDeg, I18n.t)) : root.t("studio.report.facing")
                color: root.ready ? Theme.text : Theme.muted
                textFormat: Text.PlainText
                // two lines rather than smaller than the operator caption size ("Face the screen" on the tower)
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                lineHeight: 0.95
                font.family: Theme.fontFamily
                font.pixelSize: 40
                font.weight: Theme.black
            }
        }

        // What the camera sees of the selected pose when the visitor faces the recommended way.
        Item {
            id: camView
            x: facingCol.width + 28
            width: Math.round(top.height * 0.62)
            height: top.height
            Rectangle {
                anchors.fill: parent
                radius: 32
                color: Theme.alpha(Theme.ink, 0.55)
                border.width: Theme.hairline
                border.color: Theme.glassEdge
            }
            MannequinItem {
                id: camFigure
                anchors.fill: parent
                anchors.margins: 8
                anchors.bottomMargin: 56
                drawStyle: "thumbnail"
                mirrored: true
                showFloor: true
                accent: Theme.aqua
                zoom: 0.92
                yaw: root.ready ? -root.rep.facingDeg : 0
                pitch: root.ready ? Math.max(4, Math.min(35, root.rep.cameraPitch)) : 12
                Behavior on yaw { NumberAnimation { duration: Theme.slow; easing.type: Easing.InOutCubic } }
                readonly property string sig: Studio.selectedBeat + ":" + (Studio.beatPoseRevs[Studio.selectedBeat] !== undefined ? Studio.beatPoseRevs[Studio.selectedBeat] : -1)
                function load() {
                    const bytes = Studio.beatPose(Studio.selectedBeat)
                    if (bytes.byteLength > 0)
                        setQuaternions(bytes)
                }
                onSigChanged: load()
                Component.onCompleted: load()
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.bottom: parent.bottom
                anchors.bottomMargin: 12
                width: parent.width - 16
                horizontalAlignment: Text.AlignHCenter
                text: root.t("studio.report.camera_view")
                color: Theme.muted
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                lineHeight: 0.95
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
            }
        }

        Column {
            id: bars
            x: camView.x + camView.width + 36
            width: top.width - x
            spacing: 10
            Text {
                width: parent.width
                text: root.t(root.ready ? "studio.report.seen" : (root.rep.state === "error" ? "studio.report.error" : "studio.report.empty"))
                color: Theme.muted
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
                font.weight: Theme.semibold
                bottomPadding: 6
            }
            Repeater {
                model: root.ready ? root.elements.slice(0, Math.max(2, Math.floor((top.height - 60) / 64))) : []
                Item {
                    id: bar
                    required property var modelData
                    width: bars.width
                    height: 54
                    readonly property real v: Math.max(0, Math.min(1, modelData.seen))
                    readonly property color tone: v >= 0.6 ? Theme.aqua : (v >= 0.35 ? Theme.mix(Theme.amber, Theme.aqua, 0.5) : Theme.amber)
                    Text {
                        id: barName
                        width: Math.min(330, parent.width * 0.46)
                        anchors.verticalCenter: parent.verticalCenter
                        text: (I18n.revision, S.partName(bar.modelData, I18n.t))
                        color: barArea.containsMouse ? Theme.aqua : Theme.text
                        textFormat: Text.PlainText
                        // a long part name ("Right upper arm" on the narrow tower panel) gets smaller before it is cut
                        fontSizeMode: Text.HorizontalFit
                        minimumPixelSize: 34
                        elide: Text.ElideRight
                        font.family: Theme.fontFamily
                        font.pixelSize: 38
                        font.weight: Theme.semibold
                    }
                    Rectangle {
                        anchors.left: barName.right
                        anchors.leftMargin: 14
                        anchors.right: pct.left
                        anchors.rightMargin: 14
                        anchors.verticalCenter: parent.verticalCenter
                        height: 18
                        radius: 9
                        color: Theme.track
                        Rectangle {
                            width: Math.max(parent.height, parent.width * bar.v)
                            height: parent.height
                            radius: parent.radius
                            color: bar.tone
                            Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Theme.easing } }
                        }
                    }
                    Text {
                        id: pct
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        width: 116
                        horizontalAlignment: Text.AlignRight
                        text: Math.round(bar.v * 100) + "%"
                        color: bar.tone
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: 38
                        font.weight: Theme.black
                        font.features: Theme.tabular
                    }
                    MouseArea {
                        id: barArea
                        anchors.fill: parent
                        hoverEnabled: true
                        enabled: root.touchable
                        cursorShape: Qt.PointingHandCursor
                        onClicked: Studio.showElement(bar.modelData.name)
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- findings
    Flickable {
        id: findings
        y: top.y + top.height + 26
        width: parent.width
        height: parent.height - y
        contentWidth: width
        contentHeight: list.implicitHeight
        clip: true
        boundsBehavior: Flickable.StopAtBounds

        Column {
            id: list
            width: findings.width
            spacing: 14

            // A calm all-clear.
            Rectangle {
                visible: root.ready && root.warnings.length === 0
                width: list.width
                height: 104
                radius: 30
                color: Theme.alpha(Theme.aqua, 0.08)
                border.width: Theme.hairline
                border.color: Theme.alpha(Theme.aqua, 0.4)
                Row {
                    anchors.verticalCenter: parent.verticalCenter
                    x: 26
                    spacing: 18
                    SIcon { anchors.verticalCenter: parent.verticalCenter; name: "check"; size: 50; color: Theme.aqua; weight: 4 }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: root.t("studio.report.clean")
                        color: Theme.aqua
                        textFormat: Text.PlainText
                        font.family: Theme.fontFamily
                        font.pixelSize: A.Adm.body
                        font.weight: Theme.semibold
                    }
                }
            }
            Repeater {
                model: root.ready ? root.warnings : []
                Rectangle {
                    id: warn
                    required property var modelData
                    required property int index
                    readonly property bool block: S.warningLevel(modelData) === "block"
                    readonly property color tone: block ? Theme.amber : Theme.violet
                    width: list.width
                    height: Math.max(112, warnText.implicitHeight + 44)
                    radius: 30
                    color: Theme.alpha(tone, 0.08)
                    border.width: Theme.hairline
                    border.color: Theme.alpha(tone, 0.45)
                    SIcon {
                        x: 22
                        anchors.verticalCenter: parent.verticalCenter
                        name: warn.block ? "warning" : "info"
                        size: 50
                        color: warn.tone
                    }
                    Text {
                        id: warnText
                        x: 92
                        width: parent.width - x - showBtn.width - 36
                        anchors.verticalCenter: parent.verticalCenter
                        text: (I18n.revision, S.warningText(warn.modelData, Studio.beats, I18n.language, I18n.t,
                                                            root.rep.facingDeg, root.rep.bestDeg))
                        color: Theme.text
                        textFormat: Text.PlainText
                        wrapMode: Text.WordWrap
                        lineHeight: 1.1
                        font.family: Theme.fontFamily
                        font.pixelSize: 37
                    }
                    ToolButton {
                        id: showBtn
                        anchors.right: parent.right
                        anchors.rightMargin: 14
                        anchors.verticalCenter: parent.verticalCenter
                        height: 96
                        icon: "eye"
                        kind: "ghost"
                        accent: warn.tone
                        textSize: 36
                        text: root.t("studio.report.show")
                        visible: warn.modelData.beat >= 0 || warn.modelData.handle.length > 0
                        onClicked: Studio.showWarning(warn.index)
                    }
                }
            }
        }
    }
}
