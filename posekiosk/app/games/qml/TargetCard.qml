// TargetCard - "make this pose": a glass card at eye level with the coach mannequin moving once from standing into the
// round's goal pose and then holding it (no loop back to standing: the card must always show the goal), the pose's
// name and a short caption. The duel and the Pose Wall show it at the top of the mirror during the intro, the
// countdown and the first part of the approach, and fade it as the goal itself (the ghost, the wall's opening) grows.
import QtQuick
import Posekiosk
import Posekiosk.Native

Item {
    id: root

    /** Anatomical pose spec of the goal ({} = standing). */
    property var spec: ({})
    /** What the pose is called (already in the current language). */
    property string name: ""
    /** Caption above the figure, e.g. "이 자세를 만들어요" (already in the current language; "" = none). */
    property string caption: ""
    property color accent: Theme.violet
    /** Seconds of the demonstration move (played once per new pose). */
    property real moveSeconds: 1.0

    implicitWidth: 400
    implicitHeight: 560

    // A faded card fades as one picture (the figure's overlapping parts must not show through each other).
    layer.enabled: opacity < 0.999 && visible
    layer.smooth: true

    Panel {
        anchors.fill: parent
        padding: 0
        accent: root.accent
        accentStrength: 0.7
        topColor: Theme.alpha(Theme.panel, 0.92)
        bottomColor: Theme.alpha(Theme.ink, 0.88)
    }
    Text {
        id: cap
        x: Theme.s3
        width: parent.width - 2 * Theme.s3
        y: Theme.s3
        visible: text.length > 0
        text: root.caption
        horizontalAlignment: Text.AlignHCenter
        color: root.accent
        font.family: Theme.fontFamily
        font.weight: Theme.black
        font.pixelSize: Theme.textSm
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        lineHeight: 1.0
    }
    MannequinItem {
        id: man
        objectName: "targetCardFigure"
        x: Theme.s1
        width: parent.width - 2 * Theme.s1
        y: cap.visible ? cap.y + cap.height + Theme.s2 : Theme.s3
        height: nameText.y - y
        mirrored: true
        accent: root.accent
        loop: false
        // Raised hands included, the figure stays inside its box (the framing is by standing height: at 1.12, and
        // still at 0.95 in a card 1.38 times as tall as wide, a side bend's overhead arm ran into the caption; the
        // screens now make the card 1.55 times as tall).
        zoom: 0.85
        pitch: 6
        showFloor: true
    }
    Text {
        id: nameText
        x: Theme.s3
        width: parent.width - 2 * Theme.s3
        y: parent.height - Theme.s3 - height
        text: root.name
        horizontalAlignment: Text.AlignHCenter
        color: Theme.text
        font.family: Theme.fontFamily
        font.weight: Theme.black
        font.pixelSize: Theme.textMd
        wrapMode: Text.WordWrap
        maximumLineCount: 2
        elide: Text.ElideRight
        lineHeight: 1.0
    }

    readonly property string _key: JSON.stringify(spec || {})
    property string _shown: ""
    /** Demonstrate a new pose once (when the card is on screen); a hidden card just holds it and demonstrates it when
        it appears. */
    function show() {
        if (root._shown === root._key)
            return
        if (root.visible) {
            root._shown = root._key
            man.playPath({}, root.spec || {}, root.moveSeconds)
        } else {
            man.setPoseSpec(root.spec || {})
        }
    }
    on_KeyChanged: show()
    onVisibleChanged: if (visible) show()
    Component.onCompleted: show()
}
