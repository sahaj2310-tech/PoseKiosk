// BiLine - one line of visitor text in both languages, for the screens before a visitor joins (attract, approach,
// join): nobody has chosen a language yet, so the line is shown in the current language first and in the other one
// under it, smaller (`ratio`, 60-70 % of the size) and quieter. After joining the menu's language tile is the switch.
// `key` (+ `args`) reads both catalogues (I18n.t / I18n.tl); `text` + `otherText` set the two lines directly.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../qml/screens"

Column {
    id: root

    property string key: ""
    property var args: undefined
    /** Explicit lines (used when `key` is empty). */
    property string text: ""
    property string otherText: ""
    property int size: Theme.textMd
    property int weight: Theme.black
    property color color: Theme.text
    property color otherColor: Theme.textSoft
    /** Size of the second language's line relative to the first. */
    property real ratio: 0.66
    property int horizontalAlignment: Text.AlignHCenter
    property int maxLines: 2
    /** Lines the second language may take (it is smaller, and often longer). */
    property int otherMaxLines: maxLines
    /** The first line may shrink to this size (canvas units) to stay on `maxLines` lines; 0 = never shrinks. */
    property int minimumSize: 0
    /** Show the second language (false: one line only). */
    property bool bilingual: true

    readonly property string primary: key.length > 0 ? (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) : text
    readonly property string secondary: key.length > 0
                                        ? (I18n.revision, args === undefined ? I18n.tl(I18n.otherLanguage(), key)
                                                                             : I18n.tl(I18n.otherLanguage(), key, args))
                                        : otherText
    readonly property alias firstLine: first
    readonly property alias secondLine: second

    spacing: Math.round(size * 0.08)

    Label {
        id: first
        width: root.width
        text: root.primary
        size: root.size
        weight: root.weight
        color: root.color
        horizontalAlignment: root.horizontalAlignment
        wrapMode: Text.WordWrap
        maximumLineCount: root.maxLines
        elide: Text.ElideRight
        lineHeight: Theme.leadingTight
        fontSizeMode: root.minimumSize > 0 ? Text.Fit : Text.FixedSize
        minimumPixelSize: root.minimumSize > 0 ? root.minimumSize : root.size
    }
    Label {
        id: second
        // the other language's line: smaller by design (it is not the instruction the visitor reads first)
        objectName: "biSecondary"
        width: root.width
        visible: root.bilingual && text.length > 0 && text !== root.primary
        text: root.secondary
        size: Math.max(Theme.textSm, Math.round(root.size * root.ratio))
        weight: Theme.semibold
        color: root.otherColor
        horizontalAlignment: root.horizontalAlignment
        wrapMode: Text.WordWrap
        maximumLineCount: root.otherMaxLines
        elide: Text.ElideRight
        lineHeight: Theme.leadingTight
    }
}
