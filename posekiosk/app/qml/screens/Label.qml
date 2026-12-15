// Label - THE visitor text component (docs/UI_DESIGN.md 3, "Type roles"). `key` + optional `args` read the catalogue
// and follow language switches; `text` may be set directly instead. Sizes are canvas units.
//
// role:
//   "instruction"  what the visitor should do now: textMd (72 ko / 80 en), semibold, textSoft, wraps to at most two
//                  lines and never shrinks below textMd
//   "heading"      a screen or card title: textLg, black, tight leading
//   "meta"         meta labels only - brand, privacy mark, step counter, captions: textSm (54 ko / 60 en)
//   ""             (default) body text: textSm, regular - prefer one of the roles above
// An explicit `size`, `weight` or `color` still overrides the role. 54/60 px is for meta labels only; anything a
// visitor must read to act is an instruction (>= 72/80 px).
import QtQuick
import Posekiosk
import Posekiosk.Native

Text {
    id: label

    property string key: ""
    property var args: undefined
    property string role: ""
    /** The house type scale by name (ThemedText's levels): "sm" | "md" | "lg" | "xl" | "numeral"; "" = from role. */
    property string level: ""
    property int size: level === "sm" ? Theme.textSm : level === "md" ? Theme.textMd : level === "lg" ? Theme.textLg
                     : level === "xl" ? Theme.textXl : level === "numeral" ? Theme.numeral
                     : role === "instruction" ? Theme.textMd : role === "heading" ? Theme.textLg : Theme.textSm
    property int weight: role === "instruction" ? Theme.semibold : role === "heading" ? Theme.black : Theme.regular

    readonly property bool _instruction: role === "instruction"

    text: key.length > 0 ? (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) : ""
    color: _instruction ? Theme.textSoft : Theme.text
    textFormat: Text.PlainText
    font.family: Theme.fontFamily
    font.pixelSize: size
    font.weight: weight
    font.letterSpacing: Theme.tracking(size)
    renderType: size >= Theme.textLg ? Text.CurveRendering : Text.QtRendering
    wrapMode: Text.WordWrap
    maximumLineCount: _instruction ? 2 : (role === "heading" ? 3 : 1000)
    elide: _instruction ? Text.ElideRight : Text.ElideNone
    lineHeight: role === "heading" ? Theme.leadingTight : Theme.leadingBody
}
