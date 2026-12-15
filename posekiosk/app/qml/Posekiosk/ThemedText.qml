// ThemedText - Text preset to the house type scale, kept as a thin alias for the gallery and the admin / studio
// packages. Visitor screens use screens/Label.qml (roles instruction / heading / meta; it takes the same `level`).
// level: "xs" (admin only) | "sm" 54/60 | "md" 72/80 | "lg" 104 | "xl" 160 | "numeral" 320 (Korean / English).
// Large sizes use the curve text renderer (crisp at any scale); numbers can opt into tabular figures with
// `tabular: true`.
import QtQuick

Text {
    id: label

    property string level: "md"
    property bool tabular: false

    readonly property int levelSize: level === "xs" ? Theme.textXs
                                   : level === "sm" ? Theme.textSm
                                   : level === "lg" ? Theme.textLg
                                   : level === "xl" ? Theme.textXl
                                   : level === "numeral" ? Theme.numeral
                                   : Theme.textMd

    color: Theme.text
    textFormat: Text.PlainText
    font.family: Theme.fontFamily
    font.pixelSize: levelSize
    font.weight: levelSize >= Theme.textLg ? Theme.black : (levelSize >= Theme.textMd ? Theme.semibold : Theme.regular)
    font.letterSpacing: Theme.tracking(levelSize)
    font.features: tabular ? Theme.tabular : ({})
    renderType: font.pixelSize >= Theme.textLg ? Text.CurveRendering : Text.QtRendering
}
