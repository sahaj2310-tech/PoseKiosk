// AdmText - text of the admin area. role: caption 36 | body 40 | label 44 (semibold) | heading 56 | title 80 |
// stat 96 | hero 140. `key` (+ `args`) reads the catalogue and follows a language switch; `text` may be set
// directly for data (names, numbers, paths). Numbers use tabular figures with `tabular: true`.
import QtQuick
import Posekiosk

Text {
    id: t

    property string role: "body"
    property string key: ""
    property var args: undefined
    property bool tabular: false
    property bool strong: false

    readonly property int roleSize: role === "caption" ? Adm.caption : role === "label" ? Adm.label
                                  : role === "heading" ? Adm.heading : role === "title" ? Adm.title
                                  : role === "stat" ? Adm.stat : role === "hero" ? Adm.hero : Adm.body

    text: key.length > 0 ? Adm.t(key, args) : ""
    color: role === "caption" ? Theme.muted : Theme.text
    textFormat: Text.PlainText
    wrapMode: Text.NoWrap
    elide: Text.ElideRight
    font.family: Theme.fontFamily
    font.pixelSize: roleSize
    font.weight: strong || role === "heading" || role === "title" || role === "stat" || role === "hero"
                 ? (roleSize >= Adm.title ? Theme.black : Theme.semibold)
                 : (role === "label" ? Theme.semibold : Theme.regular)
    font.letterSpacing: roleSize >= Adm.heading ? -0.01 * roleSize : 0
    font.features: tabular ? Theme.tabular : ({})
    renderType: roleSize >= Theme.textLg ? Text.CurveRendering : Text.QtRendering
    lineHeight: 1.12
}
