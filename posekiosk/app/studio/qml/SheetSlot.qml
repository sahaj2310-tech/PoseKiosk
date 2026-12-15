// SheetSlot - a sheet created only when it is first opened: a sheet the author never opens costs no items, bindings
// or pictures (the start sheet's library list and the photo grid are the largest parts of the studio). Once created it
// stays (hidden while closed): re-creating it on every opening would rebuild those lists each time, and destroying
// items under the test and review tools' Python walks leaves them holding stale item wrappers (PySide 6.12).
import QtQuick

Loader {
    id: slot

    property bool open: false
    property bool _created: false

    anchors.fill: parent
    active: open || _created
    onOpenChanged: if (open) _created = true
    Component.onCompleted: _created = open
}
