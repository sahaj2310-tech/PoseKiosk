// CursorHub - registry of the live HandCursors so that every DwellArea / DwellTile can hit-test them by canvas
// position (no synthetic mouse events). HandCursor registers itself; screens never need to wire cursors to tiles.
pragma Singleton
import QtQuick

QtObject {
    id: hub

    /** Registered HandCursor items (in registration order). */
    property var cursors: []
    /** Bumped whenever any cursor moves, appears, disappears or changes its active state. */
    property int revision: 0

    function register(cursor) {
        if (cursor && cursors.indexOf(cursor) < 0) {
            cursors = cursors.concat([cursor])
            revision++
        }
    }

    function unregister(cursor) {
        const i = cursors.indexOf(cursor)
        if (i >= 0) {
            const list = cursors.slice()
            list.splice(i, 1)
            cursors = list
            revision++
        }
    }

    function moved() { revision++ }
}
