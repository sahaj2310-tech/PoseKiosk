// MirrorMap - where the live mirror shows what, in canvas units, for any screen that places something next to a
// player (a badge above a head, a cue beside a body). Only MirrorStage writes it (docs/APP_CONTRACT.md 8.2).
//
//   cells        [] while the mirror is one shared picture, else [{slot, rect}] for the two per-player cells
//                (left to right for "columns", top to bottom for "rows"), rect in canvas units
//   pictureRect  the whole mirror panel, canvas units
//   mapRect(imageRect, slot), mapPoint(px, py, slot)
//                camera-image pixels -> canvas units, through the cell that shows `slot` (or the shared picture
//                when there are no cells; slot -1 = the shared picture)
//   bodyRect(slot), ghostRect(slot), headRect(slot)
//                the player's body box, goal-pose (ghost) box and head circle's box, canvas units
//
// Every result is Qt.rect(0, 0, 0, 0) / Qt.point(0, 0) when unknown (no mirror, no such player). The functions read
// reactive properties of the stage, so a binding that calls them follows the framing as it glides.
pragma Singleton
import QtQuick

QtObject {
    id: map

    property var cells: []
    property rect pictureRect: Qt.rect(0, 0, 0, 0)
    /** The MirrorStage that answers the mapping functions (it sets itself here). */
    property var stage: null

    function _ok() { return map.stage !== null && map.stage !== undefined }

    function mapRect(imageRect, slot) {
        return _ok() ? map.stage.mapImageRect(imageRect, slot === undefined ? -1 : slot) : Qt.rect(0, 0, 0, 0)
    }
    function mapPoint(px, py, slot) {
        return _ok() ? map.stage.mapImagePoint(px, py, slot === undefined ? -1 : slot) : Qt.point(0, 0)
    }
    function bodyRect(slot) { return _ok() ? map.stage.bodyRectOf(slot) : Qt.rect(0, 0, 0, 0) }
    function ghostRect(slot) { return _ok() ? map.stage.ghostRectOf(slot) : Qt.rect(0, 0, 0, 0) }
    function headRect(slot) { return _ok() ? map.stage.headRectOf(slot) : Qt.rect(0, 0, 0, 0) }
}
