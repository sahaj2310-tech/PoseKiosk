// Layout - zone rectangles of the current surface, in canvas units (docs/UI_DESIGN.md section 2).
//
// tower (1337 x 3840): A crown 0-460, B mirror 460-2520, C coach 2520-3320, D plinth 3320-3840.
// portrait (1337 x H): the same stack, scaled vertically to H.
// landscape (W x 2160): the mirror on the left half, an information column on the right holding crown, coach
// and plinth from top to bottom.
// Grid: 56 outer margin (Theme.margin) - the mirror and full-width content are 1225 wide on the tower - and 40 inner
// inset (Theme.inset) for text and controls inside a full-width band (crown text starts at 96).
import QtQuick
import Posekiosk

QtObject {
    id: lay

    property real w: Theme.canvasWidth
    property real h: Theme.canvasHeight
    property string aspect: "tower"

    readonly property bool landscape: aspect === "landscape"
    readonly property real margin: Theme.margin
    readonly property real inset: Theme.inset
    /** Width of full-width content between the outer margins (1225 on the tower). */
    readonly property real contentW: w - 2 * margin
    /** Vertical scale of the tower zones (1 on the tower). */
    readonly property real k: landscape ? 1 : h / 3840

    readonly property real infoX: landscape ? w * 0.5 + margin : 0
    readonly property real infoW: landscape ? w - infoX - margin : w

    readonly property rect crown: landscape ? Qt.rect(infoX, 0, infoW, 420) : Qt.rect(0, 0, w, 460 * k)
    readonly property rect mirror: landscape ? Qt.rect(margin, margin, w * 0.5 - margin, h - 2 * margin)
                                             : Qt.rect(margin, 460 * k, w - 2 * margin, 2060 * k)
    readonly property rect coach: landscape ? Qt.rect(infoX, 420, infoW, h - 420 - 300)
                                            : Qt.rect(0, 2520 * k, w, 800 * k)
    readonly property rect plinth: landscape ? Qt.rect(infoX, h - 300, infoW, 300)
                                             : Qt.rect(0, 3320 * k, w, h - 3320 * k)
    /** Where screens without a mirror put their main content (zone B, or the information column). */
    readonly property rect body: landscape ? Qt.rect(infoX, 420, infoW, h - 720) : mirror
    /** Top of the eye-level band (live feedback belongs between eyeTop and eyeBottom). */
    readonly property real eyeTop: landscape ? h * 0.18 : 620 * k
    readonly property real eyeBottom: landscape ? h * 0.55 : 1280 * k
    /** A small mirror tucked into the coach zone (menu, course intro). */
    readonly property rect miniMirror: landscape ? Qt.rect(margin, margin, w * 0.5 - margin, h - 2 * margin)
                                                 : Qt.rect(w / 2 - 330, 2540 * k, 660, 760 * k)
}
