// Main.qml - root window content of the kiosk (docs/APP_CONTRACT.md section 1).
//
// The window itself is configured from Python (kiosk full screen, preview, rotation). Inside it, KioskCanvas holds a
// logical surface in canvas units (1337 x 3840 on the tower; re-flowed for "portrait" and "landscape"), and Stage
// draws everything visitors see: background, the persistent mirror, the cross-fading screens, chrome and cursors.
// All logic lives in Python (Kiosk); this file only wires it up.
import QtQuick
import QtQuick.Window
import Posekiosk
import Posekiosk.Native
import "screens"

Window {
    id: win
    visible: false
    width: 501
    height: 1440
    color: "black"
    title: "POSEKIOSK"

    KioskCanvas {
        id: canvas
        anchors.fill: parent
        rotationDeg: Shell.rotation
        autoRotate: Shell.autoRotate
        reflow: Shell.reflow

        Stage {
            id: stage
            width: canvas.surfaceWidth
            height: canvas.surfaceHeight
            layout: Layout {
                w: canvas.surfaceWidth
                h: canvas.surfaceHeight
                aspect: canvas.aspectClass
            }
        }
    }

    // The start-up display check (posekiosk/app/displayfit.py), over everything until a fit is chosen.
    Loader {
        anchors.fill: parent
        active: !!Shell.displayFit && Shell.displayFit.open
        source: "screens/DisplayCheck.qml"
        focus: active
    }

    Binding { target: Kiosk; property: "aspectClass"; value: canvas.aspectClass }
    Binding { target: Kiosk; property: "canvasScale"; value: canvas.scaleFactor }

    // Keyboard: admin entry, language, and quick navigation for development (touch / mouse work everywhere).
    Shortcut { sequence: "Ctrl+Shift+A"; onActivated: Kiosk.go("admin") }
    Shortcut { sequence: "Ctrl+L"; onActivated: Kiosk.choose("language") }
    Shortcut { sequence: "Ctrl+Backspace"; onActivated: Kiosk.back() }
    Shortcut { sequence: "Escape"; enabled: Shell.preview; onActivated: Qt.quit() }
}
