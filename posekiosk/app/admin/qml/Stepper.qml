// Stepper - a compact number control: [-] value unit [+] (whole steps, clamped).
import QtQuick
import Posekiosk

Row {
    id: root

    property real value: 0
    property real from: 0
    property real to: 10
    property real step: 1
    property string unit: ""
    /** Shown for values below zero (e.g. "default"); "" shows the number. */
    property string autoText: ""

    signal changed(real value)

    spacing: 8

    function set(v) {
        const c = Math.max(from, Math.min(to, Math.round(v / step) * step))
        if (c !== value)
            changed(c)
    }

    // the value area is as wide as its widest text (the "auto" word or the largest number), so nothing jumps
    TextMetrics { id: autoMetrics; font: valueText.font; text: root.autoText }
    TextMetrics { id: maxMetrics; font: valueText.font; text: Number(root.to).toFixed(root.step < 1 ? 1 : 0) + root.unit }

    AdmButton { compact: true; icon: "minus"; kind: "quiet"; enabled: root.value > root.from; onClicked: root.set(root.value - root.step) }
    AdmText {
        id: valueText
        anchors.verticalCenter: parent.verticalCenter
        width: Math.ceil(Math.max(110, autoMetrics.advanceWidth + 12, maxMetrics.advanceWidth + 12))
        elide: Text.ElideNone
        horizontalAlignment: Text.AlignHCenter
        role: "label"
        tabular: true
        text: root.value < 0 && root.autoText.length > 0 ? root.autoText
              : Number(root.value).toFixed(root.step < 1 ? 1 : 0) + root.unit
        color: root.value < 0 && root.autoText.length > 0 ? Theme.muted : Theme.text
    }
    AdmButton { compact: true; icon: "plus"; kind: "quiet"; enabled: root.value < root.to; onClicked: root.set(root.value + root.step) }
}
