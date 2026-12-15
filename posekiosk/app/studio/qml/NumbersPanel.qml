// NumbersPanel - the collapsible numbers drawer (UI_DESIGN 8): anatomical angles of the selected part, editable within
// their limits; per-segment importance and tolerance with "auto" defaults; the contacts and placements the compiler
// found, with on/off and "must" toggles; the pass score and the allowed overshoot.
import QtQuick
import Posekiosk
import Posekiosk.Native
import "../../admin/qml" as A  // Adm: the operator type tier (36/40/44/56/80)

Panel {
    id: root

    property bool open: false
    signal closeRequested()

    padding: 36
    accent: Theme.aqua
    accentStrength: 0.35
    topColor: Theme.alpha(Theme.sheetTop, 0.96)
    bottomColor: Theme.alpha(Theme.sheetBottom, 0.96)

    Item {
        id: head
        width: parent.width
        height: 96 + (partName.text.length > 0 ? partName.height : 0)
        Row {
            id: headRow
            y: 0
            height: 96
            spacing: 16
            SIcon { anchors.verticalCenter: parent.verticalCenter; name: "numbers"; size: 52; color: Theme.aqua }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: (I18n.revision, I18n.t("studio.numbers.title"))
                color: Theme.text
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: 48
                font.weight: Theme.black
            }
        }
        // the selected body part on its own line (the panel is narrow on the tower)
        Text {
            id: partName
            x: 68
            y: 96 - 8
            width: head.width - x
            wrapMode: Text.WordWrap
            text: Studio.selectedHandle ? (I18n.revision, I18n.t("studio.handle." + Studio.selectedHandle)) : ""
            color: Theme.aqua
            textFormat: Text.PlainText
            font.family: Theme.fontFamily
            font.pixelSize: A.Adm.label
            font.weight: Theme.semibold
        }
        ToolButton {
            anchors.right: parent.right
            y: (96 - height) / 2
            icon: "close"
            kind: "ghost"
            tooltip: (I18n.revision, I18n.t("studio.a11y.close"))
            onClicked: root.closeRequested()
        }
    }

    Flickable {
        objectName: "numbersFlick"
        y: head.height + 12
        width: parent.width
        height: parent.height - y
        contentHeight: col.implicitHeight + 40
        clip: true
        boundsBehavior: Flickable.StopAtBounds

        Column {
            id: col
            width: parent.width
            spacing: 8
            // Read each list once per change; delegates index into it (integer models: rows survive edits, so a
            // slider being dragged is never recreated under the pointer).
            readonly property var angleRows: Studio.angles
            readonly property var segmentRows: Studio.segments
            readonly property var relationRows: Studio.relations

            Section { text: (I18n.revision, I18n.t("studio.numbers.angles")) }
            Text {
                visible: col.angleRows.length === 0
                width: parent.width
                text: (I18n.revision, I18n.t("studio.numbers.none"))
                color: Theme.muted
                wrapMode: Text.WordWrap
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: 38
            }
            Repeater {
                model: col.angleRows.length
                SliderRow {
                    id: angleRow
                    required property int index
                    readonly property var modelData: col.angleRows[index] || ({ "joint": "", "angle": "", "value": 0, "lo": 0, "hi": 1 })
                    width: col.width
                    label: modelData.joint ? (I18n.revision, I18n.t("studio.joint." + modelData.joint)) : ""
                    sublabel: modelData.angle ? (I18n.revision, I18n.t("studio.angle." + modelData.angle)) : ""
                    value: modelData.value
                    from: modelData.lo
                    to: modelData.hi
                    unit: "°"
                    warn: modelData.atLimit === true
                    onMoved: (v) => Studio.setAngle(angleRow.modelData.joint, angleRow.modelData.angle, v)
                    onReleased: Studio.endGesture()
                }
            }

            Section { text: (I18n.revision, I18n.t("studio.numbers.scoring")); visible: col.segmentRows.length > 0 }
            Repeater {
                model: col.segmentRows.length
                Column {
                    id: seg
                    required property int index
                    readonly property var modelData: col.segmentRows[index] || ({ "segment": "", "importance": 1, "importanceAuto": true, "tolerance": 10, "toleranceAuto": true })
                    width: col.width
                    spacing: 0
                    Item {
                        width: parent.width
                        height: 64
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: (I18n.revision, I18n.t("studio.segment." + seg.modelData.segment))
                            color: Theme.aqua
                            textFormat: Text.PlainText
                            font.family: Theme.fontFamily
                            font.pixelSize: A.Adm.body
                            font.weight: Theme.black
                        }
                    }
                    AutoSlider {
                        width: parent.width
                        label: (I18n.revision, I18n.t("studio.numbers.importance"))
                        isAuto: seg.modelData.importanceAuto
                        value: seg.modelData.importance
                        from: 0
                        to: 3
                        decimals: 1
                        onValueSet: (v) => Studio.setImportance(seg.modelData.segment, v)
                    }
                    AutoSlider {
                        width: parent.width
                        label: (I18n.revision, I18n.t("studio.numbers.tolerance"))
                        isAuto: seg.modelData.toleranceAuto
                        value: seg.modelData.tolerance
                        from: 3
                        to: 40
                        unit: "°"
                        onValueSet: (v) => Studio.setTolerance(seg.modelData.segment, v)
                    }
                }
            }

            Section { text: (I18n.revision, I18n.t("studio.numbers.relations")) }
            Text {
                visible: col.relationRows.length === 0
                width: parent.width
                text: (I18n.revision, I18n.t("studio.numbers.no_relations"))
                color: Theme.muted
                textFormat: Text.PlainText
                font.family: Theme.fontFamily
                font.pixelSize: A.Adm.caption
            }
            Repeater {
                model: col.relationRows.length
                Item {
                    id: rel
                    required property int index
                    readonly property var modelData: col.relationRows[index] || ({ "label": "", "a": "", "b": "", "enabled": true, "critical": false, "editable": false })
                    width: col.width
                    height: Math.max(112, relText.implicitHeight + 24)
                    Text {
                        id: relText
                        anchors.verticalCenter: parent.verticalCenter
                        width: parent.width - onBtn.width - critBtn.width - 40
                        text: (I18n.revision, rel.modelData.a && rel.modelData.b
                               ? I18n.t("studio.relation_join", { "a": I18n.t("studio.landmark." + rel.modelData.a), "b": I18n.t("studio.landmark." + rel.modelData.b) })
                               : rel.modelData.label)
                        color: rel.modelData.enabled ? Theme.text : Theme.muted
                        textFormat: Text.PlainText
                        wrapMode: Text.WordWrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                        lineHeight: 1.05
                        font.family: Theme.fontFamily
                        font.pixelSize: 38
                        font.strikeout: !rel.modelData.enabled
                    }
                    ToolButton {
                        id: critBtn
                        anchors.right: onBtn.left
                        anchors.rightMargin: 12
                        anchors.verticalCenter: parent.verticalCenter
                        height: 96
                        textSize: 36
                        accent: Theme.amber
                        checked: rel.modelData.critical
                        enabled: rel.modelData.editable && rel.modelData.enabled
                        text: (I18n.revision, I18n.t("studio.numbers.critical"))
                        onClicked: Studio.setRelationCritical(rel.modelData.label, !rel.modelData.critical)
                    }
                    ToolButton {
                        id: onBtn
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        height: 96
                        icon: rel.modelData.enabled ? "check" : "close"
                        tooltip: (I18n.revision, I18n.t(rel.modelData.enabled ? "studio.a11y.relation_off" : "studio.a11y.relation_on"))
                        checked: rel.modelData.enabled
                        enabled: rel.modelData.editable
                        onClicked: Studio.setRelationEnabled(rel.modelData.label, !rel.modelData.enabled)
                    }
                }
            }

            Section { text: (I18n.revision, I18n.t("studio.numbers.exercise")) }
            SliderRow {
                width: col.width
                label: (I18n.revision, I18n.t("studio.numbers.pass"))
                value: Studio.passScore * 100
                from: 40
                to: 95
                unit: "%"
                showZero: false
                onMoved: (v) => Studio.setPassScore(v / 100)
                onReleased: Studio.endGesture()
            }
            SliderRow {
                width: col.width
                label: (I18n.revision, I18n.t("studio.numbers.overshoot"))
                value: Studio.safeOvershoot * 100
                from: 0
                to: 50
                unit: "%"
                showZero: false
                onMoved: (v) => Studio.setSafeOvershoot(v / 100)
                onReleased: Studio.endGesture()
            }
        }
    }

    component Section: Text {
        width: parent ? parent.width : 100
        topPadding: 26
        bottomPadding: 6
        color: Theme.muted
        textFormat: Text.PlainText
        font.family: Theme.fontFamily
        font.pixelSize: A.Adm.caption
        font.weight: Theme.semibold
        font.letterSpacing: 1
    }

    component AutoSlider: Item {
        id: autoSlider
        property string label: ""
        property bool isAuto: true
        property real value: 0
        property real from: 0
        property real to: 1
        property int decimals: 0
        property string unit: ""
        signal valueSet(real value)
        height: 150
        SliderRow {
            anchors.left: parent.left
            anchors.right: autoBtn.left
            anchors.rightMargin: 16
            label: autoSlider.label
            value: autoSlider.value
            from: autoSlider.from
            to: autoSlider.to
            decimals: autoSlider.decimals
            unit: autoSlider.unit
            auto: autoSlider.isAuto
            showZero: false
            onMoved: (v) => autoSlider.valueSet(v)
            onReleased: Studio.endGesture()
        }
        ToolButton {
            id: autoBtn
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            height: 96
            textSize: 34
            checked: autoSlider.isAuto
            text: (I18n.revision, I18n.t("studio.numbers.auto"))
            onClicked: if (!autoSlider.isAuto) autoSlider.valueSet(-1)
        }
    }
}
