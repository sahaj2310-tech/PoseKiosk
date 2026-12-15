// TimingBar - timing of the selected key pose (seconds to move into it, seconds to hold it; order, duplicate, delete)
// and of the whole exercise (repetitions, sides). Steppers repeat while held; one undo step per press-and-hold. The
// order / duplicate / delete actions sit behind one labelled "this pose" button.
import QtQuick
import Posekiosk
import Posekiosk.Native

Column {
    id: root

    property var popover: null
    signal renameRequested()
    spacing: 18
    readonly property var beat: Studio.beats[Studio.selectedBeat] || ({})
    readonly property bool first: Studio.selectedBeat <= 0
    readonly property bool wide: width >= 1500
    readonly property string unitS: (I18n.revision, I18n.t("studio.timing.unit_s"))

    function t(key, args) { return (I18n.revision, args === undefined ? I18n.t(key) : I18n.t(key, args)) }
    function moreActions() {
        return [
            { "key": "rename", "text": t("studio.strip.rename"), "icon": "pencil" },
            { "key": "earlier", "text": t("studio.strip.earlier"), "icon": "arrow_left", "enabled": Studio.selectedBeat > 0 },
            { "key": "later", "text": t("studio.strip.later"), "icon": "arrow_right", "enabled": Studio.selectedBeat >= 0 && Studio.selectedBeat < Studio.beatCount - 1 },
            { "key": "duplicate", "text": t("studio.strip.duplicate"), "icon": "copy" },
            { "key": "delete", "text": t("studio.strip.delete"), "icon": "trash", "enabled": Studio.beatCount > 1 }
        ]
    }
    function act(key) {
        const i = Studio.selectedBeat
        if (key === "rename") root.renameRequested()
        else if (key === "earlier") Studio.moveBeat(i, -1)
        else if (key === "later") Studio.moveBeat(i, 1)
        else if (key === "duplicate") Studio.duplicateBeat(i)
        else if (key === "delete") Studio.deleteBeat(i)
    }

    // the pose actions' label only when the row has room for it (the English steppers are wider)
    readonly property bool roomy: moveStepper.implicitWidth + holdStepper.implicitWidth + 2 * 16 + 300 <= width
    Row {
        spacing: 16
        Stepper {
            id: moveStepper
            label: root.t("studio.timing.move")
            value: root.beat.moveS !== undefined ? root.beat.moveS : 2
            step: 0.5
            from: Studio.moveRange[0]
            to: Studio.moveRange[1]
            decimals: 1
            unit: root.unitS
            enabled: !root.first
            opacity: enabled ? 1 : 0.35
            onChanged: (v) => Studio.setMoveSeconds(Studio.selectedBeat, v)
            onFinished: Studio.endGesture()
        }
        Stepper {
            id: holdStepper
            label: root.t("studio.timing.hold")
            value: root.beat.holdS !== undefined ? root.beat.holdS : 0
            step: 1
            from: Studio.holdRange[0]
            to: Studio.holdRange[1]
            decimals: 0
            unit: root.unitS
            onChanged: (v) => Studio.setHoldSeconds(Studio.selectedBeat, v)
            onFinished: Studio.endGesture()
        }
        // the selected pose's rarely used actions (rename, order, duplicate, delete) behind one labelled button
        // (the header's "More" menu has them too)
        ToolButton {
            id: moreBtn
            objectName: "poseMore"
            icon: "more"
            kind: "ghost"
            textSize: 36
            text: root.roomy ? root.t("studio.strip.more") : ""
            tooltip: root.t("studio.strip.more")
            onClicked: if (root.popover) root.popover.openAt(moreBtn, root.t("studio.strip.more"), root.moreActions(), (k) => root.act(k))
        }
    }
    Row {
        spacing: 16
        Stepper {
            id: reps
            label: root.t("studio.timing.reps")
            value: Studio.repetitions
            step: 1
            from: 1
            to: 20
            unit: root.t("studio.timing.unit_times")
            onChanged: (v) => Studio.setRepetitions(Math.round(v))
            onFinished: Studio.endGesture()
        }
        Segmented {
            width: Math.min(760, root.width - reps.width - 16)
            current: Studio.sides
            textSize: 36
            options: (I18n.revision, [
                { "key": "none", "text": I18n.t("studio.timing.none") },
                { "key": "alternate", "text": I18n.t("studio.timing.alternate") },
                { "key": "left_then_right", "text": I18n.t("studio.timing.left_then_right") }
            ])
            onChosen: (key) => Studio.setSides(key)
        }
    }
}
