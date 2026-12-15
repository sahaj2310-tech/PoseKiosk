// Smoother - frame-driven exponential smoothing of a number toward `target` (time constant `tau` seconds, optional
// speed cap `maxRate` units per second). Unlike a Behavior, it keeps converging when the target changes on every
// frame (live engine data at 15-60 Hz), and it stops running once settled.
//     Smoother { id: s; target: root.value; tau: 0.18 }   ... s.value
import QtQuick

FrameAnimation {
    id: smoother

    property real target: 0
    /** The smoothed value (starts at the initial target; never bound, so it can trail the target). */
    property real value: 0
    property real tau: 0.2
    /** Maximum change per second; 0 = unlimited. */
    property real maxRate: 0
    property real epsilon: 1e-4

    /** Jump to the target at once. */
    function snap() { value = target }

    Component.onCompleted: value = target
    running: Math.abs(target - value) > epsilon
    onTriggered: {
        const dt = Math.max(0, Math.min(0.1, frameTime))
        let d = (target - value) * (1 - Math.exp(-dt / Math.max(0.001, tau)))
        if (maxRate > 0)
            d = Math.max(-maxRate * dt, Math.min(maxRate * dt, d))
        value = Math.abs(target - value - d) <= epsilon ? target : value + d
    }
}
