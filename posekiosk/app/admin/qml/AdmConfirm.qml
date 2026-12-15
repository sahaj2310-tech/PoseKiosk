// AdmConfirm - a modal question over the admin area: title, consequences, and two answers (or three: `alt`, e.g.
// Save / Discard / Cancel for unsaved drafts). Destructive answers use `holdMs` (press and hold) so a single stray
// click cannot delete data. Escape or a click outside cancels (`onCancel` hears it).
import QtQuick
import QtQuick.Layouts
import Posekiosk

Item {
    id: root

    property string titleKey: ""
    property var titleArgs: undefined
    property string bodyKey: ""
    property var bodyArgs: undefined
    property string bodyText: ""
    property string confirmKey: "admin.common.confirm"
    property string tone: "danger"
    property string icon: "warn"
    property int holdMs: 0
    property string confirmIcon: "check"
    property string altKey: ""
    property string altIcon: ""
    /** Text of the answer that cancels (e.g. "Later"). */
    property string cancelKey: "admin.common.cancel"
    property var onConfirm: null
    property var onAlt: null
    property var onCancel: null
    readonly property bool shown: _open

    property bool _open: false

    /** spec: {title, titleArgs, body, bodyArgs, bodyText, confirm, tone, icon, holdMs, confirmIcon, onConfirm,
     *  alt, altIcon, onAlt (a third answer between cancel and confirm), cancel (its text key), onCancel}. */
    function ask(spec) {
        titleKey = spec.title || ""
        titleArgs = spec.titleArgs
        bodyKey = spec.body || ""
        bodyArgs = spec.bodyArgs
        bodyText = spec.bodyText || ""
        confirmKey = spec.confirm || "admin.common.confirm"
        tone = spec.tone || "danger"
        icon = spec.icon || "warn"
        holdMs = spec.holdMs || 0
        confirmIcon = spec.confirmIcon || (tone === "danger" ? "trash" : "check")
        altKey = spec.alt || ""
        altIcon = spec.altIcon || ""
        cancelKey = spec.cancel || "admin.common.cancel"
        onConfirm = spec.onConfirm || null
        onAlt = spec.onAlt || null
        onCancel = spec.onCancel || null
        _open = true
        Qt.callLater(cancelButton.forceActiveFocus)
    }
    /** Close without an answer (cancel): `onCancel` runs. */
    function close() {
        const fn = onCancel
        _finish()
        if (fn)
            fn()
    }
    function _finish() { _open = false; onConfirm = null; onAlt = null; onCancel = null }

    anchors.fill: parent
    visible: reveal > 0.01
    z: 50
    property real reveal: _open ? 1 : 0
    Behavior on reveal { NumberAnimation { duration: Theme.normal; easing.type: Theme.easing } }

    Keys.onEscapePressed: root.close()

    Rectangle {
        anchors.fill: parent
        color: Theme.alpha(Theme.ink, 0.80)
        opacity: root.reveal
        TapHandler { onTapped: root.close() }
    }

    Item {
        id: sheet
        width: Math.min(root.width - 2 * Adm.pad, 1400)
        height: col.implicitHeight + 2 * Adm.pad + 20
        anchors.centerIn: parent
        anchors.verticalCenterOffset: (1 - root.reveal) * 60
        opacity: root.reveal
        scale: 0.96 + 0.04 * root.reveal

        Panel {
            anchors.fill: parent
            radius: Adm.radius
            padding: 0
            accent: root.tone === "danger" ? Adm.bad : Theme.aqua
            accentStrength: 0.8
        }
        TapHandler { }  // swallow taps on the sheet

        ColumnLayout {
            id: col
            x: Adm.pad + 10
            y: Adm.pad + 10
            width: sheet.width - 2 * Adm.pad - 20
            spacing: Adm.gap
            RowLayout {
                spacing: Adm.gap
                Layout.fillWidth: true
                AdmIcon {
                    name: root.icon
                    size: 88
                    color: root.tone === "danger" ? Adm.bad : Theme.aqua
                    Layout.alignment: Qt.AlignTop
                }
                ColumnLayout {
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    AdmText {
                        role: "heading"
                        text: Adm.t(root.titleKey, root.titleArgs)
                        wrapMode: Text.WordWrap
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                    AdmText {
                        role: "body"
                        text: root.bodyText.length > 0 ? root.bodyText : Adm.t(root.bodyKey, root.bodyArgs)
                        color: Theme.textSoft
                        wrapMode: Text.WordWrap
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                }
            }
            AdmText {
                visible: root.holdMs > 0
                role: "caption"
                key: "admin.common.hold_to_confirm"
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
            }
            // the answers: on a narrow screen with three of them they wrap to two rows (confirm stays last)
            Flow {
                id: answers
                spacing: Adm.gapSm
                Layout.fillWidth: true
                layoutDirection: Qt.RightToLeft
                AdmButton {
                    objectName: "confirmAnswer"
                    key: root.confirmKey
                    kind: root.tone === "danger" ? "danger" : "primary"
                    holdMs: root.holdMs
                    icon: root.confirmIcon
                    onClicked: {
                        const fn = root.onConfirm
                        root._finish()
                        if (fn)
                            fn()
                    }
                }
                AdmButton {
                    objectName: "altAnswer"
                    visible: root.altKey.length > 0
                    key: root.altKey
                    icon: root.altIcon
                    kind: "secondary"
                    onClicked: {
                        const fn = root.onAlt
                        root._finish()
                        if (fn)
                            fn()
                    }
                }
                AdmButton {
                    id: cancelButton
                    objectName: "cancelAnswer"
                    key: root.cancelKey
                    kind: "ghost"
                    onClicked: root.close()
                }
            }
        }
    }
}
