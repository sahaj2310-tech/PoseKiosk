// SettingsPage - the configuration values an administrator may change (UI_DESIGN 7 "Settings"): language default,
// sounds and speech, contrast, screen fit and the start-up screen check, strictness (scoring difficulty_scale),
// hold-time multiplier, a fixed hold time, range adaptation, idle timeout, survey, duel rounds, privacy notice, the pose
// model, the admin area's own timeout and the PIN. Every change is validated by the configuration schema and saved at
// once. A new pose model is used from the engine's next start: the page offers to restart the engine now.
import QtQuick
import QtQuick.Layouts
import Posekiosk
import Posekiosk.Native

AdmPage {
    id: page

    titleKey: "admin.set.title"
    subtitleKey: "admin.set.subtitle"

    readonly property QtObject s: Admin.settings
    /** The start-up display check (Shell.displayFit), or null. */
    readonly property QtObject fit: Shell.displayFit
    readonly property bool engineUp: !!Admin.engine && Admin.engine.connected === true
    readonly property var groups: [
        { "id": "language", "icon": "sound", "key": "admin.set.group.language" },
        { "id": "display", "icon": "sun", "key": "admin.set.group.display" },
        { "id": "difficulty", "icon": "target", "key": "admin.set.group.difficulty" },
        { "id": "flow", "icon": "courses", "key": "admin.set.group.flow" },
        { "id": "perception", "icon": "standing", "key": "admin.set.group.perception" },
        { "id": "admin", "icon": "lock", "key": "admin.set.group.admin" }
    ]
    function itemsOf(group) { return page.s.items.filter(i => i.group === group) }
    function valueOf(key) {
        const it = page.s.items.find(i => i.key === key)
        return it ? it.value : undefined
    }
    function modelName(v) { return v ? Adm.t("admin.set.model." + v) : "" }
    /** Restart the engine now (Restart now) or let the saved model wait for the next start (Later). */
    function askRestart() {
        if (!page.host)
            return
        page.host.ask({
            "title": "admin.set.model.restart_q",
            "bodyText": Adm.t("admin.set.model.restart_body", { "name": page.modelName(page.valueOf("perception.model_size")) }),
            "confirm": "admin.set.model.restart_now", "cancel": "admin.set.model.later",
            "tone": "info", "icon": "refresh", "confirmIcon": "refresh",
            "onConfirm": function () { page.s.restartEngine() }
        })
    }
    /** Save a setting; switching off the visitors' privacy notice asks first (the toggle follows only the saved value);
     *  a new pose model asks whether to restart the engine now. */
    function change(key, value) {
        if (key === "privacy.notice_required" && value === false && page.host)
            page.host.ask({
                "title": "admin.set.privacy_off_q", "body": "admin.set.privacy_off_body",
                "confirm": "admin.set.privacy_off", "tone": "danger", "icon": "shield", "confirmIcon": "check",
                "onConfirm": function () { page.s.setValue(key, false) }
            })
        else if (key === "perception.model_size") {
            page.s.setValue(key, value)
            if (page.s.message.tone !== "error" && page.engineUp && page.valueOf(key) !== page.s.modelInUse)
                page.askRestart()
        } else
            page.s.setValue(key, value)
    }

    // a fit chosen on the display check is saved there: show it here too
    Connections {
        target: page.fit
        function onOpenChanged() {
            if (page.fit && !page.fit.open)
                page.s.refresh()
        }
    }

    AdmText {
        visible: !page.s.available
        role: "label"
        key: "admin.set.unavailable"
        color: Adm.warn
        Layout.fillWidth: true
    }

    GridLayout {
        Layout.fillWidth: true
        columns: page.wide ? 2 : 1
        columnSpacing: Adm.gap
        rowSpacing: Adm.gap
        Repeater {
            model: page.groups
            AdmCard {
                id: group
                required property var modelData
                // (a group whose settings this configuration does not have is left out)
                visible: group.modelData.id === "admin" || page.itemsOf(group.modelData.id).length > 0
                titleKey: modelData.key
                icon: modelData.icon
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Repeater {
                    model: page.itemsOf(group.modelData.id)
                    SettingRow {
                        required property var modelData
                        spec: modelData
                        message: page.s.message
                        onSetValue: (key, value) => page.change(key, value)
                        onResetValue: (key) => {
                            if (key === "perception.model_size")
                                page.change(key, modelData.default)  // (asks about the restart too)
                            else
                                page.s.reset(key)
                        }
                    }
                }
                // the display group also shows the start-up screen check again
                ColumnLayout {
                    visible: group.modelData.id === "display" && page.fit !== null
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    Rectangle { Layout.fillWidth: true; Layout.preferredHeight: Adm.hairline; color: Theme.alpha(Theme.line, 0.6) }
                    RowLayout {
                        spacing: Adm.gap
                        Layout.fillWidth: true
                        Layout.topMargin: Adm.gapSm
                        ColumnLayout {
                            spacing: 4
                            Layout.fillWidth: true
                            AdmText { role: "label"; key: "admin.set.fit_check.label" }
                            AdmText {
                                role: "caption"
                                key: "admin.set.fit_check.desc"
                                wrapMode: Text.WordWrap
                                elide: Text.ElideNone
                                Layout.fillWidth: true
                            }
                            AdmText {
                                objectName: "fitScreenNow"
                                role: "caption"
                                color: Theme.textSoft
                                text: page.fit ? Adm.t("admin.set.fit_check.screen", {
                                          "name": page.fit.screen.virtual ? Adm.t("fit.preview_window") : page.fit.screen.name,
                                          "w": page.fit.screen.width, "h": page.fit.screen.height }) : ""
                                wrapMode: Text.WordWrap
                                elide: Text.ElideNone
                                Layout.fillWidth: true
                            }
                        }
                        AdmButton {
                            objectName: "fitCheckNow"
                            icon: "eye"
                            key: "admin.set.fit_check.button"
                            kind: "secondary"
                            onClicked: if (page.fit) page.fit.show("admin")
                        }
                    }
                }
                // the perception group: the model the running engine uses, and a restart for a saved change
                RowLayout {
                    visible: group.modelData.id === "perception"
                    spacing: Adm.gap
                    Layout.fillWidth: true
                    AdmText {
                        objectName: "modelInUse"
                        readonly property string saved: page.valueOf("perception.model_size") || ""
                        readonly property bool pending: page.s.modelInUse !== "" && saved !== "" && saved !== page.s.modelInUse
                        role: "caption"
                        text: page.s.modelInUse === "" ? Adm.t("admin.set.model.in_use_unknown")
                              : Adm.t("admin.set.model.in_use", { "name": page.modelName(page.s.modelInUse) })
                                + (pending ? "  ·  " + Adm.t("admin.set.model.pending", { "name": page.modelName(saved) }) : "")
                        color: pending ? Adm.warn : Theme.textSoft
                        wrapMode: Text.WordWrap
                        elide: Text.ElideNone
                        Layout.fillWidth: true
                    }
                    AdmButton {
                        objectName: "restartEngine"
                        visible: page.engineUp
                        compact: true
                        kind: "secondary"
                        icon: "refresh"
                        key: "admin.set.model.restart"
                        onClicked: page.askRestart()
                    }
                }
                // the admin group also changes the PIN
                ColumnLayout {
                    visible: group.modelData.id === "admin"
                    spacing: Adm.gapSm
                    Layout.fillWidth: true
                    Rectangle { Layout.fillWidth: true; Layout.preferredHeight: Adm.hairline; color: Theme.alpha(Theme.line, 0.6) }
                    RowLayout {
                        spacing: Adm.gap
                        Layout.fillWidth: true
                        Layout.topMargin: Adm.gapSm
                        ColumnLayout {
                            spacing: 4
                            Layout.fillWidth: true
                            AdmText { role: "label"; key: "admin.set.pin.label" }
                            AdmText {
                                role: "caption"
                                key: "admin.set.pin.desc"
                                wrapMode: Text.WordWrap
                                elide: Text.ElideNone
                                Layout.fillWidth: true
                            }
                        }
                        AdmButton { icon: "key"; key: "admin.set.pin.change"; kind: "secondary"; onClicked: Admin.pin.beginChange() }
                    }
                }
            }
        }
    }
}
