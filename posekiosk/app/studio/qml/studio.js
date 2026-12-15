// Shared wording of the Pose Studio: names of key poses, body parts and facings, and the plain-language text of the
// compile report's warnings (UI_DESIGN 8: "warnings in plain language"). Every string comes from the catalogues
// through `t(key, args)`, the caller's I18n.t (so bindings that call these re-evaluate on a language switch).
.pragma library

/** Display name of a beat of Studio.beats: its label, or "start" / "back to start" / "pose N". */
function beatName(b, lang, t) {
    if (!b)
        return ""
    var label = lang === "en" ? (b.labelEn || b.labelKo) : (b.labelKo || b.labelEn)
    if (b.first)
        return label || t("studio.strip.start")
    if (b.returns)
        return t("studio.strip.back_to", { "name": label || t("studio.strip.start") })
    return label || t("studio.strip.pose", { "n": b.number - 1 })
}

/** Name of a key pose by key (first beat that shows it). */
function keyName(key, beats, lang, t) {
    if (!key || !beats)
        return ""
    for (var i = 0; i < beats.length; i++) {
        if (beats[i].key === key && !beats[i].returns)
            return beatName(beats[i], lang, t)
    }
    for (var j = 0; j < beats.length; j++) {
        if (beats[j].key === key)
            return beatName(beats[j], lang, t)
    }
    return key
}

/** One body part of a report element / warning part ({kind, name, a, b}). */
function partName(p, t) {
    if (!p)
        return ""
    if (p.kind === "joint")
        return t("studio.joint." + p.name)
    if (p.kind === "relation") {
        if (p.a && p.b)
            return t("studio.relation_join", { "a": t("studio.landmark." + p.a), "b": t("studio.landmark." + p.b) })
        return String(p.name).replace(/_/g, " ")
    }
    return t("studio.segment." + p.name)
}

function partsText(parts, t) {
    var out = []
    for (var i = 0; i < (parts ? parts.length : 0); i++) {
        var n = partName(parts[i], t)
        if (n && out.indexOf(n) < 0)
            out.push(n)
    }
    return out.join(" · ")
}

/** A heading (degrees; positive = turned toward the visitor's own left) in words. */
function facingWords(deg, t) {
    var a = Math.round(Math.abs(deg))
    if (a < 8)
        return t("studio.report.front")
    if (a > 172)
        return t("studio.report.back")
    return t(deg > 0 ? "studio.report.turn_left" : "studio.report.turn_right", { "deg": a })
}

/** Plain-language text of a warning of Studio.report.warnings. `beats` = Studio.beats. */
function warningText(w, beats, lang, t, facingDeg, bestDeg) {
    if (!w)
        return ""
    var variant = w.variant || w.code
    var known = ["no_motion", "indistinguishable", "indistinguishable_hidden", "hidden", "joint_limit", "balance",
                 "facing_poor", "no_visibility_model"]
    if (known.indexOf(variant) < 0)
        return lang === "en" ? w.en : w.ko
    var pose = keyName(w.key, beats, lang, t)
    if (!pose && w.beat >= 0 && beats && w.beat < beats.length)
        pose = beatName(beats[w.beat], lang, t)
    var args = {
        "pose": pose || t("studio.warn.this_pose"),
        "parts": partsText(w.parts, t),
        "facing": facingWords(facingDeg || 0, t),
        "best": facingWords(bestDeg || 0, t)
    }
    return t("studio.warn." + variant, args)
}

/** Severity of a warning for its colour: "block" (the exercise cannot be scored as authored) or "note". */
function warningLevel(w) {
    var v = w ? (w.variant || w.code) : ""
    return (v === "no_motion" || v === "indistinguishable" || v === "indistinguishable_hidden" || v === "joint_limit")
           ? "block" : "note"
}
