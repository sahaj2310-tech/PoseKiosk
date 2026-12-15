// Gallery - development screen for the Posekiosk component library: every component on a KioskCanvas with realistic fake
// data and scripted motion. Pages: "indicators", "selection", "mirror", "type". Left / Right (or 1-4) switch pages,
// L toggles the language through I18n.setLanguage when the I18n service offers it.
//
// Run alone with tests/app/gallery_run.py (registers stand-ins for Posekiosk.Native and can render every page to
// var/shots/gallery_*.png). Sample strings live in `sample` below and are used only when the I18n service does not
// know a "gallery.*" key, so the gallery also runs inside the real application.
import QtQuick
import QtQuick.Shapes
import Posekiosk
import Posekiosk.Native

Item {
    id: gallery

    width: 501
    height: 1440
    focus: true

    property string page: "indicators"
    readonly property var pages: ["indicators", "selection", "mirror", "type", "pass"]
    property bool reflow: true
    /** Scripted time, seconds. startClock picks the moment (used for deterministic screenshots). */
    property real startClock: 0
    property real clock: startClock
    property bool running: true
    property int rotationDeg: 0

    FrameAnimation {
        running: gallery.running
        onTriggered: gallery.clock += frameTime
    }

    Keys.onLeftPressed: page = pages[(pages.indexOf(page) + pages.length - 1) % pages.length]
    Keys.onRightPressed: page = pages[(pages.indexOf(page) + 1) % pages.length]
    Keys.onPressed: (event) => {
        if (event.key >= Qt.Key_1 && event.key <= Qt.Key_5)
            page = pages[event.key - Qt.Key_1]
        else if (event.key === Qt.Key_L && I18n.setLanguage)
            I18n.setLanguage(I18n.language === "en" ? "ko" : "en")
    }

    // ------------------------------------------------------------------------------------------- sample text
    readonly property var sample: ({
        "ko": {
            "gallery.page.indicators": "인디케이터",
            "gallery.page.selection": "무엇을 해볼까요?",
            "gallery.page.mirror": "목 옆으로 기울이기",
            "gallery.page.type": "타이포그래피",
            "gallery.ex.what": "목 옆 근육을 늘려요",
            "gallery.ex.how": "어깨는 내리고, 귀를 어깨 쪽으로 천천히",
            "gallery.ex.side": "이번엔 오른쪽",
            "gallery.cue.tilt": "고개를 조금 더 기울여요",
            "gallery.cue.arm": "왼팔을 조금 더 높이",
            "gallery.cue.shoulder": "어깨에 힘을 빼요",
            "gallery.cue.back": "한 걸음 뒤로 가 주세요",
            "gallery.cue.hold": "좋아요, 그대로 버텨요!",
            "gallery.mode.course": "스트레칭 코스",
            "gallery.mode.course.sub": "약 4분 · 따라 하며 배워요",
            "gallery.mode.duel": "2인 대결",
            "gallery.mode.duel.sub": "누가 더 정확할까?",
            "gallery.mode.duel.badge": "친구를 불러요",
            "gallery.mode.wall": "포즈 월",
            "gallery.mode.wall.sub": "다가오는 벽을 통과해요",
            "gallery.mode.lang": "English",
            "gallery.mode.exit": "그만하기",
            "gallery.nick.1": "용감한 수달",
            "gallery.nick.2": "날쌘 치타",
            "gallery.toast.joined": "두 번째 플레이어가 참여했어요",
            "gallery.btn.again": "다시 하기",
            "gallery.btn.next": "다음 동작",
            "gallery.privacy": "영상은 저장하지 않아요 · 자세 점수만 기록해요",
            "gallery.lang": "한국어 · EN",
            "gallery.attract": "가까이 오면 시작해요",
            "gallery.type.headline": "바른 자세, 가벼운 몸",
            "gallery.type.short": "바른 자세",
            "gallery.type.body": "손을 머리 위로 들면 시작!",
            "gallery.type.label": "어깨 · 목 · 허리",
            "gallery.stars": "오늘 어땠나요?",
            "gallery.page.pass": "새 구성 요소",
            "gallery.badge.measuring": "몸에 맞추는 중",
            "gallery.badge.done": "준비 완료!",
            "gallery.cue.long": "1m 뒤로 가 주세요 · 왼쪽 아래팔이 안 보여요",
            "gallery.icons": "발자국 · 스트레칭 · 대결 · 포즈 월"
        },
        "en": {
            "gallery.page.indicators": "Indicators",
            "gallery.page.selection": "What shall we do?",
            "gallery.page.mirror": "Neck side tilt",
            "gallery.page.type": "Typography",
            "gallery.ex.what": "Stretches the side of your neck",
            "gallery.ex.how": "Shoulders down, ear slowly toward the shoulder",
            "gallery.ex.side": "Now the right side",
            "gallery.cue.tilt": "Tilt your head a little more",
            "gallery.cue.arm": "Raise your left arm a bit higher",
            "gallery.cue.shoulder": "Relax your shoulders",
            "gallery.cue.back": "Please take a step back",
            "gallery.cue.hold": "Great - hold it there!",
            "gallery.mode.course": "Stretch course",
            "gallery.mode.course.sub": "About 4 min · learn as you go",
            "gallery.mode.duel": "2-player duel",
            "gallery.mode.duel.sub": "Who matches best?",
            "gallery.mode.duel.badge": "Bring a friend",
            "gallery.mode.wall": "Pose wall",
            "gallery.mode.wall.sub": "Fit through the wall",
            "gallery.mode.lang": "한국어",
            "gallery.mode.exit": "Stop",
            "gallery.nick.1": "Brave Otter",
            "gallery.nick.2": "Swift Cheetah",
            "gallery.toast.joined": "Player two has joined",
            "gallery.btn.again": "Again",
            "gallery.btn.next": "Next move",
            "gallery.privacy": "No video is stored · only pose scores",
            "gallery.lang": "EN · 한국어",
            "gallery.attract": "Come closer to start",
            "gallery.type.headline": "Stand tall, move light",
            "gallery.type.short": "Stand tall",
            "gallery.type.body": "Raise a hand above your head to start!",
            "gallery.type.label": "Shoulders · neck · back",
            "gallery.stars": "How was it today?",
            "gallery.page.pass": "New components",
            "gallery.badge.measuring": "Fitting to your body",
            "gallery.badge.done": "All set!",
            "gallery.cue.long": "Step back about 1 m · I can't see your left forearm",
            "gallery.icons": "Footprints · stretch · duel · Pose Wall"
        }
    })

    function s(key) {
        const lang = I18n.revision >= 0 && I18n.language === "en" ? "en" : "ko"
        const v = I18n.t(key)
        if (v && v !== key)
            return v
        const table = sample[lang]
        return table[key] !== undefined ? table[key] : key
    }
    function sampleIn(lang, key) { return sample[lang][key] }

    // ---------------------------------------------------------------------------------- fake person (image px)
    readonly property real imgW: 1920
    readonly property real imgH: 1080

    /** Joint positions of a standing person doing a neck side tilt, image pixels. */
    function personJoints(cx, feetY, hp, tilt) {
        function P(dx, dy) { return Qt.point(cx + dx * hp, feetY + dy * hp) }
        const ht = tilt
        return {
            head: P(-0.055 * ht, -0.925 + 0.01 * ht), neck: P(0, -0.83),
            ls: P(0.115, -0.80), rs: P(-0.115, -0.80), le: P(0.135, -0.62), re: P(-0.135, -0.62),
            lw: P(0.125, -0.45), rw: P(-0.125, -0.45), lh: P(0.065, -0.50), rh: P(-0.065, -0.50),
            lk: P(0.07, -0.27), rk: P(-0.07, -0.27), la: P(0.075, -0.035), ra: P(-0.075, -0.035),
            pelvis: P(0, -0.50), hr: 0.068 * hp
        }
    }
    // The visitor drifts slowly (shows the auto-framing ease) and tilts the head in and out.
    readonly property real personX: imgW * 0.52 + 150 * Math.sin(clock * 0.35)
    readonly property real personFeet: imgH * 0.95
    readonly property real personH: imgH * 0.80
    readonly property real tilt: 0.55 + 0.45 * Math.sin(clock * 0.9)
    readonly property var joints: personJoints(personX, personFeet, personH, tilt)
    readonly property var ghostJoints: personJoints(personX, personFeet, personH, 1.35)
    readonly property rect personBox: Qt.rect(personX - 0.19 * personH, personFeet - 1.0 * personH, 0.38 * personH, 1.04 * personH)
    readonly property real liveScore: 0.62 + 0.3 * (0.5 + 0.5 * Math.sin(clock * 0.9))

    // ------------------------------------------------------------------------------------------------ canvas
    KioskCanvas {
        id: canvas
        anchors.fill: parent
        reflow: gallery.reflow
        rotationDeg: gallery.rotationDeg

        Loader {
            id: pageLoader
            width: canvas.surfaceWidth
            height: canvas.surfaceHeight
            sourceComponent: gallery.page === "selection" ? selectionPage
                           : gallery.page === "mirror" ? mirrorPage
                           : gallery.page === "type" ? typePage
                           : gallery.page === "pass" ? passPage
                           : indicatorsPage
        }
    }

    // ===================================================================================== PRODUCT PASS (S5, S7)
    Component {
        id: passPage
        Item {
            id: pp
            readonly property real colW: width - 2 * Theme.margin
            readonly property real cyc: (gallery.clock % 6) / 6

            TopBar {
                id: passBar
                width: parent.width
                height: Theme.zoneA
                title: gallery.s("gallery.page.pass")
                step: 2
                steps: 5
            }

            Column {
                x: Theme.margin
                y: passBar.height + Theme.s3
                width: pp.colW
                spacing: Theme.s6

                Row {
                    spacing: Theme.s6
                    anchors.horizontalCenter: parent.horizontalCenter
                    ProgressBadge {
                        size: 300
                        progress: pp.cyc
                        caption: gallery.s("gallery.badge.measuring")
                    }
                    ProgressBadge {
                        size: 300
                        done: true
                        glyph: "camera"
                        caption: gallery.s("gallery.badge.done")
                    }
                }

                PhaseBar {
                    width: pp.colW
                    legs: [{ "kind": "move" }, { "kind": "hold" }, { "kind": "move" }]
                    current: 1
                    phase: pp.cyc
                    reps: 1
                    repsTotal: 3
                    timeProgress: pp.cyc
                }
                PhaseBar {
                    width: pp.colW
                    legs: 2
                    current: 0
                    phase: 0.6
                    timeProgress: 0.4
                    frozen: true
                }

                Row {
                    spacing: Theme.s4
                    ScoreRing {
                        compact: true
                        value: gallery.liveScore
                        holdSeconds: 8 * (1 - pp.cyc)
                    }
                    ScoreRing {
                        compact: true
                        known: false
                    }
                }

                VisibilityHint {
                    compact: true
                    width: Math.min(pp.colW, implicitWidth)
                    reasonKey: "visibility.step_back"
                }

                CueBanner {
                    width: pp.colW
                    height: 176
                    text: gallery.s("gallery.cue.long")
                    direction: "back"
                }

                ZoneMap {
                    width: pp.colW
                    height: 640
                    youTrackId: 4
                    target: ({ "x": 0, "z": 2.4 })
                    people: [{ "trackId": 4, "slot": -1, "engaged": false, "inZone": true, "x": 0.35, "z": 2.0 },
                             { "trackId": 7, "slot": -1, "engaged": false, "inZone": false, "x": -1.4, "z": 3.1 }]
                }

                Panel {
                    width: pp.colW
                    height: 300
                    Row {
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Theme.s6
                        Repeater {
                            model: ["footprints", "stretch", "duel", "wall"]
                            Icon {
                                required property var modelData
                                size: 150
                                name: modelData
                                color: Theme.aqua
                            }
                        }
                    }
                }
                Text {
                    text: gallery.s("gallery.icons")
                    color: Theme.muted
                    font.family: Theme.fontFamily
                    font.pixelSize: Theme.textSm
                }
                Row {
                    spacing: Theme.s4
                    PillButton { text: gallery.s("gallery.btn.again"); kind: "ghost" }
                    PillButton { text: gallery.s("gallery.btn.next"); kind: "glass"; icon: "arrow" }
                }
            }
        }
    }

    // ============================================================================================== INDICATORS
    Component {
        id: indicatorsPage
        Item {
            id: ip
            readonly property bool wide: canvas.aspectClass === "landscape" && canvas.reflowed
            readonly property real colW: 1217

            TopBar {
                id: bar
                width: ip.wide ? ip.colW + 2 * Theme.margin : parent.width
                height: ip.wide ? 360 : Theme.zoneA
                title: gallery.s("gallery.page.indicators")
                step: 0
                steps: 4
            }

            Flow {
                x: Theme.margin
                y: bar.height + Theme.s3
                width: parent.width - 2 * Theme.margin
                height: parent.height - y - Theme.s4
                flow: Flow.TopToBottom
                spacing: Theme.gap

                Item {
                    width: ip.colW
                    height: 600
                    ScoreRing {
                        width: 580
                        height: 580
                        value: gallery.liveScore
                        pulseAt: 0.88
                    }
                    HoldRing {
                        x: ip.colW - width
                        width: 600
                        height: 600
                        readonly property real cycle: (gallery.clock % 9) / 9
                        totalSeconds: 8
                        progress: Math.min(1, cycle * 1.15)
                        secondsLeft: Math.max(0, 8 * (1 - Math.min(1, cycle * 1.15)))
                    }
                }

                PhaseBar {
                    width: ip.colW
                    legs: [{ "kind": "move" }, { "kind": "hold" }, { "kind": "move" }]
                    readonly property real t: (gallery.clock * 0.22) % 3
                    current: Math.floor(t)
                    phase: t - Math.floor(t)
                    reps: 2
                    repsTotal: 5
                }

                CueBanner {
                    width: ip.colW
                    readonly property var cues: [["gallery.cue.tilt", "left"], ["gallery.cue.arm", "up"], ["gallery.cue.back", "back"],
                                                 ["gallery.cue.shoulder", "down"], ["gallery.cue.hold", "ok"]]
                    readonly property int which: Math.floor(gallery.clock / 2.6) % cues.length
                    text: gallery.s(cues[which][0])
                    direction: cues[which][1]
                }

                Item {
                    width: ip.colW
                    height: 760
                    FacingHint {
                        width: 660
                        height: 760
                        radians: false
                        heading: 10 + 40 * Math.sin(gallery.clock * 0.5)
                        target: -45
                    }
                    Column {
                        x: 700
                        width: ip.colW - 700
                        spacing: Theme.s5
                        Countdown {
                            id: demoCountdown
                            anchors.horizontalCenter: parent.horizontalCenter
                            width: 440
                            height: 440
                            Component.onCompleted: start()
                            onFinished: restartTimer.start()
                            Timer { id: restartTimer; interval: 1600; onTriggered: demoCountdown.start() }
                        }
                        StarRow {
                            anchors.horizontalCenter: parent.horizontalCenter
                            count: 3
                            starSize: 140
                            spacing: Theme.s4
                            value: 2
                        }
                    }
                }

                VisibilityHint {
                    width: ip.colW
                    height: 400
                    reasonKey: ["visibility.step_back", "visibility.come_closer", "visibility.turn_front"][Math.floor(gallery.clock / 4) % 3]
                }

                Item {
                    width: ip.colW
                    height: 300
                    Text {
                        id: starsTitle
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: gallery.s("gallery.stars")
                        color: Theme.text
                        font.family: Theme.fontFamily
                        font.weight: Theme.semibold
                        font.pixelSize: Theme.textMd
                    }
                    StarRow {
                        anchors.top: starsTitle.bottom
                        anchors.topMargin: Theme.s3
                        anchors.horizontalCenter: parent.horizontalCenter
                        count: 5
                        starSize: 170
                        spacing: Theme.s4
                        interactive: true
                        value: 4
                    }
                }
            }
        }
    }

    // ============================================================================================== SELECTION
    Component {
        id: selectionPage
        Item {
            id: sp
            readonly property bool wide: canvas.aspectClass === "landscape" && canvas.reflowed
            readonly property real tileW: 1100
            readonly property real tileH: 400
            readonly property real col2X: wide ? 1337 + Theme.gap : 0
            readonly property real stackX: (1337 - tileW) / 2
            readonly property real stackY: wide ? 420 : 600

            TopBar {
                id: bar
                width: sp.wide ? 1337 : parent.width
                height: sp.wide ? 380 : Theme.zoneA
                title: gallery.s("gallery.page.selection")
                step: 1
                steps: 4
                PlayerBadge {
                    slot: 0
                    nickname: ""
                    textSize: Theme.textSm
                }
            }

            Toast {
                id: toast
                x: sp.stackX
                y: sp.wide ? 250 : 418
                width: sp.tileW
                kind: "success"
                duration: 3800
                Timer {
                    interval: 6000
                    running: true
                    repeat: true
                    triggeredOnStart: true
                    onTriggered: toast.show(gallery.s("gallery.toast.joined"), "success")
                }
            }

            Column {
                id: stack
                x: sp.stackX
                y: sp.stackY
                spacing: Theme.gap
                DwellTile {
                    id: t1
                    width: sp.tileW
                    height: sp.tileH
                    title: gallery.s("gallery.mode.course")
                    subtitle: gallery.s("gallery.mode.course.sub")
                    icon: "person"
                    accent: Theme.aqua
                }
                DwellTile {
                    id: t2
                    width: sp.tileW
                    height: sp.tileH
                    title: gallery.s("gallery.mode.duel")
                    subtitle: gallery.s("gallery.mode.duel.sub")
                    badge: gallery.s("gallery.mode.duel.badge")
                    icon: "persons"
                    accent: Theme.coral
                }
                DwellTile {
                    id: t3
                    width: sp.tileW
                    height: sp.tileH
                    title: gallery.s("gallery.mode.wall")
                    subtitle: gallery.s("gallery.mode.wall.sub")
                    icon: "game"
                    accent: Theme.violet
                }
                Row {
                    spacing: Theme.gap - 20
                    DwellTile {
                        id: t4
                        width: (sp.tileW - Theme.gap + 20) / 2
                        height: Theme.tileMinH
                        title: gallery.s("gallery.mode.lang")
                        icon: "language"
                        accent: Theme.amber
                    }
                    DwellTile {
                        width: (sp.tileW - Theme.gap + 20) / 2
                        height: Theme.tileMinH
                        title: gallery.s("gallery.mode.exit")
                        icon: "exit"
                        accent: Theme.muted
                    }
                }
            }

            // Scripted hand: settle on the duel tile (dwell fills), then visit the course tile, then the language tile.
            HandCursor {
                id: hand
                slot: 0
                readonly property real t: gallery.clock % 9
                readonly property var stops: [
                    [0.0, stack.x + t2.x + 620, stack.y + t2.y + 260],
                    [3.0, stack.x + t1.x + 700, stack.y + t1.y + 180],
                    [6.0, stack.x + t4.x + 300, stack.y + t4.parent.y + 200],
                    [9.0, stack.x + t2.x + 620, stack.y + t2.y + 260]
                ]
                function pos(tt) {
                    for (let i = 0; i < stops.length - 1; i++) {
                        const a = stops[i], b = stops[i + 1]
                        if (tt >= a[0] && tt < b[0]) {
                            const u = Math.max(0, Math.min(1, (tt - b[0] + 0.7) / 0.7))
                            const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2
                            return Qt.point(a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e)
                        }
                    }
                    return Qt.point(stops[0][1], stops[0][2])
                }
                readonly property point p: pos(t)
                x: p.x
                y: p.y
            }

            ZoneMap {
                id: zmap
                x: sp.wide ? sp.col2X : Theme.margin
                y: sp.wide ? 420 : 2560
                width: 1217
                height: sp.wide ? 900 : 720
                target: ({ "x": -0.05, "z": 2.1 })
                people: [
                    { "trackId": 1, "slot": 0, "engaged": true, "inZone": true, "x": 0.45 + 0.15 * Math.sin(gallery.clock * 0.6), "z": 2.25 },
                    { "trackId": 2, "slot": 1, "engaged": true, "inZone": true, "x": -0.3 - 0.2 * Math.sin(gallery.clock * 0.4), "z": 2.5 + 0.2 * Math.cos(gallery.clock * 0.5) },
                    { "trackId": 7, "slot": -1, "engaged": false, "inZone": false, "x": 1.55, "z": 3.6 }
                ]
            }

            Row {
                id: badges
                x: sp.wide ? sp.col2X : Theme.margin
                y: sp.wide ? zmap.y + zmap.height + Theme.gap : 3360
                spacing: Theme.s5
                PlayerBadge { slot: 0; nickname: gallery.s("gallery.nick.1") }
                PlayerBadge { slot: 1; nickname: gallery.s("gallery.nick.2"); active: Math.sin(gallery.clock * 0.8) > -0.3 }
            }
            Row {
                x: sp.wide ? sp.col2X : Theme.margin
                y: badges.y + badges.height + Theme.s6
                spacing: Theme.s5
                PillButton { kind: "solid"; text: gallery.s("gallery.btn.next"); icon: "arrow" }
                PillButton { kind: "glass"; text: gallery.s("gallery.btn.again"); icon: "turn"; accent: Theme.amber }
                PillButton { kind: "ghost"; icon: "language"; accent: Theme.muted }
            }
        }
    }

    // ================================================================================================= MIRROR
    Component {
        id: mirrorPage
        Item {
            id: mp
            readonly property bool wide: canvas.aspectClass === "landscape" && canvas.reflowed
            readonly property bool tower: !canvas.reflowed || canvas.aspectClass === "tower"
            readonly property bool reflowShort: canvas.reflowed && canvas.aspectClass === "portrait"
            readonly property real pw: width
            readonly property real ph: height
            // Zones (tower values; compressed for a short portrait surface).
            readonly property real topH: tower ? Theme.zoneA : 330
            readonly property real footH: tower ? Theme.canvasHeight - Theme.zoneC : 170
            readonly property real coachH: tower ? Theme.zoneC - Theme.zoneB : 700
            readonly property rect mirrorRect: wide ? Qt.rect(Theme.margin, Theme.margin, Math.min(pw * 0.56, (ph - 2 * Theme.margin) * 1.05), ph - 2 * Theme.margin)
                                                    : Qt.rect(Theme.margin - 12, topH + 10, pw - 2 * (Theme.margin - 12), ph - topH - footH - coachH - 10)
            readonly property real colX: wide ? mirrorRect.x + mirrorRect.width + Theme.gap : Theme.margin
            readonly property real colW: wide ? pw - colX - Theme.margin : pw - 2 * Theme.margin

            TopBar {
                id: bar
                x: mp.wide ? mp.colX - Theme.margin - Theme.s3 : 0
                width: mp.wide ? mp.colW + 2 * Theme.margin : mp.pw
                height: mp.topH
                title: gallery.s("gallery.page.mirror")
                step: 1
                steps: 6
                Text {
                    text: "0:" + (42 - Math.floor(gallery.clock % 40)).toString().padStart(2, "0")
                    color: Theme.muted
                    font.family: Theme.fontFamily
                    font.weight: Theme.semibold
                    font.features: Theme.tabular
                    font.pixelSize: Theme.textMd
                }
            }

            MirrorView {
                id: mirror
                x: mp.mirrorRect.x
                y: mp.mirrorRect.y
                width: mp.mirrorRect.width
                height: mp.mirrorRect.height
                targetRect: gallery.personBox
                dimOutside: true
                placeholder: fakeCamera

                // Registered overlay: ghost + live skeleton drawn from image coordinates.
                Shape {
                    id: skel
                    anchors.fill: parent
                    preferredRendererType: Shape.CurveRenderer
                    function ov(p) {
                        const q = mirror.mapFromSource(p.x, p.y)
                        return Qt.point(q.x - mirror.contentRect.x, q.y - mirror.contentRect.y)
                    }
                    readonly property var j: gallery.joints
                    readonly property var g: gallery.ghostJoints
                    readonly property real k: mirror.pixelScale
                    // Ghost (violet, breathing): only the part still to do - the neck / head.
                    ShapePath {
                        strokeColor: Theme.alpha(Theme.violet, 0.55 + 0.2 * Math.sin(gallery.clock * Math.PI))
                        strokeWidth: 14
                        capStyle: ShapePath.RoundCap
                        fillColor: "transparent"
                        PathMultiline { paths: [[skel.ov(skel.g.neck), skel.ov(skel.g.head)]] }
                    }
                    ShapePath {
                        strokeColor: Theme.alpha(Theme.violet, 0.6)
                        strokeWidth: 8
                        fillColor: Theme.alpha(Theme.violet, 0.12)
                        PathAngleArc {
                            readonly property point c: skel.ov(skel.g.head)
                            centerX: c.x; centerY: c.y
                            radiusX: skel.g.hr * skel.k; radiusY: radiusX
                            startAngle: 0; sweepAngle: 360
                        }
                    }
                    // Live skeleton: matched segments aqua, the neck coloured by closeness.
                    ShapePath {
                        strokeColor: Theme.aqua
                        strokeWidth: 12
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        fillColor: "transparent"
                        PathMultiline {
                            paths: [
                                [skel.ov(skel.j.lw), skel.ov(skel.j.le), skel.ov(skel.j.ls), skel.ov(skel.j.rs), skel.ov(skel.j.re), skel.ov(skel.j.rw)],
                                [skel.ov(skel.j.ls), skel.ov(skel.j.lh), skel.ov(skel.j.rh), skel.ov(skel.j.rs)],
                                [skel.ov(skel.j.lh), skel.ov(skel.j.lk), skel.ov(skel.j.la)],
                                [skel.ov(skel.j.rh), skel.ov(skel.j.rk), skel.ov(skel.j.ra)]
                            ]
                        }
                    }
                    ShapePath {
                        strokeColor: Theme.scoreColor(gallery.tilt / 1.35)
                        strokeWidth: 16
                        capStyle: ShapePath.RoundCap
                        fillColor: "transparent"
                        PathMultiline { paths: [[skel.ov(skel.j.neck), skel.ov(skel.j.head)]] }
                    }
                }
                Repeater {
                    model: ["lw", "le", "ls", "rs", "re", "rw", "lh", "rh", "lk", "rk", "la", "ra", "neck", "head"]
                    Rectangle {
                        required property string modelData
                        readonly property point p: skel.ov(gallery.joints[modelData])
                        width: modelData === "head" ? 30 : 24
                        height: width
                        radius: width / 2
                        x: p.x - width / 2
                        y: p.y - height / 2
                        color: Theme.text
                        border.width: 5
                        border.color: modelData === "head" || modelData === "neck" ? Theme.scoreColor(gallery.tilt / 1.35) : Theme.aqua
                    }
                }
            }

            ScoreRing {
                id: score
                width: mp.wide ? 560 : 440
                height: width
                x: mp.wide ? mp.colX : mirror.x + mirror.width - width - Theme.s4
                y: mp.wide ? bar.y + bar.height + Theme.s4 : Math.max(mirror.y + Theme.s5, Theme.eyeTop)
                value: gallery.liveScore
                pulseAt: 0.9
            }
            HoldRing {
                visible: mp.wide
                width: 560
                height: 560
                x: mp.colX + mp.colW - width
                y: score.y
                totalSeconds: 10
                progress: (gallery.clock % 12) / 10
                secondsLeft: 10 * (1 - Math.min(1, (gallery.clock % 12) / 10))
            }

            CueBanner {
                id: cue
                width: mp.wide ? mp.colW : mirror.width - 2 * Theme.s5
                height: 176
                x: mp.wide ? mp.colX : mirror.x + Theme.s5
                y: mp.wide ? score.y + score.height + Theme.gap : mirror.y + mirror.height - height - Theme.s6
                readonly property var cues: [["gallery.cue.tilt", "left"], ["gallery.cue.shoulder", "down"], ["gallery.cue.hold", "ok"]]
                readonly property int which: Math.floor(gallery.clock / 3.2) % cues.length
                text: gallery.s(cues[which][0])
                direction: cues[which][1]
            }

            PhaseBar {
                id: phase
                x: mp.colX
                y: mp.wide ? cue.y + cue.height + Theme.s6 : mirror.y + mirror.height + Theme.s5
                width: mp.colW
                legs: [{ "kind": "move" }, { "kind": "hold" }, { "kind": "move" }]
                readonly property real t: (gallery.clock * 0.2) % 3
                current: Math.floor(t)
                phase: t - Math.floor(t)
                reps: 1
                repsTotal: 4
            }

            // Coach area (zone C): the mannequin lives here in the product; a placeholder figure in the gallery.
            Panel {
                id: coach
                x: mp.colX
                y: phase.y + phase.height + Theme.s4
                width: mp.colW
                height: mp.wide ? mp.ph - y - 300 : mp.coachH - phase.height - Theme.s5 - Theme.s4 - Theme.s3
                accent: Theme.violet
                accentStrength: 0.35

                Item {
                    anchors.fill: parent
                    Item {
                        id: figure
                        width: height * 0.62
                        height: parent.height
                        Shape {
                            id: coachShape
                            anchors.fill: parent
                            preferredRendererType: Shape.CurveRenderer
                            readonly property var c: gallery.personJoints(figure.width / 2, figure.height * 0.98, figure.height * 0.9, 0.5 + 0.5 * Math.sin(gallery.clock * 1.2))
                            ShapePath {
                                strokeColor: Theme.alpha(Theme.violet, 0.9)
                                strokeWidth: Math.max(8, figure.height * 0.05)
                                capStyle: ShapePath.RoundCap
                                joinStyle: ShapePath.RoundJoin
                                fillColor: "transparent"
                                PathMultiline {
                                    paths: [
                                        [coachShape.c.lw, coachShape.c.le, coachShape.c.ls, coachShape.c.rs, coachShape.c.re, coachShape.c.rw],
                                        [coachShape.c.neck, coachShape.c.pelvis],
                                        [coachShape.c.la, coachShape.c.lk, coachShape.c.lh, coachShape.c.rh, coachShape.c.rk, coachShape.c.ra],
                                        [coachShape.c.neck, coachShape.c.head]
                                    ]
                                }
                            }
                            ShapePath {
                                strokeColor: Theme.violet
                                strokeWidth: 8
                                fillColor: Theme.alpha(Theme.violet, 0.25)
                                PathAngleArc {
                                    centerX: coachShape.c.head.x; centerY: coachShape.c.head.y
                                    radiusX: coachShape.c.hr; radiusY: coachShape.c.hr; startAngle: 0; sweepAngle: 360
                                }
                            }
                        }
                    }
                    Column {
                        anchors.left: figure.right
                        anchors.leftMargin: Theme.s5
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Theme.s3
                        Text {
                            width: parent.width
                            text: gallery.s("gallery.ex.what")
                            color: Theme.text
                            font.family: Theme.fontFamily
                            font.weight: Theme.black
                            font.pixelSize: Theme.textMd
                            wrapMode: Text.WordWrap
                        }
                        Text {
                            width: parent.width
                            text: gallery.s("gallery.ex.how")
                            color: Theme.textSoft
                            font.family: Theme.fontFamily
                            font.weight: Theme.regular
                            font.pixelSize: Theme.textSm
                            wrapMode: Text.WordWrap
                            lineHeight: 1.1
                        }
                        PlayerBadge {
                            visible: coach.height >= 380
                            slot: 0
                            nickname: gallery.s("gallery.nick.1")
                            textSize: Theme.textSm
                        }
                    }
                }
            }

            // Plinth (zone D): brand, privacy, language. Never critical information.
            Item {
                id: plinth
                x: mp.colX
                width: mp.colW
                y: mp.wide ? coach.y + coach.height + Theme.s5 : mp.ph - mp.footH + Theme.s6
                height: mp.wide ? mp.ph - y - Theme.margin : mp.footH - Theme.s6 * 2
                Column {
                    anchors.horizontalCenter: parent.horizontalCenter
                    spacing: Theme.s4
                    Wordmark {
                        visible: mp.tower
                        anchors.horizontalCenter: parent.horizontalCenter
                        size: Theme.textMd
                        showTagline: false
                    }
                    Row {
                        anchors.horizontalCenter: parent.horizontalCenter
                        spacing: Theme.s2
                        Icon { size: 64; name: "camera"; color: Theme.muted; anchors.verticalCenter: parent.verticalCenter }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: gallery.s("gallery.privacy")
                            color: Theme.muted
                            font.family: Theme.fontFamily
                            font.pixelSize: Theme.textSm
                        }
                    }
                    PillButton {
                        anchors.horizontalCenter: parent.horizontalCenter
                        kind: "ghost"
                        accent: Theme.muted
                        icon: "language"
                        text: gallery.s("gallery.lang")
                        height: 116
                        visible: !mp.reflowShort
                    }
                }
            }
        }
    }

    // A stand-in camera picture in the mirrored image plane (sized to the whole 1920 x 1080 image).
    Component {
        id: fakeCamera
        Item {
            id: cam
            readonly property real k: width / gallery.imgW
            Rectangle {
                anchors.fill: parent
                gradient: Gradient {
                    GradientStop { position: 0.0; color: "#1B2430" }
                    GradientStop { position: 0.66; color: "#232D39" }
                    GradientStop { position: 0.661; color: "#2C333C" }
                    GradientStop { position: 1.0; color: "#181D23" }
                }
            }
            // Window light on the wall.
            Rectangle {
                x: cam.width * 0.70
                y: cam.height * 0.08
                width: cam.width * 0.22
                height: cam.height * 0.46
                radius: 8 * cam.k
                gradient: Gradient {
                    GradientStop { position: 0.0; color: "#3A4A5A" }
                    GradientStop { position: 1.0; color: "#26313D" }
                }
            }
            Rectangle {
                x: cam.width * 0.05
                y: cam.height * 0.16
                width: cam.width * 0.12
                height: cam.height * 0.5
                color: "#202935"
            }
            // A bystander farther back (dimmed by the MirrorView).
            Body {
                j: gallery.personJoints(gallery.imgW * 0.16, gallery.imgH * 0.84, gallery.imgH * 0.56, 0)
                k: cam.k
                shirt: "#4A3F52"
            }
            Body {
                j: gallery.joints
                k: cam.k
                shirt: "#3E5566"
            }
        }
    }

    // Stylised person for the fake camera picture: legs, tapered torso, sleeves and forearms, neck, head with hair.
    component Body: Shape {
        id: body
        property var j
        property real k: 1
        property color shirt: "#3E5566"
        property color skin: "#B39582"
        property color pants: "#2A3440"
        property color hair: "#1A1C22"
        anchors.fill: parent
        preferredRendererType: Shape.CurveRenderer
        function pt(p) { return Qt.point(p.x * k, p.y * k) }
        function off(p, dx, dy) { return Qt.point((p.x + dx * hp) * k, (p.y + dy * hp) * k) }
        readonly property real hp: j ? j.hr / 0.068 : 100
        readonly property real u: hp * k
        // Legs and shoes.
        ShapePath {
            strokeColor: body.pants
            strokeWidth: 0.082 * body.u
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            fillColor: "transparent"
            PathMultiline { paths: [[body.pt(body.j.lh), body.pt(body.j.lk), body.pt(body.j.la)], [body.pt(body.j.rh), body.pt(body.j.rk), body.pt(body.j.ra)]] }
        }
        ShapePath {
            strokeColor: "#15181D"
            strokeWidth: 0.05 * body.u
            capStyle: ShapePath.RoundCap
            fillColor: "transparent"
            PathMultiline { paths: [[body.off(body.j.la, -0.005, 0.02), body.off(body.j.la, 0.03, 0.025)], [body.off(body.j.ra, 0.005, 0.02), body.off(body.j.ra, -0.03, 0.025)]] }
        }
        // Torso: tapered from the shoulders to the hips.
        ShapePath {
            strokeColor: body.shirt
            strokeWidth: 0.05 * body.u
            joinStyle: ShapePath.RoundJoin
            fillGradient: LinearGradient {
                x1: body.j.neck.x * body.k; y1: body.j.neck.y * body.k; x2: body.j.pelvis.x * body.k; y2: body.j.pelvis.y * body.k
                GradientStop { position: 0.0; color: Qt.lighter(body.shirt, 1.18) }
                GradientStop { position: 1.0; color: body.shirt }
            }
            PathPolyline {
                path: [body.off(body.j.ls, 0.0, 0.01), body.off(body.j.rs, 0.0, 0.01), body.off(body.j.rh, -0.02, 0.03),
                       body.off(body.j.lh, 0.02, 0.03), body.off(body.j.ls, 0.0, 0.01)]
            }
        }
        // Sleeves and forearms.
        ShapePath {
            strokeColor: body.shirt
            strokeWidth: 0.062 * body.u
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            fillColor: "transparent"
            PathMultiline { paths: [[body.pt(body.j.ls), body.pt(body.j.le)], [body.pt(body.j.rs), body.pt(body.j.re)]] }
        }
        ShapePath {
            strokeColor: body.skin
            strokeWidth: 0.044 * body.u
            capStyle: ShapePath.RoundCap
            fillColor: "transparent"
            PathMultiline { paths: [[body.pt(body.j.le), body.pt(body.j.lw)], [body.pt(body.j.re), body.pt(body.j.rw)]] }
        }
        // Neck.
        ShapePath {
            strokeColor: Qt.darker(body.skin, 1.12)
            strokeWidth: 0.048 * body.u
            capStyle: ShapePath.RoundCap
            fillColor: "transparent"
            PathMultiline { paths: [[body.off(body.j.neck, 0, 0.02), body.pt(Qt.point((body.j.neck.x + body.j.head.x) / 2, (body.j.neck.y + body.j.head.y) / 2))]] }
        }
        // Head and hair.
        ShapePath {
            strokeColor: "transparent"
            fillColor: body.skin
            PathAngleArc {
                centerX: body.j.head.x * body.k; centerY: body.j.head.y * body.k
                radiusX: body.j.hr * body.k * 0.86; radiusY: body.j.hr * body.k * 1.08
                startAngle: 0; sweepAngle: 360
            }
        }
        ShapePath {
            strokeColor: "transparent"
            fillColor: body.hair
            PathAngleArc {
                centerX: body.j.head.x * body.k; centerY: (body.j.head.y - 0.012 * body.hp) * body.k
                radiusX: body.j.hr * body.k * 0.92; radiusY: body.j.hr * body.k * 1.02
                startAngle: 180; sweepAngle: 180
            }
        }
    }

    // ================================================================================================== TYPE
    Component {
        id: typePage
        Item {
            id: tp
            readonly property bool wide: canvas.aspectClass === "landscape" && canvas.reflowed

            TopBar {
                id: bar
                width: tp.wide ? 1337 : parent.width
                height: tp.wide ? 360 : Theme.zoneA
                title: gallery.s("gallery.page.type")
                step: 3
                steps: 4
            }

            Flow {
                x: Theme.margin
                y: bar.height
                width: parent.width - 2 * Theme.margin
                height: parent.height - y - Theme.s4
                flow: Flow.TopToBottom
                spacing: Theme.s6

                // Korean and English at every level.
                Column {
                    width: 1217
                    spacing: Theme.s3
                    Repeater {
                        model: [["xl", "gallery.type.short"], ["lg", "gallery.type.headline"], ["md", "gallery.type.body"], ["sm", "gallery.type.label"]]
                        Column {
                            required property var modelData
                            width: 1217
                            spacing: 0
                            ThemedText {
                                width: parent.width
                                level: modelData[0]
                                text: gallery.sampleIn("ko", modelData[1])
                                elide: Text.ElideRight
                            }
                            ThemedText {
                                width: parent.width
                                level: modelData[0]
                                text: gallery.sampleIn("en", modelData[1])
                                color: Theme.textSoft
                                elide: Text.ElideRight
                            }
                        }
                    }
                }

                // Numerals and the score colour ramp.
                Item {
                    width: 1217
                    height: 420
                    ThemedText {
                        id: big
                        level: "numeral"
                        tabular: true
                        text: Math.round(gallery.liveScore * 100)
                        color: Theme.scoreColor(gallery.liveScore)
                    }
                    ThemedText {
                        anchors.left: big.right
                        anchors.top: big.top
                        anchors.topMargin: 60
                        level: "lg"
                        text: "%"
                        color: Theme.muted
                    }
                    Row {
                        anchors.right: parent.right
                        anchors.verticalCenter: big.verticalCenter
                        spacing: 6
                        Repeater {
                            model: 11
                            Rectangle {
                                required property int index
                                width: 52
                                height: 220
                                radius: 14
                                color: Theme.scoreColor(index / 10)
                            }
                        }
                    }
                }

                // Palette.
                Grid {
                    width: 1217
                    columns: 5
                    columnSpacing: Theme.s5
                    rowSpacing: Theme.s4
                    Repeater {
                        model: [Theme.ink, Theme.panel, Theme.line, Theme.text, Theme.muted, Theme.aqua, Theme.coral, Theme.amber, Theme.violet, Theme.danger]
                        Column {
                            required property var modelData
                            spacing: Theme.s1
                            Rectangle {
                                width: 196
                                height: 140
                                radius: 32
                                color: modelData
                                border.width: Theme.hairline
                                border.color: Theme.alpha(Theme.text, 0.12)
                            }
                            ThemedText {
                                level: "xs"
                                text: String(modelData).toUpperCase()
                                color: Theme.muted
                            }
                        }
                    }
                }

                // Icons.
                Grid {
                    id: iconGrid
                    width: 1217
                    columns: 7
                    columnSpacing: Theme.s4
                    rowSpacing: Theme.s4
                    readonly property var names: ["hand_raised", "arrow", "turn", "step_back", "step_forward", "eye_off", "star",
                                                  "check", "language", "exit", "camera", "person", "persons", "game"]
                    Repeater {
                        model: iconGrid.names
                        Rectangle {
                            required property string modelData
                            required property int index
                            width: 140
                            height: 140
                            radius: 36
                            color: Theme.alpha(Theme.line, 0.6)
                            Icon {
                                anchors.centerIn: parent
                                size: 96
                                name: modelData
                                color: [Theme.text, Theme.aqua, Theme.amber, Theme.violet, Theme.coral][index % 5]
                            }
                        }
                    }
                }
            }
        }
    }
}
