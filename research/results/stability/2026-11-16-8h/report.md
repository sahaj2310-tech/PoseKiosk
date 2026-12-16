# 8-hour soak: full kiosk stack, 2026-11-16 11:47 to 19:52 (main a3c57bb + uncommitted fixes)

(The harness refused to write report.md; this is the report text. Save it as research/results/stability/2026-11-16-8h/report.md.)

## Verdict
**Ready for 24/7, on condition that the 04:00 nightly restart runs every night.** In 8.1 h nothing stopped or disturbed the kiosk. But two slow leaks grow without limit, and the nightly restart is the only thing that caps them. This run never reached 04:00, so the nightly restart itself is unproven. Run one overnight soak across 04:00 before handover.

- **No unplanned restarts, crashes or hangs.**
  - The only failures were the 2 injected kills, and both recovered by themselves: app in 5.2 s, engine in 8.4 s.
  - 213 phases in 26 full visitor cycles, 0 failed.
  - No Application Error, Application Hang or new WER events from the kiosk.
- **Performance stayed flat from hour to hour.**
  - Engine 30.0 fps every hour; lowest 30-s window 29.95.
  - **KPI latency (frame arrival â†’ frame swap, the new measure):** p50 22 / p95 30 / p99 36 ms over 781,140 frames. p99 was 36 ms in every hour.
  - NPU active the whole time: 0 watchdog timeouts, 0 losses.
- **App memory slows down but does not stop growing.**
  - Growth per hour of the long lifetime: +95 MB/h in hour 0, +20-31 MB/h in hours 1-2, then +9 to +16 MB/h from hour 3.
  - The growth flattens after about 1.5-2 h, at about 745 MB. After that about 4 MB per cycle is left over.
  - That projects to about 1.1 GB after 24 h, under the 1500 MB safety net.
- **New defect: app handle leak.**
  - Handles were flat at 883-914 for 5.6 h. From 18:17 (app uptime about 20,400 s) they rose by about 510/h, to 1342 at the stop.
  - The growth is Event and WaitCompletionPacket handles rising together: thread-pool waits that are never released.
  - Cause unknown. Harmless within a day: the system-wide handle count stayed flat, and the nightly restart resets it.
- **Engine memory grows in a straight line, about +27 MB/h (7-9 MB per cycle), with no sign of levelling off.**
  - It also grew about 24 MB/h when idle on the camera, so the visitor phases are not the cause.
  - The engine has no memory safety net; it would reach about 1.5 GB at 24 h.
- **The empty-room camera check was only partly valid: someone was in the room for part of it.**
  - 30.8 min of a static, dark scene: 0 tracks started, 0 mode switches.
  - Two bursts (19:09-19:14 and 19:30-19:39): 65 attract/approach/join switches, never a session.
  - In the second burst someone used this PC's keyboard or mouse (19:31:50-19:32:00), and the scene brightness changed.

## Restarts, crashes, faults

| supervisor | process | starts | crashes | hangs | why |
|---|---|---|---|---|---|
| #1 (replay, 7.33 h) | app | 3 | 1 | 0 | first start; restart after my kill (12:12:17); restart that follows the engine restart (12:37:19) |
| #1 | engine | 2 | 1 | 0 | first start; restart after my kill (12:37:17) |
| #2 (camera, 0.75 h) | app, engine | 1 each | 0 | 0 | first start after the switch |

- 0 access violations, 0 exit code 11, 0 maintenance entries.
- Both back-offs reset after 300 healthy seconds.
- log_errors.txt holds only the kills. "supervisor.crash.log grew" is just the new supervisor's start marker.
- Only app warning in 8 h: "engine connection lost; reconnecting" at the engine kill. 0 Qt warnings, 0 failed replies.
- Kiosk DB: 161 sessions, 240 attempts, 26 surveys, 1164 events, 5787 performance rows.

| fault | outcome |
|---|---|
| Kill app, 12:12:16.49 | Supervisor noticed in 0.24 s; new process at +1.28 s; connected at +1.93 s; walk resumed at +5.2 s. Engine unaffected. |
| Kill engine, 12:37:16.50 (while on the NPU) | App saw the link loss in 0.07 s, supervisor in 0.29 s. App exited with code 0 on request. New engine at +1.36 s; NPU frames at +5.2 s; new app at +2.68 s, connected at +3.41 s; walk resumed at +8.4 s. Logged "outside every NPU call (788,526 calls made)", so not counted as an NPU loss. |
| Orderly stop, 19:07:16 (segment switch) | `python -m posekiosk.supervisor --stop`: rc 0 in 2.04 s. App and engine both exited with code 0; nothing left over. |
| Kill supervisor, 19:52:16 | All 7 processes gone within 0.02 s; no orphans. |

## Memory per hour
Private MB of each main process: mean / last value in each clock hour from 11:47:46. App handles are the maximum, summed over its 3 processes.

| hour | from | supervisor | engine | app | app handles |
|---|---|---|---|---|---|
| 0 | 11:47 | 19.2 / 19.4 | 835.8 / 817.1 (#1 killed, #2 from 12:37) | 678.3 / 694.2 (#1 and #2 ended; #3 from 12:37) | 932 |
| 1 | 12:47 | 20.1 / 20.4 | 826.5 / 837.9 | 732.8 / 747.6 | 902 |
| 2 | 13:47 | 20.4 / 20.4 | 851.2 / 865.0 | 764.5 / 773.2 | 902 |
| 3 | 14:47 | 20.4 / 20.4 | 879.1 / 894.7 | 791.2 / 810.0 | 904 |
| 4 | 15:47 | 20.4 / 20.4 | 907.0 / 917.9 | 809.0 / 819.5 | 904 |
| 5 | 16:47 | 20.4 / 20.4 | 934.3 / 947.4 | 822.4 / 828.5 | 906 |
| 6 | 17:47 | 20.4 / 20.4 | 961.6 / 975.6 | 836.9 / 827.5 | **1164** |
| 7 | 18:47 | 19.3 / 18.7 | 867.3 / 821.8 (#2 reached 988 at 19:07; then the camera engine) | 626.2 / 521.9 (#3 reached 871 at 19:07; then the camera app) | **1342** |
| 8 | 19:47 | 18.7 / 18.7 | 820.4 / 817.9 | 522.1 / 522.2 | 708 |

**Per-hour slopes of the long lifetimes (6.49 h each):**
- **Engine #2**, 810 â†’ 988 MB: +18.8, 26.8, 26.3, 27.2, 28.5, 28.3, 33.6 MB/h.
- **App #3**, 596 â†’ 871 MB (peak 918 during course_full): +95, 20, 31, 11, 9, 12, 16 MB/h.
- Supervisor: flat, 19-20 MB, 223 handles.

**Where the app levels off.** App #3 at each cycle start: 701, 729, 743, 747, 755, 761, 765, 773, 783, 790, 797, 801, 804, 805, 811, 815, 817, 822, 832, 830, 833, 840, 846 MB.
- Per-cycle change: +27.5 and +13.8 at first, then +4 to +10.
- Over the last 11 cycles: mean +4.1 MB (range âˆ’1.1 to +9.3).
- The bend comes at about 1.5-2 h and 745 MB. After it about 15 MB/h remains, and it does not fade within 6.5 h.

**Engine:** +7 to +9.7 MB in every cycle, with no bend. Hour 0 matched the earlier 2-h run (15-19 MB/h); after that it ran at 26-34 MB/h.

**Handles and other resources:**
- App handles: flat until 18:17, then +510/h, and the rise continued during idle attract as well.
- A 90-s sample at 19:01 of the app interpreter: Event +14, WaitCompletionPacket +13, IoCompletion +1; every other type unchanged. Nothing in the app log or the Windows logs at 18:17.
- Flat throughout:
  - app: threads 27-40, GDI 16, USER 37-44, GPU shared 155-207 MB;
  - engine: handles 924-945 on replay and 1180-1189 on camera, threads 62-74, GPU shared 231-297 MB.
- Machine: available memory 3.5-6.2 GB; commit 15.0-17.3 GB (+33 MB/h); system handles flat.

## Speed and latency

| measure | replay (7.3 h) | camera (0.75 h) |
|---|---|---|
| engine fps | 30.0 (lowest window 29.95); DB average 30.01, lowest 29.72 | 29.99 (lowest window 29.95) |
| **KPI arrival â†’ swap, p50 / p95 / p99 / p99.9** | **22 / 30 / 36 / 46 ms**; max 194 ms; 0.0036 % at or above 100 ms | **22 / 30 / 34 / 42 ms**; max 63 ms |
| hand-over (earlier measure) | 18 / 26 / 30 / 36 ms | 18 / 24 / 30 / 36 ms |
| capture â†’ engine, p50 / p95 / p99 | 11.5 / 19.5 / 22.5 ms | 12.5 / 18.5 / 21.5 ms |
| capture â†’ GUI, p50 / p95 / p99 | 17.5 / 25.5 / 29.5 ms | 16.5 / 24.5 / 28.5 ms |
| engine stages: total / landmarks / detect | 11.4 / 9.1 / 9.5 ms | 12.2 / 6.1 / 9.0 ms |
| worst GUI-thread timer delay | 132 ms | 28 ms |

- KPI values are upper edges of 2-ms bins, so conservative. Start-up frames are excluded (2 per engine start).
- KPI per hour: p50 22-24, p95 30-32, p99 36 ms in each of hours 0-7.
- KPI by mode (p50/p95/p99, ms): attract 22/30/34, menu 22/34/44, play 24/34/40, idle 22/34/46, calibrate 22/28/34, studio 24/36/46 (studio p99.9 92).
- The swap adds about 4 ms at p50 and 6 ms at p99 compared with the hand-over measure.
- Link: 870,573 frames, 448 merged, 0 stalls, 1 disconnect (the engine kill).
- 106 frame gaps of 1 s or more, all on static admin/studio screens.
- CPU: engine 35 % of a core, app 50 %, supervisor 0.3 %; other software 9.4 %.

## NPU
- Engine minute reports: 482 of 482 "active". Driver windows: NPU/NPU in all 968.
- Load: 66 inferences/s on replay, 85-100/s on the camera.
- Wait: p50 2.82 / p99 5.21 ms; worst minute p99 6.1 ms; 0 watchdog timeouts.
- The engine kill was not counted as a loss; npu_state.json ends with losses [].
- Models loaded from the cache at every start.

## Real camera, empty room (19:07:23-19:52:16)
Setup: `stability_app.py --observe`, which drives nothing and logs every mode change and people-count change. Two new image-free probes ran alongside:
- `input_idle.py`: seconds since the last keyboard/mouse input on this PC;
- `luma_probe.py`: mean brightness of the newest frame; the frame is dropped at once.

| stretch | tracker | kiosk | brightness (mean Y / share of dark pixels) |
|---|---|---|---|
| 19:07:28-19:09:25 | 0 tracks | attract | (probe not yet running) |
| **19:09:25-19:14:25** | 100 tracks started, 27 confirmed, 32 dropped | **22 switches**, 0 players | changing at its end (33.6-35.9) |
| 19:14:25-19:30:25 (16.0 min) | **0 tracks** | 0 switches | **35.9, constant** / 0.49 |
| **19:30:25-19:39:26** | 130 tracks started, 28 confirmed | **43 switches**, 0 players | **changing, 18.9-38.4; keyboard/mouse input at 19:31:50-19:32:00** |
| 19:39:26-19:52:16 (12.8 min) | **0 tracks** | 0 switches | **38.4, constant** / 0.43 |

- **Second burst:** a person was in the room (input on the kiosk PC, brightness changing).
- **First burst:** probably the same. Tracks were 1.1-6.7 m away, sometimes two at once, and brightness was still settling as the burst ended.
- I cannot separate a person from a phantom in those 14 minutes.
- **Phantom result:** 30.8 minutes of static, dark scene (mean brightness 36-38 of 255; 43-49 % of pixels below 32): 0 tracks, 0 mode switches.
- perf_sample: 61 of 535 windows with people above 0 (all inside the two bursts), 0 windows with anyone engaged.

## Windows events
- System log: no Kernel-Power, WHEA, display-driver or resource-exhaustion events, and no errors.
- Application log: 0 Application Error, 0 Application Hang.
- WER: 34 "LiveKernelEvent 141" reports (a GPU engine timeout that Windows recovered), in two bursts of 17 at 13:23:44 and 17:23:12. Every one names an older WATCHDOG dump from 2026-11-14 17:38 to 2026-11-15 18:08. Report status 2049 means queued: WER re-sends its queue every 4 h.
- None of them is from this run, and there was no fps or latency spike at those times.

## Setup
- Tools: `research/bench/stability` (`launch.py`, `monitor.py`, `stability_app.py`, `analyze.py`) plus the new `orchestrate.py`, `analyze_soak.py`, `input_idle.py`, `luma_probe.py`, `handle_types.py` and `stability_app.py --observe`.
- Fresh data folder `var\stability3` (test PIN, master volume 0); `--no-maintenance-screen`.
- **Replay segment, 11:47:16-19:07:16:**
  - engine on `two_people.npy` at 30 fps (NPU detection and landmarks, GPU crops, GPU standby);
  - app driver at 1337x3840, input-transparent, on the 144 Hz desktop monitor; the product's own heartbeat;
  - cycle: visitor, duel, wall, studio, quiz, wall2, admin (8 pages, calibration every other cycle), full course; idle 45/120/75 s; language switch every 5th phase.
- **Faults:** app killed at +25 min, engine at +50 min, orderly stop at +440 min, supervisor killed at +485 min.
- **Camera segment, 19:07:23-19:52:16:** a new supervisor on the same data folder; e-CAM83 NV12 1920x1080 at 30 fps; app with `--observe`.
- **Monitoring:**
  - CSV every 30 s, flushed and fsynced: 970 rows, 0 monitor errors, at most 0.01 s late, no gap over 30 s, no clock steps;
  - 968 driver windows;
  - 27 PDH utilisation glitches dropped.
- A 9-minute dry run in the scratchpad tested every orchestrator step beforehand.

## Numbers
8.07 h monitored. 26 cycles, 213 phases, 0 failed. Restarts only from the injected faults; recovery 5.2 s (app) and 8.4 s (engine). Engine 30.0 fps. KPI arrival â†’ swap p50/p95/p99 22/30/36 ms (camera 22/30/34). NPU 0 timeouts, 0 losses. App memory +9-16 MB/h after hour 3; engine +27 MB/h, linear. App handles +510/h from 5.7 h of uptime. Empty room: 30.8 clean minutes in the dark.

## Numbers

8.07 h monitored (970 CSV rows every 30 s, 0 monitor errors, at most 0.01 s late); 7.33 h replay + 0.75 h real camera. 26 cycles, 213 phases, 0 failed. Restarts only from the injected faults: app back in 5.2 s, engine in 8.4 s (not an NPU loss); orderly stop rc 0 in 2.04 s; supervisor kill left no orphans within 0.02 s. 0 hangs, 0 access violations, 0 Application Error/Hang events; the 34 WER LiveKernelEvent 141 reports are all re-sends of 2026-11-14/15 dumps. Engine 30.0 fps every hour (lowest window 29.95). KPI arrival â†’ frame swap p50/p95/p99/p99.9 = 22/30/36/46 ms over 781,140 frames (p99 36 ms every hour; max 194 ms); camera 22/30/34 ms (max 63 ms). Hand-over (earlier measure) 18/26/30 ms. Capture â†’ engine p99 22.5 ms; capture â†’ GUI p99 29.5 ms. NPU active 482/482 min; wait p50 2.82 / p99 5.21 ms; 0 timeouts; 0 losses. App #3 (6.49 h): 596 â†’ 871 MB; +95, 20, 31, 11, 9, 12, 16 MB/h by hour of life; bend at about 745 MB after 1.5-2 h; then about +4.1 MB per cycle. Engine #2 (6.49 h): 810 â†’ 988 MB, +27 MB/h linear. Supervisor 19-20 MB, flat. App handles flat at 883-914, then +510/h from 18:17 (Event + WaitCompletionPacket). Camera: 30.8 min of static dark scene (mean brightness 36-38/255) with 0 tracks and 0 mode switches; 14 min with a person present: 65 mode switches, 0 sessions.

## Open items

- Save the report text from the summary field as research/results/stability/2026-11-16-8h/report.md; the harness refused the write.
- Run one overnight soak across 04:00 to prove the nightly restart. With these leaks it is the only cap on app handles and engine memory, and this run never crossed 04:00.
- Find the app handle leak. From about 5.7 h of app uptime (18:17), handles rose by about 510/h: Event and WaitCompletionPacket handles, never released. Run handle_types.py <app pid> 600 every hour in the next long run. Look first at whatever creates Windows thread-pool waits in the app (this is a guess, not a finding): Qt Multimedia QSoundEffect/WASAPI, QTextToSpeech, overlapped pipe I/O on the engine link.
- Engine memory grows about +27 MB/h in a straight line (7-9 MB per cycle, and also when idle on the camera); this rate is higher than the 2-h run's 15-17 MB/h. Profile the engine's memory, or give it a safety net like the app's app.restart_private_mb. At this rate it is about 1.5 GB at 24 h, and about 2.2 GB if one nightly restart is skipped.
- App memory: +9 to +16 MB/h from hour 3, about +4 MB per cycle after the bend at about 745 MB; it slows but does not stop. That projects to about 1.1 GB at 24 h, under the 1500 MB safety net. Recheck in the overnight run.
- Repeat the empty-room camera check with the room confirmed empty, once with the lights on and once off. Someone was in the room for 14 of the 45 minutes (keyboard/mouse input at 19:31:50, scene brightness changing). Only 30.8 minutes of static, dark scene are clean: 0 tracks, 0 mode switches. Run input_idle.py and luma_probe.py alongside.
- Not exercised: the GPU-only path; a kill landing inside an NPU call; the one-retry path for an NPU timeout; exit code 11; the 60 Hz 1337x3840 bar panel (this run used the 144 Hz desktop monitor and an off-screen window).
- WER re-sends 17 queued LiveKernelEvent 141 reports (GPU watchdog dumps from 2026-11-14/15) every 4 h. They are not from this run, but they show many GPU engine timeouts on those days. Worth knowing before handover; consider clearing the WER queue after triage.
- var\stability3 is still on disk (database, logs, OpenVINO cache, npu_state.json with 0 losses). Delete it before reusing the name.
- Lead to commit: the new bench tools (orchestrate.py, analyze_soak.py, input_idle.py, luma_probe.py, handle_types.py), the --observe option in stability_app.py, and research/results/stability/2026-11-16-8h/.
