"""Pose Studio: restoring a kept older version and "import from a photo" (posekiosk.app.studio.controller, .library,
.photo), with a fake Kiosk that answers like the engine and the user library in a temp folder.

* versions: listed newest first with their dates and a preview pose; a restore after confirmation is a new save (the
  version in use goes to the history too), the engine is told to reload and the restored exercise opens;
* photos: only the allowed folders are offered and read; a photo is decoded with Qt to RGB at most 1920 pixels long,
  sent once as the array ``image`` of ``pose_from_image`` and never written anywhere; the answer becomes a new key pose
  with its quality and warnings; nobody in the photo, an engine that cannot take it and a refused folder are told."""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pytest

from tests.app import qt_app, spin
from tests.app.studio import drain_workers

pytest.importorskip("PySide6")

from PySide6.QtCore import Property, QObject, Signal  # noqa: E402

from posekiosk.app.studio import library, photo  # noqa: E402
from posekiosk.kinematics.anatomy import pose_from_spec, spec_from_pose  # noqa: E402


class _Player(QObject):
    present = True


class FakeKiosk(QObject):
    commandReplied = Signal(int, bool, "QVariant")
    eventRaised = Signal(str, int, "QVariant")
    modeChanged = Signal()

    def __init__(self, arrays_ok: bool = True) -> None:
        super().__init__()
        self._mode = "studio"
        self.engineConnected = True
        self.player0 = _Player()
        self.people: list[dict[str, Any]] = []
        self.sent: list[tuple[int, str, dict[str, Any], dict[str, Any] | None]] = []
        self.arrays_ok = arrays_ok
        self._next = 1

    def _get_mode(self) -> str:
        return self._mode

    mode = Property(str, _get_mode, notify=modeChanged)

    def go(self, mode: str) -> None:
        self._mode = mode
        self.modeChanged.emit()

    def command(self, name: str, args: dict[str, Any]) -> int:
        self._next += 1
        self.sent.append((self._next, name, dict(args), None))
        return self._next

    def command_arrays(self, name: str, args: dict[str, Any], arrays: dict[str, np.ndarray]) -> int:
        if not self.arrays_ok:
            return -1
        self._next += 1
        self.sent.append((self._next, name, dict(args), dict(arrays)))
        return self._next

    def last(self, name: str) -> tuple[int, dict[str, Any], dict[str, Any] | None]:
        for i, n, a, arr in reversed(self.sent):
            if n == name:
                return i, a, arr
        raise AssertionError(f"no {name!r}: {[n for _, n, _, _ in self.sent]}")


class Ctx:
    def __init__(self, kiosk: FakeKiosk) -> None:
        self.kiosk, self.i18n, self.audio, self.app = kiosk, None, None, None


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    qt_app()
    from posekiosk.app.studio.controller import StudioController
    from posekiosk.posekit import io as pio

    user = tmp_path / "library"
    user.mkdir()
    monkeypatch.setattr(pio, "user_library_dir", lambda: user)
    pictures = tmp_path / "Pictures"
    (pictures / "trip").mkdir(parents=True)
    monkeypatch.setenv("POSEKIOSK_PHOTO_DIRS", str(pictures))
    kiosk = FakeKiosk()
    ctrl = StudioController(Ctx(kiosk))
    toasts: list[str] = []
    ctrl.toast.connect(lambda key, kind: toasts.append(key))
    yield ctrl, kiosk, user, pictures, toasts
    ctrl.shutdown()
    drain_workers()  # the controller is released here, on the GUI thread (not by a finishing job's thread)


def _save_versions(ctrl, user, names: list[str]) -> str:
    """Save the same exercise several times (each save keeps the one before in the history)."""
    assert ctrl.openExercise("standing_side_bend")
    for name in names:
        ctrl.setName("en", name)
        assert ctrl.save()
        assert spin(5.0, lambda: not ctrl.saving)
        time.sleep(0.002)  # distinct history stamps
    return ctrl.exerciseId


def test_versions_are_listed_and_a_restore_is_a_new_save(studio):
    ctrl, kiosk, user, _pictures, toasts = studio
    assert ctrl.openExercise("standing_side_bend") and ctrl.historyCount == 0  # built-in: nothing to go back to
    ex_id = _save_versions(ctrl, user, ["First", "Second", "Third"])
    assert spin(5.0, lambda: ctrl.historyCount == 2)  # the header's "earlier versions" button shows
    ctrl.listVersions("")
    assert ctrl.versionsFor == ex_id
    assert spin(5.0, lambda: not ctrl.versionsLoading)
    rows = ctrl.versions
    # the built-in file was opened and saved three times: the user's first and second saves are kept
    assert [r["name"]["en"] for r in rows] == ["Second", "First"]
    assert all(r["ok"] and r["keyframes"] >= 2 and len(r["thumb"]) == 96 for r in rows)
    assert all(len(r["saved"]) == 19 for r in rows)  # saves within one minute show their seconds too
    older = rows[-1]
    ctrl.restoreVersion(ex_id, older["version"])
    assert spin(5.0, lambda: "studio.versions.restored" in toasts)
    assert any(n == "reload_library" for _, n, _, _ in kiosk.sent)
    assert ctrl.hasDocument and ctrl.nameEn == "First" and not ctrl.dirty
    current = library.find(ex_id)[0]
    assert current.name["en"] == "First"
    assert spin(5.0, lambda: not ctrl.versionsLoading and ctrl.versions and ctrl.versions[0]["name"]["en"] == "Third")
    names = [r["name"]["en"] for r in ctrl.versions]
    assert names[:2] == ["Third", "Second"]  # what was current is kept: the restore can be undone the same way
    assert spin(5.0, lambda: ctrl.historyCount == 3)


def test_a_broken_restore_is_reported(studio):
    ctrl, _kiosk, user, _pictures, toasts = studio
    ex_id = _save_versions(ctrl, user, ["Only"])
    ctrl.restoreVersion(ex_id, "20000101T000000000000Z")
    assert spin(5.0, lambda: "studio.versions.restore_failed" in toasts)
    assert not ctrl.restoring


def _write_photo(path, w: int = 2400, h: int = 3000) -> None:
    from PySide6.QtGui import QColor, QImage, QPainter

    img = QImage(w, h, QImage.Format.Format_RGB32)
    img.fill(QColor(30, 60, 90))
    p = QPainter(img)
    p.fillRect(w // 3, h // 6, w // 3, h * 2 // 3, QColor(220, 180, 150))
    p.end()
    assert img.save(str(path))


def test_photos_are_offered_only_from_the_allowed_folders(studio, tmp_path):
    ctrl, _kiosk, _user, pictures, _toasts = studio
    _write_photo(pictures / "pose.jpg", 400, 500)
    _write_photo(pictures / "trip" / "beach.png", 300, 300)
    (pictures / "notes.txt").write_text("not a photo", encoding="utf-8")
    outside = tmp_path / "elsewhere.jpg"
    _write_photo(outside, 100, 100)
    assert [f["key"] for f in ctrl.photoFolders] == ["folder1"]
    ctrl.browsePhotos("")
    assert spin(5.0, lambda: ctrl.photoState == "" and len(ctrl.photoFiles) == 2)
    assert {f["name"] for f in ctrl.photoFiles} == {"pose.jpg", "beach.png"}
    assert photo.allowed(pictures / "pose.jpg") and not photo.allowed(outside)
    assert not photo.allowed(pictures / "notes.txt") and not photo.allowed(pictures / "missing.jpg")


def test_import_from_a_photo_adds_a_key_pose(studio):
    ctrl, kiosk, _user, pictures, toasts = studio
    assert ctrl.openExercise("standing_side_bend")
    beats = ctrl.beatCount
    _write_photo(pictures / "big.png")  # 2400 x 3000: scaled down to 1536 x 1920 (PNG: exact colours)
    before = set(os.listdir(pictures))
    ctrl.setPhotoMirror(True)
    ctrl.importPhoto((pictures / "big.png").as_uri())
    assert ctrl.photoState == "reading"
    assert spin(5.0, lambda: any(n == "pose_from_image" for _, n, _, _ in kiosk.sent))
    rid, args, arrays = kiosk.last("pose_from_image")
    image = arrays["image"]
    assert args == {"mirror": True} and image.dtype == np.uint8 and image.shape == (1920, 1536, 3)
    assert image[960, 768].tolist() == [220, 180, 150] and image[10, 10].tolist() == [30, 60, 90]  # RGB order
    spec = {"l_shoulder": {"abduction": 150}, "r_shoulder": {"abduction": 150}}
    kiosk.commandReplied.emit(rid, True, {"pose": spec, "residual": 0.05, "quality": 0.62, "people": 2, "ms": 90,
                                          "box": [1, 2, 3, 4],
                                          "warnings": [{"code": "several_people", "ko": "여러 명", "en": "Several"}]})
    # a preview first: nothing is added until the author uses the pose
    assert ctrl.photoState == "done" and ctrl.beatCount == beats and not ctrl.dirty
    res = ctrl.photoResult
    assert res["qualityKey"] == "ok" and res["people"] == 2 and res["warnings"][0]["code"] == "several_people"
    # the sheet shows the photo beside the pose found in it, and says what happened (no toast over the sheet)
    assert res["pose"] == spec and res["url"] == (pictures / "big.png").resolve().as_uri()
    assert ctrl.photoMessage == "studio.photo.done_ok" and not any(k.startswith("studio.photo.") for k in toasts)
    assert set(os.listdir(pictures)) == before  # nothing written next to the photo, nothing kept
    assert ctrl.usePhoto() and ctrl.beatCount == beats + 1
    added = ctrl.document().pose()
    assert np.allclose(np.abs(np.sum(added.quat * pose_from_spec(spec).quat, axis=-1)), 1.0, atol=1e-5)
    assert ctrl.photoState == "" and ctrl.photoResult == {} and ctrl.photoMessage == ""
    assert not ctrl.usePhoto() and ctrl.beatCount == beats + 1  # used once only
    assert ctrl.undo() is None and ctrl.beatCount == beats  # one undo step


def _answer(ctrl, kiosk, pictures, name: str, spec: dict) -> None:
    """Import photo `name` and let the fake engine answer with pose `spec`."""
    ctrl.importPhoto(str(pictures / name))
    assert spin(5.0, lambda: ctrl.photoState == "reading" and any(n == "pose_from_image" for _, n, _, _ in kiosk.sent)
                and kiosk.last("pose_from_image")[0] not in _answer.seen)
    rid, _args, _arrays = kiosk.last("pose_from_image")
    _answer.seen.add(rid)
    kiosk.commandReplied.emit(rid, True, {"pose": spec, "residual": 0.05, "quality": 0.8, "people": 1})
    assert ctrl.photoState == "done"


_answer.seen = set()


def test_a_photo_pose_is_added_only_when_used(studio):
    """Import then Discard adds 0 key poses; Use adds 1; 'another photo' then Use adds 1 in total; closing the sheet
    (resetPhoto) adds nothing."""
    ctrl, kiosk, _user, pictures, _toasts = studio
    assert ctrl.openExercise("standing_side_bend")
    beats = ctrl.beatCount
    _write_photo(pictures / "a.png", 300, 400)
    _write_photo(pictures / "b.png", 300, 400)
    spec = {"l_shoulder": {"abduction": 120}}
    _answer(ctrl, kiosk, pictures, "a.png", spec)
    ctrl.discardPhoto()
    assert ctrl.photoState == "" and ctrl.beatCount == beats and not ctrl.usePhoto()
    _answer(ctrl, kiosk, pictures, "a.png", spec)
    ctrl.resetPhoto()  # the close X / another photo
    assert ctrl.beatCount == beats
    _answer(ctrl, kiosk, pictures, "a.png", spec)
    ctrl.resetPhoto()  # "another photo"
    _answer(ctrl, kiosk, pictures, "b.png", {"r_shoulder": {"abduction": 100}})
    assert ctrl.usePhoto() and ctrl.beatCount == beats + 1


def test_photo_problems_are_told(studio, tmp_path):
    ctrl, kiosk, _user, pictures, toasts = studio
    assert ctrl.openExercise("standing_side_bend")
    beats = ctrl.beatCount
    outside = tmp_path / "secret.jpg"
    _write_photo(outside, 64, 64)
    ctrl.importPhoto(str(outside))
    assert ctrl.photoState == "error" and ctrl.photoMessage == "studio.photo.not_allowed"
    assert not any(n == "pose_from_image" for _, n, _, _ in kiosk.sent)
    (pictures / "broken.jpg").write_bytes(b"not really a jpeg")
    ctrl.importPhoto(str(pictures / "broken.jpg"))
    assert spin(5.0, lambda: ctrl.photoState == "error" and ctrl.photoMessage == "studio.photo.unreadable")
    _write_photo(pictures / "empty.png", 200, 200)
    ctrl.importPhoto(str(pictures / "empty.png"))
    assert spin(5.0, lambda: any(n == "pose_from_image" for _, n, _, _ in kiosk.sent))
    rid, _args, _arrays = kiosk.last("pose_from_image")
    kiosk.commandReplied.emit(rid, True, {"pose": None, "residual": None, "quality": 0.0, "people": 0,
                                          "warnings": [{"code": "no_person", "ko": "사람 없음", "en": "Nobody"}]})
    assert ctrl.photoState == "error" and ctrl.photoMessage == "studio.photo.no_person"
    assert ctrl.beatCount == beats
    kiosk.arrays_ok = False  # an engine link that cannot carry the image
    ctrl.importPhoto(str(pictures / "empty.png"))
    assert spin(5.0, lambda: ctrl.photoMessage == "studio.photo.no_engine")
    assert ctrl.beatCount == beats and not any(k.startswith("studio.photo.") for k in toasts)
    # a read abandoned with "another photo" ignores the engine's late answer
    kiosk.arrays_ok = True
    ctrl.importPhoto(str(pictures / "empty.png"))
    assert spin(5.0, lambda: kiosk.last("pose_from_image")[0] != rid)
    late, _args, _arrays = kiosk.last("pose_from_image")
    ctrl.resetPhoto()
    kiosk.commandReplied.emit(late, True, {"pose": {"l_shoulder": {"abduction": 90}}, "quality": 0.9, "people": 1})
    assert ctrl.photoState == "" and ctrl.beatCount == beats


def test_the_simulator_reads_a_photo_end_to_end(tmp_path, monkeypatch):
    """In --sim mode the studio's photo import works through the real link and the simulator."""
    qt_app()
    from posekiosk.app.link import EngineLink
    from posekiosk.app.sim import SimOptions, SimulatedEngine
    from posekiosk.app.state import Kiosk
    from posekiosk.app.studio.controller import StudioController
    from posekiosk.posekit import io as pio

    user = tmp_path / "library"
    user.mkdir()
    monkeypatch.setattr(pio, "user_library_dir", lambda: user)
    pictures = tmp_path / "Pictures"
    pictures.mkdir()
    monkeypatch.setenv("POSEKIOSK_PHOTO_DIRS", str(pictures))
    _write_photo(pictures / "me.jpg", 600, 800)
    link = EngineLink()
    sim = SimulatedEngine(SimOptions(scenario="studio", seed=2, render=False, use_ring=False))
    kiosk = Kiosk(link, None, None, None, initial_mode="studio")

    class _Ctx:
        def __init__(self) -> None:
            self.kiosk, self.i18n, self.audio, self.app = kiosk, None, None, None

    ctrl = StudioController(_Ctx())
    try:
        link.use_simulator(sim)
        assert spin(20.0, lambda: kiosk.engineConnected)
        assert ctrl.openExercise("standing_side_bend")
        beats = ctrl.beatCount
        ctrl.importPhoto(str(pictures / "me.jpg"))
        assert spin(20.0, lambda: ctrl.photoState in ("done", "error")), ctrl.photoState
        assert ctrl.photoState == "done", ctrl.photoMessage
        assert ctrl.beatCount == beats and ctrl.photoResult["people"] == 1
        assert ctrl.usePhoto() and ctrl.beatCount == beats + 1
        assert spec_from_pose(ctrl.document().pose())  # a real pose, not standing
    finally:
        ctrl.shutdown()
        drain_workers()
        link.stop()
        kiosk.shutdown()
