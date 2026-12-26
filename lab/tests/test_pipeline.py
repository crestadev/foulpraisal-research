import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.jersey import inference as jr
from service.pipeline import run, stages
from service.pipeline.stages import PLAYER, BALL, Detections

FPS, N, W_PX, H_PX = 29.97, 90, 640, 360
L, W = 105.0, 68.0
PITCH = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
PIXELS = np.float32([[60, 60], [580, 60], [620, 330], [20, 330]])
H = cv2.getPerspectiveTransform(PITCH, PIXELS)
START = np.array([[60, 15], [70, 25], [58, 35], [75, 45], [62, 52], [80, 20], [66, 40], [72, 58]], float)
VELOCITY = np.array([[2.5, .5], [-2, 1], [3, -.5], [-1.5, -1], [2, 0], [-2.5, .8], [1.2, -1.5], [-3, 0]])
SHIRT = [(40, 40, 220)] * 4 + [(220, 80, 40)] * 4
SHIFT = np.array([30.0, -10.0])


def px(points, shift=0.0):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2).astype(float) + shift


def canvas(seed, width=W_PX + 400):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (H_PX, width, 3), dtype=np.uint8), (0, 0), 2.0)


class Scene:
    """Synthetic football-like video with known pitch trajectories, a 1 px/frame pan and optional camera cut or missing detections."""

    def __init__(self, folder, frames=N, cut=None, drop=None, name="scene.avi", seed=1):
        self.frames, self.cut, self.drop = frames, cut, drop or {}
        self.canvases = (canvas(seed), canvas(seed + 50))
        self.path = str(Path(folder) / name)
        self.times = np.arange(frames) / FPS
        w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W_PX, H_PX))
        assert w.isOpened()
        for i in range(frames):
            w.write(self.render(i))
        w.release()

    def geometry(self, i):
        """Canvas index, pixel shift of the pitch image and pan offset (negative: content moves left)."""
        if self.cut is not None and i >= self.cut:
            return 1, SHIFT, -float(i - self.cut)
        return 0, np.zeros(2), -float(i)

    def pitch_positions(self, i):
        return START + VELOCITY * self.times[i]

    def foot_pixels(self, i):
        _, shift, pan = self.geometry(i)
        return px(self.pitch_positions(i), shift) + [pan, 0]

    def render(self, i):
        c, _, pan = self.geometry(i)
        frame = self.canvases[c][:, int(-pan):int(-pan) + W_PX].copy()
        for k, (x, y) in enumerate(self.foot_pixels(i)):
            x1, x2, y1, y2 = int(x - 15), int(x + 15), int(y - 70), int(y)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 150, 60), -1)
            cv2.rectangle(frame, (x1 + 7, y1 + 5), (x2 - 7, y1 + 35), SHIRT[k], -1)
            cv2.rectangle(frame, (x1 + 9, y1 + 35), (x2 - 9, y2), (30, 30, 30), -1)
            cv2.rectangle(frame, (x1 + 10 + k % 3, y1 + 10), (x1 + 14 + k % 3, y1 + 24), (255, 255, 255), -1)
        bx, by = self.foot_pixels(i)[0] + [18, -4]
        cv2.circle(frame, (int(bx), int(by)), 5, (255, 255, 255), -1)
        return frame

    def script(self, i):
        if i >= self.frames:
            return None
        boxes, cls = [], []
        for k, (x, y) in enumerate(self.foot_pixels(i)):
            if i in self.drop.get(k, ()):
                continue
            boxes.append([x - 15, y - 70, x + 15, y])
            cls.append(PLAYER)
        bx, by = self.foot_pixels(i)[0] + [18, -4]
        boxes.append([bx - 5, by - 5, bx + 5, by + 5])
        cls.append(BALL)
        return Detections(np.float32(boxes), np.full(len(boxes), 0.9, np.float32), np.array(cls))

    def payload(self, segment_shift=0.0, frame=None):
        """Landmark clicks on the first frame of a shot, or on the given frame, which then travels with the payload."""
        pitch = [[0, 0], [L, 0], [L, W], [0, W], [L / 2, 0], [L / 2, W]]
        if frame is None:
            return dict(image_points=px(pitch, segment_shift).tolist(), pitch_points=pitch, court_length=L, court_width=W)
        _, shift, pan = self.geometry(frame)
        return dict(image_points=(px(pitch, shift) + [pan, 0]).tolist(), pitch_points=pitch, court_length=L, court_width=W, frame_index=frame)


_embedder = {}


def real_embedder():
    if "e" not in _embedder:
        _embedder["e"] = stages.ReidEmbedder()
    return _embedder["e"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def strict_json(path):
    def refuse(c):
        raise ValueError(f"non-finite literal {c}")
    return json.loads(Path(path).read_text(), parse_constant=refuse)


def reader_for(recipe="digit_head", fold="4"):
    return jr.JerseyReader(jr.JerseyModel(jr.select_model(recipe, fold)))


def execute(scene, out, calibrations=None, jersey=True, annotate=False, embedder=None, config=None):
    config = config or run.PipelineConfig(annotate=annotate)
    return run.run_pipeline(scene.path, out, stages.ScriptedDetector(scene.script), embedder or real_embedder(), config,
                            reader_for() if jersey else None, calibrations)


def truth_map(scene, tracks_rows):
    """Nearest truth player per track from its first foot pixel."""
    first = {}
    for r in tracks_rows:
        first.setdefault(r["track_id"], (int(r["frame"]), (float(r["x1"]) + float(r["x2"])) / 2, float(r["y2"])))
    mapping = {}
    for tid, (f, x, y) in first.items():
        d = np.linalg.norm(scene.foot_pixels(f) - [x, y], axis=1)
        mapping[tid] = int(d.argmin())
    return mapping


class Calibrated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.scene = Scene(cls.dir)
        cls.out = Path(cls.dir) / "calibrated"
        cls.result = execute(cls.scene, cls.out, {"0": cls.scene.payload()}, jersey=True, annotate=True)
        cls.report = strict_json(cls.out / "report.json")
        cls.manifest = strict_json(cls.out / "manifest.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_outputs_exist_and_json_is_strict(self):
        for name in ("report.json", "manifest.json", "checksums.json", "players.csv", "teams.csv", "tracks.csv", "detections.csv", "camera.csv",
                     "movement_observations.csv", "trajectories.csv", "jersey_advisory.csv", "ball_control.csv", "heatmap_team_1.csv",
                     "team_assignments.csv", "annotated.mp4", "raw/frames.jsonl", "raw/jersey.json"):
            self.assertTrue((self.out / name).is_file(), name)
        self.assertEqual(self.manifest["schema"], "foulpraisal-lab-output/1")
        self.assertEqual(self.manifest["input"]["frames"], N)
        self.assertEqual(len(read_csv(self.out / "camera.csv")), N)

    def test_shared_detection_remains_a_tracking_record_but_cannot_supply_movement(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "contact"
            shutil.copytree(self.out, out)
            frames = out / "raw" / "frames.jsonl"
            records = [json.loads(line) for line in frames.read_text().splitlines()]
            row = records[N // 2]
            first, second = row["tracks"][:2]
            row["shared_boxes"] = [dict(detection_index=first["detection_index"],
                                         candidates=[first["track_id"], second["track_id"]], withheld=False)]
            row["tracks"].remove(second)
            records[0].pop("shared_boxes", None)  # older records remain readable
            frames.write_text("".join(json.dumps(r) + "\n" for r in records))
            report = run.reanalyse(out, {"0": self.scene.payload()})
            self.assertEqual(report["motion_coverage"]["identity_uncertain"], 1)

            def disputed(r):
                return int(r["frame"]) == row["frame"] and int(r["track_id"]) == first["track_id"]

            item, = filter(disputed, read_csv(out / "tracks.csv"))
            self.assertEqual(item["movement_reason"], "identity_uncertain")
            for field in ("pitch_x_m", "pitch_y_m", "speed_kmh", "cumulative_distance_m", "run_id"):
                self.assertEqual(item[field], "")
            self.assertFalse(any(map(disputed, read_csv(out / "movement_observations.csv"))))

    def test_provenance_separates_scripted_detections_from_model_inference(self):
        stages_ = self.manifest["stages"]
        self.assertEqual(stages_["movement"], "robust_spline_v1")
        self.assertEqual(self.report["movement_limits"]["estimator"], stages_["movement"])
        self.assertEqual(stages_["detector"]["kind"], "scripted_synthetic")
        self.assertEqual(stages_["appearance"]["kind"], "model")
        self.assertEqual(stages_["appearance"]["backbone"], "OSNet")
        self.assertEqual(len(stages_["appearance"]["weights_sha256"]), 64)
        self.assertEqual(stages_["jersey"]["checkpoint_sha256"], jr.select_model("digit_head", "4").expected_sha256)
        self.assertIsNotNone(self.manifest["processing"]["peak_process_memory_mb"])
        self.assertIn("detect", self.manifest["processing"]["seconds"])

    def test_camera_compensation_recovers_the_pan_and_movement_matches_truth(self):
        cam = read_csv(self.out / "camera.csv")
        self.assertLess(max(abs(float(r["offset_x_px"]) + int(r["frame"])) for r in cam), 2.0)  # MJPG-compressed, so looser than raw frames
        self.assertTrue(all(r["segment"] == "0" for r in cam))
        rows = read_csv(self.out / "tracks.csv")
        mapping = truth_map(self.scene, rows)
        players = self.report["players"]
        checked = 0
        for tid, k in mapping.items():
            p = players[str(tid)]
            if p["status"] != "measured":
                continue
            truth = float(np.linalg.norm(VELOCITY[k])) * p["observed_seconds"]
            self.assertAlmostEqual(p["observed_distance_m"], truth, delta=0.15 * truth + 0.5, msg=f"track {tid}")
            checked += 1
        self.assertGreaterEqual(checked, 6)

    def test_teams_follow_shirt_colour_and_are_never_defaulted(self):
        rows = read_csv(self.out / "team_assignments.csv")
        mapping = truth_map(self.scene, read_csv(self.out / "tracks.csv"))
        team_of = {r["track_id"]: r["team"] for r in rows}
        groups = {0: set(), 1: set()}
        for tid, k in mapping.items():
            if team_of[tid] in ("1", "2"):
                groups[0 if k < 4 else 1].add(team_of[tid])
        self.assertEqual(len(groups[0]), 1)
        self.assertEqual(len(groups[1]), 1)
        self.assertNotEqual(groups[0], groups[1])

    def test_all_chart_sections_and_ball_control_are_present(self):
        r = self.report
        for key in ("player_table", "leaderboards", "speed_distance_scatter", "speed_over_time", "team_comparison", "trajectories", "team_heatmaps", "ball_control"):
            self.assertIn(key, r)
        bc = r["ball_control"]
        self.assertAlmostEqual(bc["team_1"] + bc["team_2"] + bc["unknown"], 100.0, delta=0.2)
        self.assertEqual(r["calibration"]["mode"], "calibrated")
        self.assertEqual(r["calibration"]["segments"]["0"]["status"], "calibrated")
        self.assertFalse(r["calibration"]["segments"]["0"]["assessment"]["physical_accuracy_established"])

    def test_jersey_predictions_are_advisory_and_do_not_change_track_ids(self):
        j = strict_json(self.out / "raw" / "jersey.json")
        self.assertTrue(j["advisory"])
        self.assertFalse(j["overwrites_track_id"])
        self.assertEqual(j["mode"], "offline_registered")
        ids_raw = set(strict_json(self.out / "raw" / "teams.json"))
        ids_csv = {r["track_id"] for r in read_csv(self.out / "tracks.csv")}
        self.assertEqual(ids_csv, ids_raw & ids_csv)
        self.assertEqual(set(j["tracks"]) - ids_raw, set())
        for t in j["tracks"].values():
            for arm, r in t["arms"].items():
                self.assertIn(r["status"], {"number", "abstain", "unreadable", "unavailable"})
                if r["status"] == "number":
                    self.assertGreaterEqual(r["confidence"], 0.60)
                    self.assertIsNotNone(r["number"])
                else:
                    self.assertIsNone(r.get("number"))
        self.assertEqual({r["frame_budget"] for r in read_csv(self.out / "jersey_advisory.csv")}, {"1", "5", "25"})

    def test_annotated_video_is_browser_compatible_h264(self):
        import imageio_ffmpeg
        info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(self.out / "annotated.mp4")], capture_output=True, text=True).stderr
        self.assertIn("Video: h264", info)
        self.assertIn("yuv420p", info)
        cap = cv2.VideoCapture(str(self.out / "annotated.mp4"))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), N)

    def test_invalid_calibration_is_recorded_and_not_used(self):
        scratch = Path(self.dir) / "reanalysed-invalid"
        shutil.copytree(self.out, scratch)
        bad = dict(image_points=[[0, 10], [30, 10], [60, 10], [90, 10]], pitch_points=[[0, 10], [30, 10], [60, 10], [90, 10]])
        report = run.reanalyse(scratch, {"0": bad})
        self.assertEqual(report["calibration"]["segments"]["0"]["status"], "invalid")
        self.assertEqual(report["calibration"]["segments"]["0"]["code"], "collinear_image_points")
        self.assertEqual(report["calibration"]["mode"], "uncalibrated")
        self.assertTrue(all(p["observed_distance_m"] is None for p in report["players"].values()))


class Uncalibrated(unittest.TestCase):
    def test_detection_tracking_and_jersey_continue_with_null_physical_measurements(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Scene(d, frames=60)
            out = Path(d) / "out"
            execute(scene, out, None, jersey=True)
            report = strict_json(out / "report.json")
            self.assertEqual(report["calibration"]["mode"], "uncalibrated")
            self.assertGreater(len(report["players"]), 0)
            for p in report["players"].values():
                self.assertIsNone(p["observed_distance_m"])
                self.assertIsNone(p["avg_speed_kmh"])
                self.assertIsNone(p["max_speed_kmh"])
                self.assertIsNone(p["sprints"])
                self.assertEqual(p["status"], "insufficient_observation")
                self.assertGreater(p["detections"], 0)
                self.assertIsNotNone(p["jersey_advisory"])
            self.assertEqual(report["ball_control"]["unknown"], 100.0)
            self.assertEqual(read_csv(out / "movement_observations.csv"), [])
            self.assertTrue(all(r["projection_status"] == "segment_not_calibrated" for r in read_csv(out / "tracks.csv")))
            self.assertFalse(report["has_movement_data"])


class CutsAndRecalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        # Each shot must independently clear the two-second observation minimum.
        cls.scene = Scene(cls.dir, frames=170, cut=75, seed=3)
        cls.out = Path(cls.dir) / "cut"
        execute(cls.scene, cls.out, {"0": cls.scene.payload()}, jersey=False, embedder=stages.ScriptedEmbedder())
        cls.report = strict_json(cls.out / "report.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_cut_starts_an_uncalibrated_segment_and_suspends_measurements(self):
        segs = self.report["camera"]["segments"]
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[1]["started_by"], "camera_cut")
        self.assertFalse(segs[1]["calibrated"])
        rows = read_csv(self.out / "tracks.csv")
        after = [r for r in rows if int(r["frame"]) >= 75]
        self.assertTrue(after)
        # The calibration of the first shot is never applied after the cut. The new shot is confirmed a few frames later; until then
        # the camera position is unknown, and from then on the shot has no calibration.
        self.assertFalse(any(r["projection_status"] == "trusted" or r["pitch_x_m"] for r in after))
        self.assertTrue(75 <= segs[1]["start"] <= 78, segs[1])
        self.assertTrue(all(r["projection_status"] == "camera_unreliable" for r in after if int(r["frame"]) < segs[1]["start"]))
        self.assertTrue(all(r["projection_status"] == "segment_not_calibrated" for r in after if int(r["frame"]) >= segs[1]["start"]))
        before = [r for r in rows if int(r["frame"]) < 75 and r["projection_status"] == "trusted"]
        self.assertTrue(before)
        measured = [p for p in self.report["players"].values() if p["status"] == "measured"]
        self.assertTrue(all(p["observed_seconds"] < 75 / FPS + 0.1 for p in measured))

    def test_recalibrating_one_segment_reuses_raw_records_without_running_models(self):
        scratch = Path(self.dir) / "recal"
        shutil.copytree(self.out, scratch)
        raw_before = (scratch / "raw" / "frames.jsonl").stat().st_mtime_ns
        report = run.reanalyse(scratch, {"0": self.scene.payload(), "1": self.scene.payload(frame=90)})
        self.assertEqual(report["calibration"]["mode"], "calibrated")
        self.assertEqual(report["calibration"]["segments"]["1"]["status"], "calibrated")
        self.assertEqual((scratch / "raw" / "frames.jsonl").stat().st_mtime_ns, raw_before)
        measured = [p for p in report["players"].values() if p["status"] == "measured"]
        old = [p for p in self.report["players"].values() if p["status"] == "measured"]
        # Camera cuts start new identities. Added coverage must come from the new shot.
        self.assertGreater(max(p["observed_seconds"] for p in measured), max(p["observed_seconds"] for p in old))
        self.assertGreater(sum(p["observed_seconds"] for p in measured), sum(p["observed_seconds"] for p in old))
        start = report["camera"]["segments"][1]["start"]
        rows = read_csv(scratch / "tracks.csv")
        first_ids = {r["track_id"] for r in rows if int(r["frame"]) < start}
        second_ids = {r["track_id"] for r in rows if int(r["frame"]) >= start}
        self.assertTrue(first_ids and second_ids and first_ids.isdisjoint(second_ids))
        self.assertTrue(any(str(p["player_id"]) in second_ids for p in measured))
        self.assertTrue(all(r["projection_status"] != "segment_not_calibrated" for r in read_csv(scratch / "tracks.csv")))
        # The clicks made on frame 90 were carried to the shot correctly: each tracked foot pixel lands where the scene's own geometry puts
        # that pixel. Comparing with the pixel, not with the player, keeps the tracker's lag after the cut out of this check.
        errors = []
        for r in read_csv(scratch / "tracks.csv"):
            f = int(r["frame"])
            if f >= start and r["projection_status"] == "trusted":
                _, shift, pan = self.scene.geometry(f)
                foot = np.float32([[(float(r["x1"]) + float(r["x2"])) / 2 - pan - shift[0], float(r["y2"]) - shift[1]]])
                true = cv2.perspectiveTransform(foot.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(2)
                errors.append(float(np.hypot(true[0] - float(r["pitch_x_m"]), true[1] - float(r["pitch_y_m"]))))
        self.assertGreater(len(errors), 100)
        self.assertLess(max(errors), 0.3)

    def test_points_clicked_on_a_later_frame_give_the_same_positions_as_points_on_the_first_frame(self):
        scratch = Path(self.dir) / "later"
        shutil.copytree(self.out, scratch)
        first = {(r["frame"], r["track_id"]): r for r in read_csv(self.out / "tracks.csv") if r["projection_status"] == "trusted"}
        run.reanalyse(scratch, {"0": self.scene.payload(frame=40)})
        later = {(r["frame"], r["track_id"]): r for r in read_csv(scratch / "tracks.csv") if r["projection_status"] == "trusted"}
        common = set(first) & set(later)
        self.assertGreater(len(common), 300)
        gap = max(np.hypot(float(first[k]["pitch_x_m"]) - float(later[k]["pitch_x_m"]), float(first[k]["pitch_y_m"]) - float(later[k]["pitch_y_m"])) for k in common)
        self.assertLess(gap, 0.5)

    def test_points_clicked_on_a_frame_of_another_shot_or_an_unusable_frame_are_refused(self):
        scratch = Path(self.dir) / "refused"
        shutil.copytree(self.out, scratch)
        report = run.reanalyse(scratch, {"0": self.scene.payload(frame=100), "1": self.scene.payload(frame=75)})
        self.assertEqual(report["calibration"]["segments"]["0"]["code"], "frame_in_other_shot")
        self.assertIn(report["calibration"]["segments"]["1"]["code"], ("frame_in_other_shot", "frame_unusable"))
        self.assertEqual(report["calibration"]["mode"], "uncalibrated")
        self.assertFalse(report["has_movement_data"])


class MissingObservationsAndMemory(unittest.TestCase):
    def test_missing_detections_reduce_coverage_and_distance_is_observed_only(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Scene(d, frames=120, drop={2: set(range(40, 90))}, seed=4)
            out = Path(d) / "gap"
            execute(scene, out, {"0": scene.payload()}, jersey=False, embedder=stages.ScriptedEmbedder())
            report = strict_json(out / "report.json")
            mapping = truth_map(scene, read_csv(out / "tracks.csv"))
            for tid, k in mapping.items():
                if k == 2:
                    p = report["players"][str(tid)]
                    self.assertLess(p["coverage_of_clip"], 0.75)
                    self.assertEqual(p["distance_scope"], "observed_valid")
                    if p["observed_distance_m"] is not None:
                        self.assertLess(p["observed_distance_m"], float(np.linalg.norm(VELOCITY[2])) * 120 / FPS)

    def test_memory_does_not_scale_with_frame_count(self):
        peaks = {}
        with tempfile.TemporaryDirectory() as d:
            for frames in (60, 180):
                scene = Scene(d, frames=frames, name=f"m{frames}.avi", seed=5)
                tracemalloc.start()
                execute(scene, Path(d) / f"o{frames}", None, jersey=False, embedder=stages.ScriptedEmbedder())
                peaks[frames] = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
        self.assertLess(peaks[180], peaks[60] * 1.5 + 10, peaks)
        self.assertLess(peaks[180], 0.5 * 180 * W_PX * H_PX * 3 / 2 ** 20 + 60)


@unittest.skipUnless(os.environ.get("FOULPRAISAL_ORIGINAL_AI"), "FOULPRAISAL_ORIGINAL_AI not set")
class RealModels(unittest.TestCase):
    def test_real_detector_embedder_and_jersey_model_run_and_are_labelled(self):
        with tempfile.TemporaryDirectory() as d:
            scene = Scene(d, frames=15, seed=6)
            out = Path(d) / "real"
            run.run_pipeline(scene.path, out, stages.YoloDetector(), real_embedder(), run.PipelineConfig(annotate=False), reader_for("whole_number", "6"), None)
            m = strict_json(out / "manifest.json")
            self.assertEqual(m["stages"]["detector"]["kind"], "model")
            self.assertEqual(m["stages"]["detector"]["weights_sha256"], "31754d7dcf84bdf3ad2717e9756bb2d4545df48daaa2592f18db3737b8c61879")
            self.assertEqual(m["stages"]["appearance"]["backbone"], "OSNet")
            for stage in ("detector", "appearance"):
                self.assertEqual(m["stages"][stage]["hash_verified_against"], "env-check.json")
                self.assertTrue(m["stages"][stage]["device"])
            self.assertEqual(m["stages"]["jersey"]["recipe"], "whole_number")
            self.assertEqual(m["stages"]["jersey"]["fold"], "6")
            self.assertGreater(m["processing"]["seconds"]["detect"], 0)


if __name__ == "__main__":
    unittest.main()
