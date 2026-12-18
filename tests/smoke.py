"""Offline regression tests. Run python tests/smoke.py from the repository."""

import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np


sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "blur-self-test" / "scripts")
)
from compare_ai import build
from fitting import analyze
from survey import find_grid
from target import synthetic, target

SCRIPTS = Path(sys.path[0])
cv.setNumThreads(1)


class BlurTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def cli(self, *args, success=True):
        run = subprocess.run(
            [sys.executable, str(SCRIPTS / "blur_test.py"), *map(str, args)],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode == 0, success, run.stdout + run.stderr)
        return run.stderr

    def test_demo_and_comparisons(self):
        out = self.root / "private result"
        self.cli("--demo", "--out", out)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["synthetic"])
        self.assertFalse(report["generated_detail"])
        self.assertEqual(report["decoded"], 64)
        self.assertGreaterEqual(report["accepted"], 58)
        a, b = map(set, report["check_groups"])
        self.assertFalse(a & b)
        self.assertEqual(a | b, set(report["fit_relative_frames"]))
        self.assertGreater(report["compared_pixels"], 0)
        check = report["prediction_check"]
        self.assertLess(check["combined_mae"], check["single_frame_mae"])
        page = (out / "comparison.html").read_bytes()
        self.assertNotIn(b"/*DATA*/null", page)
        self.assertNotIn(b"https://", page)
        self.assertNotIn(b"http://", page)
        self.assertNotIn(str(self.root).encode(), page)
        for name, digest in report["sha256"].items():
            data = (out / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertIn(base64.b64encode(data), page)
        before = {f.name: f.read_bytes() for f in out.iterdir()}
        self.assertIn("preserved", self.cli("--demo", "--out", out, success=False))
        ref = self.root / "test.png"
        ref.write_bytes(cv.imencode(".png", target())[1].tobytes())
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            build(out, ref, camera=True, box=(0, 0, 150, 200))
        self.assertTrue(build(out, ref, camera=True).exists())
        with self.assertRaisesRegex(ValueError, "already exists"):
            build(out, ref, camera=True)
        for name, data in before.items():
            self.assertEqual(data, (out / name).read_bytes())
        (out / "estimate.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            build(out, ref)

    def test_encoded_video_cut_and_offset(self):
        clip = self.root / "two shots.avi"
        writer = cv.VideoWriter(
            str(clip), cv.VideoWriter_fourcc(*"MJPG"), 18.0, (432, 432)
        )
        if not writer.isOpened():
            self.skipTest("OpenCV build lacks an MJPEG video encoder")
        try:
            for frame in synthetic(30):
                writer.write(frame)
            for _ in range(9):
                writer.write(np.full((432, 432, 3), 255, np.uint8))
        finally:
            writer.release()
        overview = self.root / "survey"
        self.cli(clip, "--start", 3, "--inspect", "--out", overview)
        self.assertTrue((overview / "overview.jpg").is_file())
        survey = json.loads((overview / "survey.json").read_text())
        self.assertIn(30, survey["cuts"])
        out = self.root / "video"
        self.cli(clip, "--start", 3, "--anchor", 12, "--out", out)
        report = json.loads((out / "report.json").read_text())
        self.assertFalse(report["synthetic"])
        self.assertEqual(report["source_start"], 3)
        self.assertEqual(report["anchor_absolute"], 15)
        self.assertEqual(report["decoded"], 27)
        self.assertAlmostEqual(report["block_size"], 24, delta=0.5)

    def test_repeat_and_solid_cover(self):
        frame = next(synthetic())
        self.assertAlmostEqual(find_grid(frame)["pitch"], 24, delta=0.5)
        images, report = analyze([frame] * 12, 6, 24, (0, 0))
        self.assertEqual(report["status"], "Inconclusive")
        self.assertEqual(report["unique_crops"], 1)
        self.assertEqual(report["check_groups"], [])
        np.testing.assert_array_equal(images["source"], images["estimate"])
        with self.assertRaisesRegex(ValueError, "solid cover"):
            analyze([np.zeros_like(frame)] * 12, 6, 0, (0, 0))

    def test_smooth_blur(self):
        images, report = analyze(list(synthetic(18, "soft")), 9, 0, (0, 0))
        self.assertEqual(report["method"], "aligned average")
        self.assertEqual(images["estimate"].shape, images["source"].shape)
        self.assertEqual(len(report["check_groups"]), 2)

    def test_bad_inputs(self):
        out = self.root / "no result"
        self.assertIn(
            "6 to 240", self.cli("--demo", "--frames", 5, "--out", out, success=False)
        )
        video = self.root / "playlist.mp4"
        video.write_text("#EXTM3U\n", encoding="ascii")
        self.assertIn("playlist", self.cli(video, "--out", out, success=False))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
