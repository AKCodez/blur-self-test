"""Add an optional AI illustration or camera view after the evidence run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    import cv2 as cv
    import numpy as np
    from survey import check_box, extract, frames
    from viewer import create, page, png
except ImportError as exc:
    raise SystemExit(
        f"Install the packages from scripts/requirements.txt. {exc}"
    ) from None


def decode(raw):
    if len(raw) > 32 * 1024**2:
        raise ValueError("Use images under 32 MB.")
    im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    if im is None:
        raise ValueError("Unable to decode the supplied image.")
    return im


def build(run, reference, camera=False, frame=None, box=None):
    kind = "camera" if camera else "ai"
    dst = kind + "-comparison.html"
    if (run / dst).exists():
        raise ValueError(
            "This comparison already exists. Keep it or work in a new copy."
        )
    report = json.loads((run / "report.json").read_text(encoding="utf8"))
    if (
        not isinstance(report, dict)
        or report.get("generated_detail") is not False
        or "sha256" not in report
    ):
        raise ValueError(
            "Use a complete measurement run from this version of Blur Self-Test."
        )
    if report.get("status") == "Inconclusive":
        raise ValueError("This run has no usable estimate. Try a different clip.")
    blobs = {}
    for name in ("source", "estimate", "check-a", "check-b"):
        filename = name + ".png"
        blob = (run / filename).read_bytes()
        if hashlib.sha256(blob).hexdigest() != report["sha256"].get(filename):
            raise ValueError(
                "A measurement image has changed since the test. Use the original output."
            )
        blobs[name] = blob
    shape = decode(blobs["estimate"]).shape
    if frame is not None:
        if frame < 0 or not camera:
            raise ValueError("Use --frame with --camera and a nonnegative index.")
        item = next(frames(reference, frame, 1), None)
        if item is None:
            raise ValueError("Camera frame outside the supplied video.")
        im = item[1]
    else:
        if not reference.is_file() or reference.stat().st_size > 32 * 1024**2:
            raise ValueError("Supply a local image under 32 MB.")
        im = decode(reference.read_bytes())
    if box:
        if not camera or len(box) != 4:
            raise ValueError("Use --box x,y,w,h only for a camera image.")
        im = extract(im, check_box(box, im.shape))
    if abs((shape[0] / shape[1]) / (im.shape[0] / im.shape[1]) - 1) > 0.012:
        raise ValueError(
            f"Use a matching aspect ratio. The estimate is {shape[1]} x {shape[0]}."
        )
    if max(im.shape[:2]) > 2560:
        s = 2560 / max(im.shape[:2])
        im = cv.resize(im, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    candidate = png(im)
    if candidate in blobs.values():
        raise ValueError("Supply a separate image, distinct from the saved evidence.")
    blobs[kind] = candidate
    create(run, dst, page(blobs, report, kind))
    return run / dst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "reference",
        type=Path,
        help="separately generated image, or a comparison with --camera",
    )
    p.add_argument(
        "--camera",
        action="store_true",
        help="compare against a separate clean recording or photo",
    )
    p.add_argument("--frame", type=int, help="zero-based frame from a camera video")
    p.add_argument(
        "--box",
        type=lambda s: tuple(map(int, s.split(","))),
        help="crop the reference camera image only",
    )
    args = p.parse_args()
    try:
        result = build(
            args.run.expanduser(),
            args.reference.expanduser(),
            args.camera,
            args.frame,
            args.box,
        )
    except (OSError, KeyError, TypeError, ValueError, cv.error) as exc:
        sys.exit(f"Comparison failed: {exc}")
    print("Open", result)


if __name__ == "__main__":
    main()
