"""Check a consenting test clip locally. Measurements only, no model or upload."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    import cv2 as cv
    import numpy as np
    from fitting import analyze
    from survey import contact, extract, frames, inspect_video
    from target import synthetic
    from viewer import write_result
except ImportError as exc:
    raise SystemExit(
        f"Install the packages in scripts/requirements.txt with this Python interpreter. {exc}"
    ) from None

cv.setNumThreads(2)


def values(s, count, kind):
    try:
        result = tuple(kind(t.strip()) for t in s.split(","))
    except ValueError:
        result = ()
    if len(result) != count or not all(math.isfinite(t) for t in result):
        raise argparse.ArgumentTypeError(f"Use {count} comma-separated numbers.")
    return result


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", type=Path, help="one local video")
    p.add_argument(
        "--out", required=True, type=Path, help="new or empty output directory"
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="try a moving synthetic mosaic without a video",
    )
    p.add_argument(
        "--inspect", action="store_true", help="write a contact sheet and survey only"
    )
    p.add_argument(
        "--start",
        type=int,
        default=0,
        help="first frame of the search window, zero-based",
    )
    p.add_argument(
        "--frames",
        type=int,
        default=None,
        help="search window, 6 to 240 frames (default 150)",
    )
    p.add_argument(
        "--box",
        type=lambda s: values(s, 4, int),
        help="left,top,width,height in oriented video pixels",
    )
    p.add_argument("--anchor", type=int, help="reference frame relative to --start")
    p.add_argument(
        "--cell",
        type=float,
        help="mosaic pitch in source pixels. Default auto. Use 0 for smooth blur",
    )
    p.add_argument(
        "--origin",
        type=lambda s: values(s, 2, float),
        help="x,y of a block boundary in crop coordinates",
    )
    args = p.parse_args()
    if bool(args.input) == args.demo:
        p.error("Choose one local video file or --demo.")
    if args.demo and any(
        [
            args.start,
            args.box,
            args.inspect,
            args.cell is not None,
            args.origin is not None,
        ]
    ):
        p.error("Use --demo by itself or with --frames and --anchor.")
    if args.frames is None:
        args.frames = 64 if args.demo else 150
    if args.start < 0 or not 6 <= args.frames <= 240:
        p.error("Use --start >= 0 and 6 to 240 frames.")
    if args.anchor is not None and not 0 <= args.anchor < args.frames:
        p.error("Anchor must be inside the search window.")
    if args.cell is not None and (
        not math.isfinite(args.cell) or args.cell != 0 and not 3 <= args.cell <= 4096
    ):
        p.error("Use 0 for soft blur, or a mosaic pitch from 3 to 4096 px.")
    if args.origin and not args.cell:
        p.error("Provide the positive --cell used for this origin.")
    return args


def dest(path):
    path = path.expanduser().resolve()
    skill = Path(__file__).resolve().parents[1]
    if path == skill or skill in path.parents:
        raise ValueError("Choose a private output folder outside the installed skill.")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(
            "Use a new or empty output directory. Existing files were preserved."
        )
    return path


def save(root, name, data):
    root.mkdir(parents=True, exist_ok=True)
    with (root / name).open("xb") as f:
        f.write(data)


def prepare(args, out):
    if args.demo:
        data = list(synthetic(args.frames))
        info = dict(
            start=0,
            frames=len(data),
            decoded=len(data),
            window_start=0,
            box=[0, 0, 432, 432],
            dimensions=[432, 432],
            cuts=[],
            grid={"pitch": 24.0, "origin": [0.0, 0.0]},
        )
        return data, info, 24.0, (0.0, 0.0), 1.0
    survey, previews = inspect_video(
        args.input.expanduser(),
        args.start,
        args.frames,
        args.box,
        anchor=args.anchor,
        auto_crop=args.cell is None,
    )
    if args.inspect:
        ok, photo = cv.imencode(
            ".jpg", contact(survey, previews), [cv.IMWRITE_JPEG_QUALITY, 93]
        )
        if not ok:
            raise ValueError("Could not make contact sheet.")
        save(out, "survey.json", json.dumps(survey, indent=2).encode())
        save(out, "overview.jpg", photo.tobytes())
        print("Survey only. Open", out / "overview.jpg")
        print(json.dumps(survey))
        return None
    grid = survey["grid"]
    pitch = (grid["pitch"] if grid else 0.0) if args.cell is None else args.cell
    if args.origin is not None:
        origin = args.origin
    elif grid and pitch and abs(pitch / grid["pitch"] - 1) < 0.025:
        origin = grid["origin"]
    else:
        origin = (0.0, 0.0)
    origin = tuple(
        float(v % pitch)
        if pitch and min(v % pitch, pitch - v % pitch) > 0.00001
        else 0.0
        for v in origin
    )
    box = survey["box"]
    w, h = box[2:]
    # Bound memory regardless of source resolution. Report all scaling.
    scale = min(
        1.0,
        1280 / max(w, h),
        math.sqrt((290 * 1024**2) / (w * h * 3 * survey["frames"])),
    )
    if pitch and pitch * scale < 3:
        raise ValueError(
            "Crop more tightly around the mosaic so that cells remain at least 3 px wide."
        )
    sw, sh = round(scale * w), round(scale * h)
    if min(sw, sh) < 24:
        raise ValueError("Crop is too narrow. Use a more compact area.")
    data = []
    for _, img in frames(args.input.expanduser(), survey["start"], survey["frames"]):
        region = extract(img, box)
        if region.shape[:2] != (h, w):
            raise ValueError("Frame dimensions changed inside the shot.")
        if scale < 1:
            region = cv.resize(region, (sw, sh), interpolation=cv.INTER_AREA)
        data.append(region.copy())
    if len(data) != survey["frames"]:
        raise ValueError("The source changed between the survey and the fit.")
    return data, survey, pitch, origin, scale


def main():
    args = arguments()
    out = dest(args.out)
    prepared = prepare(args, out)
    if not prepared:
        return
    data, info, pitch, origin, scale = prepared
    anchor = (
        args.anchor + args.start - info["start"]
        if args.anchor is not None
        else len(data) // 2
    )
    if not 0 <= anchor < len(data):
        raise ValueError(
            "Anchor outside the selected shot. Try a shorter --frames window."
        )
    print(
        "Fitting",
        len(data),
        "frames starting at",
        info["start"],
        "with",
        f"{pitch:.2f} px blocks" if pitch else "smooth blur mode",
    )
    pictures, report = analyze(
        data, anchor, pitch * scale, tuple(x * scale for x in origin)
    )
    report.update(
        version=1,
        synthetic=args.demo,
        source_start=info["start"],
        window_start=args.start,
        surveyed=info["decoded"],
        decoded=len(data),
        cuts=info["cuts"],
        anchor_relative=anchor,
        anchor_absolute=anchor + info["start"],
        source_dimensions=info["dimensions"],
        box=info["box"],
        output_dimensions=list(reversed(data[0].shape[:2])),
        scale=round(scale, 6),
        block_size=round(pitch, 5),
        origin=[round(float(x), 4) for x in origin],
        mode="mosaic" if pitch else "soft",
    )
    if not args.demo and args.cell is None and not pitch:
        report["notes"].append(
            "No reliable fixed square grid detected. Confirm this is a smooth blur and check the crop."
        )
    if not args.demo and args.cell is None and pitch and info.get("grids_seen", 0) < 2:
        report["notes"].append(
            "The grid appeared in only one survey sample. Verify its position across the clip."
        )
        if report["status"] == "Estimate ready":
            report["status"] = "Limited evidence"
    if not args.demo and scale < 1:
        report["notes"].append(
            "The working images were reduced to bound memory. The crop and block size use original coordinates."
        )
    write_result(out, pictures, report)
    print(
        f"{report['status']}. {report['accepted']}/{len(data)} aligned, {report['unique_crops']} distinct crops."
    )
    for note in report["notes"]:
        print(note)
    print("Open", out / "comparison.html")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, cv.error, OSError, OverflowError, np.linalg.LinAlgError) as exc:
        sys.exit(f"Blur Self-Test: {exc}")
