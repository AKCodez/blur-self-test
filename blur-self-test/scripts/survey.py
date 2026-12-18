"""Survey a short local clip for a continuous shot and a regular two-axis mosaic."""

from __future__ import annotations

import math
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def peaks(img, axis):
    # A block boundary is a short, nearly straight run of contrast. Texture and
    # text tend to have peaks of mixed orientation and much shorter runs.
    d = np.abs(np.diff(img.astype(np.float32), axis=axis))
    strength = np.clip((d - 4) / 8, 0, 1).mean(axis=1 - axis)
    smooth = gaussian_filter1d(strength, 0.76)
    peaks, _ = find_peaks(smooth, distance=4, prominence=0.012)
    if len(peaks) > 90:
        peaks = np.sort(peaks[np.argsort(smooth[peaks])[-90:]])
    offsets = np.arange(-1, 2)
    indices = (peaks[:, None] + offsets).clip(0, len(strength) - 1)
    weights = strength[indices] + 0.000001
    loc = peaks + 1 + (weights @ offsets) / weights.sum(axis=1)
    return loc, np.minimum(smooth[peaks], 0.45) ** 0.86


def pitch_candidates(px, py, upper):
    step = 0.25
    scores = []
    for p, w in [px, py]:
        i, j = np.triu_indices(len(p), k=1)
        delta = p[j] - p[i]
        s = (w[i] * w[j]) ** 0.5
        hist = np.zeros(int(upper / step) + 12)
        for n in range(1, 6):
            bucket = np.rint(delta / (n * step)).astype(int)
            good = bucket < len(hist)
            np.add.at(hist, bucket[good], s[good] / n**0.5)
        scores.append(gaussian_filter1d(hist, 2.4))
    score = np.sqrt(scores[0] * scores[1])
    cand = find_peaks(score, distance=7)[0]
    cand = cand[(cand * step >= 5.5) & (cand * step <= upper)]
    return cand[np.argsort(-score[cand])[:10]] * step


def regular(prof, pitch):
    loc, weights = prof
    tol = max(1.12, min(2.2, 0.125 * pitch))
    errors = (loc[None, :] - loc[:, None] + pitch / 2) % pitch - pitch / 2
    strength = np.exp(-0.5 * (errors / tol) ** 2) @ weights
    base = loc[np.argmax(strength)]
    take = np.abs((loc - base + pitch / 2) % pitch - pitch / 2) < tol * 1.75
    if take.sum() < 4:
        return None
    loc = loc[take]
    ww = weights[take]
    k = np.round((loc - base) / pitch)
    pitch2, intercept = np.polyfit(k, loc, 1, w=ww**0.5)
    if abs(pitch - pitch2) > 0.09 * pitch:
        return None
    run = (np.diff(k) == 1).sum()
    if run < 2:
        return None
    score = ww.sum() * (run / len(k)) ** 0.65 * (ww.sum() / weights.sum()) ** 0.5
    return score, pitch2, (loc, k, ww)


def bounds(origin, pitch, end):
    first = origin % pitch
    if pitch - first < 0.6:
        first -= pitch
    if abs(first) < 1e-6:
        first = 0.0
    return np.arange(first, end + 0.6, pitch)


def measure(img, pitch, origin):
    # Test the grid directly. A credible mosaic has much stronger boundaries
    # than interiors, in both directions. No detection model or face prior.
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    bx = bounds(origin[0], pitch, w)
    by = bounds(origin[1], pitch, h)
    if len(bx) < 4 or len(by) < 4:
        return None
    x, y = np.meshgrid(bx[:-1] + pitch * 0.5, by[:-1] + pitch * 0.5)
    margin = 0.165 * pitch
    source = gray.astype(np.float32)

    def means(arr, cx, cy, wid, hei):
        s = cv.integral(arr, sdepth=cv.CV_64F)
        x0 = np.clip(np.rint(cx - wid * 0.5).astype(int), 0, w)
        x1 = np.clip(np.rint(cx + wid * 0.5).astype(int), 0, w)
        y0 = np.clip(np.rint(cy - hei * 0.5).astype(int), 0, h)
        y1 = np.clip(np.rint(cy + hei * 0.5).astype(int), 0, h)
        return (s[y1, x1] + s[y0, x0] - s[y0, x1] - s[y1, x0]) / np.maximum(
            1, (x1 - x0) * (y1 - y0)
        )

    side = pitch - 2 * margin
    vals = []
    for dim in [1, 0]:
        g = np.abs(np.diff(source, axis=dim, prepend=source.take([0], axis=dim)))
        width = max(2.2, min(7, pitch * 0.21))
        a, b = (width, side) if dim else (side, width)
        midd = means(g, x, y, side, side)
        v = [
            means(
                g,
                x + 0.5 + (dx * pitch / 2 if dim else 0),
                y + 0.5 + (0 if dim else dx * pitch / 2),
                a,
                b,
            )
            for dx in [-1, 1]
        ]
        edge = np.maximum(*v) * width
        vals.append((edge >= 7) & (edge > (2.7 + 2.8 * width * midd)) & (midd < 4))
    both = vals[0] & vals[1]
    anyedge = vals[0] | vals[1]
    dense = cv.boxFilter(
        both.astype(np.float32),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv.BORDER_CONSTANT,
    )
    included = ((both & (dense >= 2)) | (anyedge & (dense >= 3)) | (dense >= 4)).astype(
        np.uint8
    )
    if included.sum() < 10:
        return None
    count, lab, stats, _ = cv.connectedComponentsWithStats(included, 8)
    if count < 2:
        return None
    ix = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    col, row, nx, ny, area = stats[ix]
    idx = lab == ix
    if min(nx, ny) < 3 or area < 10 or (both & idx).sum() < 7:
        return None
    density = area / (nx * ny)
    if density < 0.32:
        return None
    return dict(
        region=[
            float(bx[col]),
            float(by[row]),
            float(bx[col + nx]),
            float(by[row + ny]),
        ],
        score=float((idx & both).sum() * density**0.4),
        mask=idx,
        x=x,
        y=y,
    )


def find_grid(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, 1632 / max(w, h))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    px = peaks(gray, 1)
    py = peaks(gray, 0)
    if min(len(px[0]), len(py[0])) < 4:
        return None
    options = []
    for guess in pitch_candidates(px, py, min(gray.shape) / 3):
        xx = regular(px, guess)
        yy = regular(py, guess)
        if not xx or not yy:
            continue
        cell = (xx[1] + yy[1]) / 2
        if abs(xx[1] - yy[1]) > max(0.38, 0.044 * cell):
            continue
        origin = [
            np.average(t[0] - t[1] * cell, weights=t[2]) % cell for t in (xx[2], yy[2])
        ]
        options.append((np.sqrt(xx[0] * yy[0]), cell, origin))
    for energy, pitch, origin in sorted(options, reverse=True)[:4]:
        check = measure(gray, pitch, origin)
        if not check:
            continue
        return dict(
            pitch=float(pitch / scale),
            origin=[float(u / scale) for u in origin],
            region=[p / scale for p in check["region"]],
            score=round(check["score"], 2),
        )
    return None


def frames(path, start, n):
    # Only read a regular local video. Playlists are deliberately unsupported.
    path = Path(path)
    if not path.is_file():
        raise ValueError("Choose an existing local video file.")
    if path.suffix.lower() not in {
        ".mp4",
        ".m4v",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".mpeg",
        ".mpg",
        ".mts",
        ".m2ts",
        ".3gp",
    }:
        raise ValueError("Use a local video such as MP4, MOV, AVI, WebM or MKV.")
    with path.open("rb") as fh:
        head = fh.read(256).lstrip().lower()
        if head.startswith(
            (b"#extm3u", b"ffconcat", b"<?xml", b"<mpd", b"http:", b"https:")
        ):
            raise ValueError("Input is a playlist. Export one local video instead.")
    cap = cv.VideoCapture(str(path.resolve()))
    if not cap.isOpened():
        raise ValueError(
            "Cannot decode this file. Export a local H.264 MP4 and try again."
        )
    try:
        cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 1)
        size = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)) * int(
            cap.get(cv.CAP_PROP_FRAME_HEIGHT)
        )
        if size > 35000000:
            raise ValueError("Use a local export at 8K or smaller.")
        for _ in range(start):
            if not cap.grab():
                return
        for i in range(n):
            ok, im = cap.read()
            if not ok:
                return
            yield i, im
    finally:
        cap.release()


def check_box(box, shape):
    h, w = shape[:2]
    if box is None:
        return 0, 0, w, h
    x, y, bw, bh = box
    if min(x, y) < 0 or min(bw, bh) < 24 or x + bw > w or y + bh > h:
        raise ValueError(
            f"Crop must fit the {w} x {h} frame and be at least 24 px on both sides."
        )
    return box


def extract(im, box):
    x, y, w, h = box
    return im[y : y + h, x : x + w]


def inspect_video(path, start, n, box=None, anchor=None, auto_crop=True):
    seen = []
    samples = {}
    shots = [0]
    prev = None
    shape = None
    for i, im in frames(path, start, n):
        if i == 0:
            shape = im.shape[:2]
            crop = check_box(box, shape)
        if im.shape[:2] != shape:
            break
        region = extract(im, crop)
        thumb = cv.resize(region, (96, 96), interpolation=cv.INTER_AREA)
        if prev is not None:
            diff = cv.absdiff(thumb, prev).astype(np.float32).mean(axis=2)
            if diff.mean() > 36 and (diff > 35).mean() > 0.34:
                shots.append(i)
        prev = thumb
        # Limit the survey to a modest number of grid searches even for quick cuts.
        if i % max(5, n // 12) == 0 or (i == shots[-1] and len(samples) < 20):
            samples[i] = find_grid(region)
        seen.append(
            cv.resize(
                im,
                (
                    max(2, round(im.shape[1] * 200 / max(shape))),
                    max(2, round(im.shape[0] * 200 / max(shape))),
                ),
                interpolation=cv.INTER_AREA,
            )
            if (i in samples)
            else None
        )
    if len(seen) < 6:
        raise ValueError(
            "Need six readable frames. Try an earlier start or a longer clip."
        )
    shots.append(len(seen))
    choices = []
    for a, b in zip(shots, shots[1:]):
        if b - a < 6 or (anchor is not None and not a <= anchor < b):
            continue
        grid_samples = [(i, g) for i, g in samples.items() if a <= i < b and g]
        picked = None
        if grid_samples:
            best = max(
                grid_samples,
                key=lambda row: sum(
                    1
                    for _, g in grid_samples
                    if abs(g["pitch"] / row[1]["pitch"] - 1) < 0.035
                ),
            )
            close = [
                (i, g)
                for i, g in grid_samples
                if abs(g["pitch"] / best[1]["pitch"] - 1) < 0.035
            ]
            picked = min(close, key=lambda r: abs(r[0] - (a + b - 1) / 2))[1]
        choices.append(
            ((b - a) * (1 + min(4, len(grid_samples))), a, b, picked, grid_samples)
        )
    if not choices:
        if anchor is not None:
            raise ValueError(
                "Anchor is outside a readable six-frame shot. Check the window."
            )
        raise ValueError("No continuous six-frame shot. Select a steadier segment.")
    _, a, b, grid, matches = max(choices, key=lambda r: r[0])
    x0, y0, w, h = crop
    if grid:
        c = grid["pitch"]
        if not box and auto_crop:
            # Include room around the masked region, keeping original coordinates.
            xa, ya, xb, yb = grid["region"]
            x0 = max(0, int(xa - 1.28 * c))
            y0 = max(0, int(ya - 1.36 * c))
            x1 = min(w, math.ceil(xb + 1.28 * c))
            y1 = min(h, math.ceil(yb + 1.36 * c))
            w = x1 - x0
            h = y1 - y0
        grid["origin"] = [
            float((orig + coord - off) % c)
            for orig, coord, off in zip(grid["origin"], crop[:2], (x0, y0))
        ]
    survey = dict(
        decoded=len(seen),
        dimensions=[shape[1], shape[0]],
        window_start=start,
        cuts=[start + i for i in shots[1:-1]],
        start=start + a,
        frames=b - a,
        box=[x0, y0, w, h],
        grid=grid,
        grids_seen=len(matches),
        samples=[start + i for i in samples],
    )
    return survey, [(start + i, im) for i, im in enumerate(seen) if im is not None]


def contact(survey, images):
    cols = min(4, len(images))
    tw, th = 219, 244
    result = np.zeros((math.ceil(len(images) / cols) * th, cols * tw, 3), np.uint8)
    result[:] = (29, 23, 16)
    x, y, w, h = survey["box"]
    W, H = survey["dimensions"]
    for j, (i, im) in enumerate(images):
        bh, bw = im.shape[:2]
        left = (j % cols) * tw + (tw - bw) // 2
        top = (j // cols) * th + (205 - bh) // 2 + 5
        result[top : top + bh, left : left + bw] = im
        color = (
            (207, 240, 122)
            if survey["start"] <= i < survey["start"] + survey["frames"]
            else (158, 151, 145)
        )
        cv.rectangle(
            result,
            (left + round(x * bw / W), top + round(y * bh / H)),
            (left + round((x + w) * bw / W) - 1, top + round((y + h) * bh / H) - 1),
            color,
            1,
            cv.LINE_AA,
        )
        cv.putText(
            result,
            "#" + str(i),
            (left, th * (j // cols) + 230),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv.LINE_AA,
        )
    return result
