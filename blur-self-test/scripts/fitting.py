"""CPU-only multi-frame estimates. No clean reference or pretrained weights."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from survey import bounds, measure


def register(images, anchor, cell, origin):
    """ECC maps anchor coordinates to the observed frame. Return the inverse."""
    h, w = images[anchor].shape[:2]
    scale = min(1.0, 286 / max(h, w))
    sw, sh = round(w * scale), round(h * scale)
    if min(sw, sh) < 18:
        raise ValueError("Select a less elongated crop for registration.")

    def gray(im):
        b = cv.resize(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY), (sw, sh), interpolation=cv.INTER_AREA
        )
        return cv.GaussianBlur(b, (0, 0), max(1.2, scale * cell * 0.52))

    ref = gray(images[anchor])
    if float(ref.std()) < 2.5:
        raise ValueError(
            "Too little contrast to register. A solid cover contains no visible samples of the scene behind it."
        )
    mask = np.zeros_like(ref)
    mask[sh // 9 : sh - sh // 9, sw // 9 : sw - sw // 9] = 255
    # Smaller margins keep logos, captions and the edges from driving alignment.
    if cell:
        located = measure(images[anchor], cell, origin)
        if located is not None:
            x0, y0, x1, y1 = located["region"]
            margin = max(2, cell * 0.33)
            out = np.zeros_like(mask)
            out[
                max(0, round((y0 + margin) * scale)) : round((y1 - margin) * scale),
                max(0, round((x0 + margin) * scale)) : round((x1 - margin) * scale),
            ] = 255
            if out.sum() > 0.18 * mask.sum():
                # Center the initial fit on the part that moves with the target.
                mask[:] = 0
                cv.ellipse(
                    mask,
                    (round((x1 + x0) * scale * 0.5), round((y0 + y1) * scale * 0.5)),
                    (round((x1 - x0) * scale * 0.31), round((y1 - y0) * scale * 0.4)),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )
    rule = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 52, 1e-5)
    seen = {}
    center = np.array([w / 2, h / 2, 1])
    matches = []
    for i in [anchor] + [j for j in range(len(images)) if j != anchor]:
        im = images[i]
        key = hashlib.sha256(np.ascontiguousarray(im)).digest()
        if key in seen:
            m = seen[key]
            if m is not None:
                matches.append((i, *m))
            continue
        seen[key] = None
        current = gray(im)
        for attempt in range(2):
            m = np.eye(2, 3, dtype=np.float32)
            cc = 1.0
            if i != anchor:
                try:
                    if attempt:
                        # A wider translation-only pass can bridge a gap across a block.
                        sigma = max(2.4, 0.85 * cell * scale)
                        a, b = [
                            cv.GaussianBlur(g, (0, 0), sigma) for g in [ref, current]
                        ]
                        _, m = cv.findTransformECC(
                            a, b, m, cv.MOTION_TRANSLATION, rule, None, 5
                        )
                    cc, m = cv.findTransformECC(
                        ref, current, m, cv.MOTION_EUCLIDEAN, rule, mask, 5
                    )
                except cv.error:
                    continue
            m[:, 2] /= scale
            d = np.linalg.norm(m @ center - center[:2])
            if (
                np.isfinite(m).all()
                and np.isfinite(cc)
                and cc >= 0.64
                and abs(m[0, 1]) <= 0.27
                and d <= 0.23 * min(w, h)
            ):
                break
        else:
            continue
        inv = cv.invertAffineTransform(m)
        seen[key] = (inv, float(min(cc, 1)), key)
        matches.append((i, *seen[key]))
    return sorted(matches, key=lambda e: e[0])


def soft(images, subset, anchor):
    h, w = images[anchor].shape[:2]
    total = np.zeros((h, w, 3), np.float32)
    mass = np.zeros((h, w), np.float32)
    ones = np.ones_like(mass)
    for i, inv, cc, _ in subset:
        total += cc * cv.warpAffine(images[i].astype(np.float32), inv, (w, h))
        mass += cc * cv.warpAffine(ones, inv, (w, h))
    used = mass > 0.01
    total[~used] = images[anchor][~used]
    total[used] /= mass[used, None]
    return np.rint(total).clip(0, 255).astype(np.uint8), used


@lru_cache(maxsize=5)
def penalty(rows, cols):
    def diff(n):
        return sparse.diags(
            [-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr"
        )

    v, h = diff(rows), diff(cols)
    lap = sparse.kronsum(h.T @ h, v.T @ v, format="csr")
    return lap @ lap + 0.08 * lap + sparse.eye(rows * cols, format="csr") * 1.0e-6


def sample_matrix(q, rows, cols, step):
    x, y = (q.reshape(-1, 2) / step).T
    x = x.clip(0, cols - 1.000001)
    y = y.clip(0, rows - 1.000001)
    i = x.astype(np.int32)
    j = y.astype(np.int32)
    dx = x - i
    dy = y - j
    k = j * cols + i
    vals = np.column_stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))
    ids = np.column_stack((k, k + 1, k + cols, k + cols + 1))
    return sparse.csr_matrix(
        (vals.ravel(), ids.ravel(), np.arange(0, 4 * k.size + 1, 4)),
        shape=(k.size, rows * cols),
    )


def fit(q, colors, weights, shape, step, lam, iters):
    h, w = shape
    rows, cols = math.ceil(h / step) + 1, math.ceil(w / step) + 1
    reg = penalty(rows, cols) * lam
    S = sample_matrix(q, rows, cols, step)
    values = colors.reshape(-1, 3)
    base = weights.ravel()
    wt = base
    for it in range(iters):
        lhs = S.multiply(wt[:, None]).T.tocsr()
        f = spsolve((lhs @ S + reg).tocsc(), lhs @ values)
        if it < iters - 1:
            diff = np.mean((S @ f - values) ** 2, axis=1)
            wt = base / np.sqrt(1 + diff / 19**2)
    return f.reshape(rows, cols, 3)


def predict(field, q, step):
    mat = sample_matrix(q, *field.shape[:2], step)
    return (mat @ field.reshape(-1, 3)).reshape(*q.shape[:-1], 3)


def motion(q, colors, wt, shape, cell, anchor_row):
    """Alternate a regularized common color field with small local affine corrections."""
    h, w = shape
    n = len(q)
    radial = np.sum(((q - [w * 0.5, h * 0.47]) / [w * 0.34, h * 0.39]) ** 2, axis=2)
    motion_w = wt * np.clip((1.22 - radial) * 2, 0.015, 1.0)
    if n < 4 or q.shape[1] < 14:
        return q
    # Normalized coordinates keep the penalty comparable at different resolutions.
    xy = (q - np.array([w * 0.5, h * 0.5])) / (np.array([w, h]) * 0.5)
    u, v = xy.transpose(2, 0, 1)
    B = np.stack([np.ones_like(u), u, v], axis=-1)
    control = np.zeros((n, 6))
    reg = np.array([0.21, 1.3, 1.3, 0.21, 1.3, 1.3]) * max(0.5, q.shape[1] / 160.0)

    def displaced(ctrl):
        return q + (B @ ctrl.reshape(n, 2, 3).transpose(0, 2, 1)) * cell * 0.24

    for level, reps, lam in [
        (0.88, 6, 0.16),
        (0.64, 5, 0.12),
        (0.43, 5, 0.14),
        (0.30, 3, 0.17),
    ]:
        spacing = max(cell * level, max(shape) / 80)
        for run in range(reps):
            p = displaced(control)
            surface = fit(p, colors, motion_w, shape, spacing, lam, 1 + (run == 2))
            dy, dx = np.gradient(surface, axis=(0, 1))
            err = colors - predict(surface, p, spacing)
            cx, cy = [
                predict(d, p, spacing).mean(axis=2) * cell * 0.24 / spacing
                for d in [dx, dy]
            ]
            J = np.concatenate((B * cx[..., None], B * cy[..., None]), axis=2)
            robust = motion_w / np.sqrt(1 + np.mean(err**2, axis=2) / 19**2)
            WJ = (J * robust[..., None]).transpose(0, 2, 1)
            H = WJ @ J + np.diag(reg * 52)
            g = (WJ @ err.mean(axis=2)[..., None])[..., 0] - control * reg * 30
            delta = np.linalg.solve(H, g[..., None])[..., 0]
            delta = delta.clip(-0.75, 0.75)
            control += 0.74 * delta
            if n >= 8:
                correction = control.copy()
                correction[:, [0, 3]] += q.mean(axis=1) / (cell * 0.24)
                control += 0.55 * (
                    gaussian_filter1d(correction, 1.36, axis=0, mode="nearest")
                    - correction
                )
            control[:, [0, 3]] = control[:, [0, 3]].clip(-4.5, 4.5)
            control[:, [1, 2, 4, 5]] = control[:, [1, 2, 4, 5]].clip(-1.7, 1.7)
            if anchor_row is not None:
                control[anchor_row] = 0
    return displaced(control)


def grid_data(images, matches, anchor, cell, origin):
    """Measure central block colors and estimate the footprint of the tiled region."""
    ref = images[anchor]
    h, w = ref.shape[:2]
    if w * h / cell**2 > 6200:
        raise ValueError(
            "More than 6,200 cells in this crop. Select a smaller test box."
        )
    xb = bounds(origin[0], cell, w)
    yb = bounds(origin[1], cell, h)
    if min(len(xb), len(yb)) < 4:
        raise ValueError(
            "Include at least three complete rows and columns of mosaic blocks."
        )
    x, y = np.meshgrid(xb[:-1] + cell / 2, yb[:-1] + cell / 2)
    # Recover in the tiled region only. Retain surrounding camera pixels as context.
    found = measure(ref, cell, origin)
    if found is None:
        mask = np.ones_like(x, dtype=bool)
    else:
        mask = found["mask"]
        # Restore smooth interior cells even if their edges have little contrast.
        mask = (
            cv.morphologyEx(
                mask.astype(np.uint8),
                cv.MORPH_CLOSE,
                np.ones((3, 3), np.uint8),
                borderType=cv.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)
            | mask
        )
        contours, _ = cv.findContours(
            mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        tmp = mask.astype(np.uint8)
        cv.drawContours(tmp, contours, -1, 1, -1)
        mask = tmp.astype(bool)
        # Textured hair, clothing, or scene edges just outside a redaction
        # must not be replaced by a smooth extension of the measured colors.
        gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY).astype(np.float32)
        inner = max(3, int(0.56 * cell))
        variance = (
            cv.blur(gray * gray, (inner, inner)) - cv.blur(gray, (inner, inner)) ** 2
        )
        sigma = np.sqrt(np.maximum(0, variance[y.astype(int), x.astype(int)]))
        limit = max(4.0, np.median(sigma[mask]) * 3.2)
        chosen = mask & (sigma <= limit)
        if chosen.sum() >= max(10, mask.sum() * 0.57):
            mask = chosen
    area = np.zeros((h, w), np.uint8)
    for iy, ix in zip(*np.where(mask)):
        area[
            max(0, round(yb[iy])) : round(yb[iy + 1]),
            max(0, round(xb[ix])) : round(xb[ix + 1]),
        ] = 1
    smooth = cv.GaussianBlur(area.astype(np.float32), (0, 0), max(1, cell * 0.32))
    mix = np.clip(smooth * 1.28, 0, 1)
    xt = x[mask]
    yt = y[mask]
    pts = np.stack((xt - 0.5, yt - 0.5, np.ones_like(xt)), axis=-1)
    side = max(1, int(cell * 0.36))
    if not side % 2:
        side += 1
    coords = []
    values = []
    for i, m, _, _ in matches:
        img = images[i]
        meas = cv.blur(img, (side, side))
        coords.append(pts @ m.T)
        values.append(
            meas[(yt - 0.5).round().astype(int), (xt - 0.5).round().astype(int)]
        )
    q = np.asarray(coords)
    colors = np.array(values, dtype=np.float64)
    # Robustly downweight samples from outside the crop or of inconsistent blocks.
    x, y = q.transpose(2, 0, 1)
    good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    weights = np.array([m[2] ** 4 for m in matches])[:, None] * good
    return q, colors, weights, mix, found is not None


def grid_fit(q, colors, wt, cell, ref, mix, anchor_row=None, refine=True):
    h, w = ref.shape[:2]
    step = max(cell / 5.2, max(h, w) / 126, (h * w / 10500) ** 0.5)
    if refine:
        q = motion(q, colors, wt, (h, w), cell, anchor_row)
    # Regularize more when we have fewer independent observations.
    lam = max(0.34, min(2.0, len(q) / 98)) * (cell / (step * 5.2)) ** 2
    # Discount outlying poses rather than taking every aligned view at face value.
    pre = fit(q, colors, wt, (h, w), step, lam, 2)
    residual = np.abs(predict(pre, q, step) - colors).mean(axis=2)
    err = np.sum(residual * wt, axis=1) / np.maximum(1.0, wt.sum(axis=1))
    if np.median(err) > 2:
        wt = wt * np.exp(-1.48 * ((err[:, None] / np.median(err)) ** 2 - 0.92)).clip(
            0.07, 1
        )
    f = fit(q, colors, wt, (h, w), step, lam * 0.76, 4)
    y, x = np.indices((h, w), dtype=np.float32)
    out = cv.remap(
        f.astype(np.float32),
        x / step,
        y / step,
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REPLICATE,
    )
    # Never show unconstrained extrapolation as recovered. Support is a mask,
    # not a face confidence score. Fade back to the source at the boundary.
    grid = np.ones((h, w), np.uint8)
    pos = np.rint(q[wt > 0]).astype(int)
    grid[pos[:, 1].clip(0, h - 1), pos[:, 0].clip(0, w - 1)] = 0
    dist = cv.distanceTransform(grid, cv.DIST_L2, 5)
    alpha = mix * np.clip((1.24 * cell - dist) / (0.48 * cell), 0, 1)
    out = ref + (out - ref) * alpha[..., None]
    return out.round().clip(0, 255).astype(np.uint8), alpha > 0.75


def evaluate_grid(q, colors, wt, shape, cell, anchor_row):
    """Prediction check on frames omitted from fitting, using ECC positions only."""
    n = len(q)
    if n < 12:
        return None
    val = np.arange(1, n, 5)
    val = val[val != anchor_row]
    train = np.setdiff1d(np.arange(n), val)
    pq = q[val]
    use = wt[val] > 0
    h, w = shape
    px, py = pq.transpose(2, 0, 1)
    use &= (px > cell) & (py > cell) & (px < w - cell) & (py < h - cell)
    if use.sum() < 10:
        return None
    step = max(cell / 4.7, max(shape) / 104)
    actual = colors[val][use]

    def error(ids):
        surface = fit(
            q[ids], colors[ids], wt[ids], shape, step, max(0.027, len(ids) * 0.013), 3
        )
        pred = predict(surface, pq, step)[use].clip(0, 255)
        return float(abs(pred - actual).mean())

    single = error([anchor_row])
    multi = error(train)
    return dict(
        held_out_frames=len(val),
        held_out_block_samples=int(use.sum()),
        single_frame_mae=round(single, 3),
        combined_mae=round(multi, 3),
        description="Mean absolute color error on block samples omitted from the fitted field, 0 to 255. Geometry uses the observed frames. Lower is better. This does not measure likeness.",
    )


def analyze(images, anchor, cell, origin, refine=True):
    matches = register(images, anchor, cell, origin)
    if len(matches) < 6:
        raise ValueError(
            "Fewer than six reliable alignments. Use a steadier shot or a tighter crop."
        )
    keys = {}
    for entry in matches:
        if entry[3] not in keys or entry[0] == anchor:
            keys[entry[3]] = entry
    unique = sorted(keys.values(), key=lambda m: m[0])
    distinct = len(unique)
    h, w = images[anchor].shape[:2]
    reference = images[anchor]
    center = np.array([w / 2, h / 2, 1.0])
    displacements = np.array(
        [np.linalg.norm(m @ center - center[:2]) for i, m, cc, key in unique]
    )
    move = float(np.percentile(displacements, 90))
    report = dict(
        accepted=len(matches),
        unique_crops=distinct,
        accepted_relative_frames=[int(m[0]) for m in matches],
        fit_relative_frames=[int(m[0]) for m in unique],
        motion_p90_px=round(move, 2),
        generated_detail=False,
        check_groups=[],
        notes=[],
    )
    notes = report["notes"]
    if distinct < 6:
        notes.append(
            "Fewer than six distinct crops. The estimate is the unchanged source. There is no independent split check."
        )
        report.update(
            status="Inconclusive",
            method="unchanged source",
            mean_absolute_split_difference_0_to_255=None,
        )
        return {"source": reference, "estimate": reference.copy()}, report
    if move < max(0.65, 0.048 * cell):
        notes.append(
            "Very little relative motion. Repeated views may add almost no new information."
        )
    if len(matches) < len(images) * 0.7:
        notes.append("Many frames did not align. Try a shorter shot.")
    ref_row = next(k for k, m in enumerate(unique) if m[0] == anchor)
    if cell:
        q, colors, wt, mix, validated = grid_data(images, unique, anchor, cell, origin)
        if not validated:
            notes.append(
                "Weak grid evidence at the selected anchor. Check spacing and origin."
            )
        report["method"] = (
            "robust block color fit" if refine else "fixed-motion block color fit"
        )
        report["block_samples_per_frame"] = int(q.shape[1])
        report["prediction_check"] = evaluate_grid(q, colors, wt, (h, w), cell, ref_row)
        vc = report["prediction_check"]
        if vc and (vc["combined_mae"] >= vc["single_frame_mae"] * 0.99):
            notes.append(
                "No clear improvement over one frame on held-out block colors."
            )
    else:
        report["method"] = "aligned average"
    paths = {"source": reference}
    support = []
    for label, ids in [
        ("estimate", np.arange(distinct)),
        ("check-a", np.arange(0, distinct, 2)),
        ("check-b", np.arange(1, distinct, 2)),
    ]:
        sub = [unique[i] for i in ids]
        if label != "estimate":
            report["check_groups"].append([int(i[0]) for i in sub])
        if cell:
            local = next((j for j, m in enumerate(sub) if m[0] == anchor), None)
            result, mask = grid_fit(
                q[ids],
                colors[ids],
                wt[ids],
                cell,
                reference,
                mix,
                local,
                refine and move >= cell * 0.045,
            )
        else:
            result, mask = soft(images, sub, anchor)
        paths[label] = result
        support.append(mask)
    overlap = support[1] & support[2]
    if not overlap.any():
        raise ValueError(
            "The two estimates have no common support. Choose another crop."
        )
    delta = float(cv.absdiff(paths["check-a"], paths["check-b"])[overlap].mean())
    report["mean_absolute_split_difference_0_to_255"] = round(delta, 2)
    report["compared_pixels"] = int(overlap.sum())
    if delta > 10:
        notes.append("The two subsets disagree. Check for changing pose or grid drift.")
    report["status"] = "Limited evidence" if notes else "Estimate ready"
    return paths, report
