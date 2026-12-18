"""Write standalone offline comparisons. Never send a frame to a service."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2 as cv


def png(image):
    ok, enc = cv.imencode(".png", image)
    if not ok:
        raise ValueError("Cannot encode comparison image.")
    return enc.tobytes()


def create(root, name, blob):
    with (root / name).open("xb") as f:
        f.write(blob)


def page(blobs, report, mode="test"):
    data = dict(
        mode=mode,
        report=report,
        images={
            k: "data:image/png;base64," + base64.b64encode(b).decode("ascii")
            for k, b in blobs.items()
        },
    )
    inline = (
        json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    return (
        Path(__file__)
        .with_name("viewer.html")
        .read_text(encoding="utf-8")
        .replace("/*DATA*/null", inline)
        .encode("utf-8")
    )


def write_result(root, pictures, report):
    blobs = {name: png(im) for name, im in pictures.items()}
    report["sha256"] = {
        name + ".png": hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()
    }
    html = page(blobs, report)
    root.mkdir(parents=True, exist_ok=True)
    for key, blob in blobs.items():
        create(root, key + ".png", blob)
    create(
        root,
        "report.json",
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode(),
    )
    create(root, "comparison.html", html)
