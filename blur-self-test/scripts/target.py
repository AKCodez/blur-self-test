"""Procedural calibration tile. No trained model or bundled video."""

import math

import cv2 as cv
import numpy as np


def target():
    side = 432
    y, x = np.indices((side, side), dtype=np.float32)
    glow = np.exp(-((x - 209) ** 2 + (y - 185) ** 2) / 36000)
    im = np.stack([45 + 76 * glow, 29 + 72 * glow, 15 + 18 * glow], axis=-1).astype(
        np.uint8
    )

    def color(s):
        return tuple(bytes.fromhex(s)[::-1])

    cyan = "7cf2df"
    peach = "ff9362"
    ink = "0a2434"
    ivory = "fff1c6"
    steel = "357893"

    def line(a, b, tint, width=4):
        cv.line(im, a, b, color(tint), width, cv.LINE_AA)

    def dot(x, y, r, tint):
        cv.circle(im, (x, y), r, color(tint), -1, cv.LINE_AA)

    def rounded(x1, y1, x2, y2, r, tint):
        cv.rectangle(im, (x1 + r, y1), (x2 - r, y2), color(tint), -1)
        cv.rectangle(im, (x1, y1 + r), (x2, y2 - r), color(tint), -1)
        for x in (x1 + r, x2 - r):
            for y in (y1 + r, y2 - r):
                dot(x, y, r, tint)

    # A few deliberately small marks make the limits of interpolation visible.
    for j in range(8):
        line((63 + j * 44, 365), (63 + j * 44, 381 if j % 2 else 388), steel, 4)
    for i in (0, 1):
        for j in (0, 1):
            xx = 48 + i * 336
            yy = 49 + j * 334
            line((xx, yy), (xx + (1 - 2 * i) * 24, yy), cyan, 3)
            line((xx, yy), (xx, yy + (1 - 2 * j) * 24), cyan, 3)
    line((215, 133), (215, 66), ink, 17)
    line((215, 133), (215, 66), ivory, 8)
    dot(215, 67, 24, ink)
    dot(215, 66, 18, peach)
    dot(209, 61, 5, ivory)
    rounded(54, 174, 378, 273, 21, ink)
    rounded(61, 184, 371, 258, 15, peach)
    rounded(87, 104, 345, 340, 59, ink)
    rounded(95, 110, 337, 330, 49, steel)
    rounded(95, 110, 337, 310, 49, cyan)
    rounded(111, 135, 321, 283, 43, ink)
    for cx, cy in [(166, 195), (266, 195)]:
        dot(cx, cy, 26, ivory)
        dot(cx, cy, 15, peach)
        dot(cx - 5, cy - 6, 7, ink)
    cv.ellipse(im, (216, 227), (42, 27), 0, 10, 169, color(cyan), 10, cv.LINE_AA)
    for j in range(4):
        dot(192 + j * 16, 297, 4, ink)
    return im


def synthetic(n=64, mode="mosaic"):
    a = target()
    for i in range(n):
        m = np.float32(
            [[1, 0, 15 * math.sin(i * 0.243)], [0, 1, 16 * math.cos(i * 0.176)]]
        )
        b = cv.warpAffine(a, m, (432, 432), borderMode=cv.BORDER_REFLECT)
        if mode == "soft":
            yield cv.GaussianBlur(b, (0, 0), 5)
        elif mode == "clean":
            yield b
        else:
            tiny = cv.resize(b, (18, 18), interpolation=cv.INTER_AREA)
            yield cv.resize(tiny, (432, 432), interpolation=cv.INTER_NEAREST)
