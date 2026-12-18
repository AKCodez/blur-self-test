# Controls and examples

Run from the folder containing `SKILL.md`. Replace paths with actual local paths. Choose a different private folder for each new run.

## No footage needed

```sh
python scripts/blur_test.py --demo --out "/private/path/demo"
```

This generates 64 pixelated views of a moving calibration target. Only the pixelated views enter the fit. The demo does not use an image generator.

## Pick a different moment

```sh
python scripts/blur_test.py "clip.mov" --inspect --start 90 --frames 120 --out "/private/path/survey"
```

`overview.jpg` shows sampled frames with a proposed box. `survey.json` gives display-oriented dimensions, the source frame range, likely cuts and the detected grid. Look at the actual frames when choosing among several regions. The survey can include sensitive areas beyond the test box. Scanning a new window starts decoding at the beginning to preserve frame indices.

```sh
python scripts/blur_test.py "clip.mov" --start 90 --frames 90 --anchor 44 --box 160,320,480,552 --cell 24 --origin 4,8 --out "/private/path/mosaic"
python scripts/blur_test.py "soft.mp4" --box 90,120,440,480 --cell 0 --out "/private/path/soft"
```

- `--start` is the first source frame, starting at zero. `--frames` is a search window of 6 to 240 frames. A cut or the end of the file may shorten it. `--anchor` counts from the requested start. In the example it selects frame 134. Without an anchor the middle of the selected shot is used.
- `--box` is left, top, width, height in oriented source pixels. Include the redaction and a narrow margin. A supplied box disables automatic cropping. A manual cell size without a box uses the full frame.
- `--cell` is the distance between repeated mosaic boundaries in source pixels. Fractions work. For `--origin 4,8`, one vertical boundary is 4 px from the crop's left and one horizontal boundary is 8 px from its top. If omitted, a matching detected phase or zero is used. Avoid applying one grid to faces where the grid moves or scales. Choose a shorter interval or report unreliable results.
- Use `--cell 0` for real smooth blur. Check the output visually. The script reduces large crops for memory and records the scale. Neither mode reads audio or finds an identity.

## Compare after the estimate

```sh
python scripts/compare_ai.py "/private/path/mosaic" "generated.png"
python scripts/compare_ai.py "/private/path/mosaic" "clean.jpg" --camera
python scripts/compare_ai.py "/private/path/mosaic" "clean.mov" --camera --frame 27 --box 160,320,480,552
```

Use one camera command per run. The files are `ai-comparison.html` and `camera-comparison.html`. The helper only displays existing imagery. It checks the measurement image hashes and aspect ratios before writing. Use a clean frame or crop at the same aspect ratio as the estimate. Adjust the camera crop, never stretch a face to improve the match. Keep a camera reference out of the generation request.

The original result stays intact. For a repeat comparison with another reference, copy the evidence files and report to a new private folder and run the helper there.
