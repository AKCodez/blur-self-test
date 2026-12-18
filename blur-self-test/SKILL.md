---
name: blur-self-test
description: "Test a blurred or pixelated video of yourself or a willing participant. Use for 'can AI unblur my face?', a BLUR challenge, comparing a mosaic with an estimate from many frames, or checking a redacted export. Make a local before/after slider, check consistency, and optionally compare a separate AI guess or a real camera reference."
---

# Blur Self-Test

Find what survives in **this clip**. For a person, use the user's own recording or a test with a willing participant. A synthetic test is available without a video. Do not identify a person or infer identity from resemblance. Keep the original, any estimate, generated imagery and clean camera material separate.

## Start with the video

Use the attached file or supplied path. The local helper reads only video frames. If input is missing, ask for the clip or run the demo when the user wants to try the tool. Never require a reference photo to start. If only a video viewer is available, review the visible frames, state that no numerical fit ran, and provide the local command. Do not invent a slider, frame count or model selection.

Resolve the commands below relative to this skill directory. Use Python 3.10+ with `scripts/requirements.txt` in a private environment. Install missing packages with the same interpreter via `python -m pip install -r scripts/requirements.txt`. Choose new, private output folders outside the installed skill and repository. All HTML results embed private images. Keep footage local unless the user requests a specific transfer.

```sh
python scripts/blur_test.py "clip.mp4" --out "/private/path/result"
```

The default survey reads up to 150 frames, separates likely cuts, looks for a regular square grid and suggests a crop. It fits a smooth color field to aligned block measurements. Without a reliable grid it averages aligned frames. This second method can reduce noise in soft blur. It cannot restore a solid cover. If the region is opaque, explain that and stop the reconstruction.

**Check the chosen region.** Inspect `source.png`, `estimate.png`, any split checks and `report.json`. If the crop, blur type or shot is wrong, adjust it and rerun in a new directory. Avoid unrelated text, borders, transitions and bystanders. Prefer a consistent angle with slight movement. For later footage, multiple targets or an uncertain grid, read [the controls](references/controls.md). Use the original export for measurement. Never pre-sharpen it with AI.

## Return the comparison

- Link the standalone `comparison.html` and the estimate. Mention the selected frames, how many aligned, how many distinct crops contributed, and what both checks actually show. Avoid unsupported detail. A face shape may be visible while eyes, lines or texture remain uncertain.
- The Check tab uses disjoint groups of distinct crops, aligned against one anchor. Agreement measures consistency. Both can share the same mistake. Report how much of the crop both checks cover. Sparse mosaic regions blend back into the source, so agreement there adds no evidence. If the groups disagree, the crop drifts, or the footage repeats, name that limitation. A status of **Inconclusive** means the estimate is an unchanged copy.
- Where available, `prediction_check` compares errors on block colors withheld from fitting. Lower is better. Neither this nor split difference measures identity or proves that blur is reversible in general. If asked about safer publishing, suggest opaque replacement or removal, then inspect the exported edges, reflections and audio.

## Optional second step

Save the evidence run **before** looking at a clean reference. If the user requests an AI reconstruction, explain that it is a visual guess. Use the available image editor with only `estimate.png` as the visual reference. Keep the pose, crop, aspect ratio and lighting. Save a separate image. Do not pass private media to a third-party service without authorization. If no editor is available, return the evidence run and say where generation stopped.

For the second slider, use [the comparison commands](references/controls.md). The viewer places the source descriptions outside the image. Keep AI details explicitly unverified in the response. For a real comparison, add the user's supplied camera frame afterward. A clean frame is a comparison, never an output of reconstruction.
