# Blur Self-Test

How much of your video survives pixelation? Drag a slider between a single frame and an estimate built from many frames. Switch to **Check** to see which shapes appear in two separate groups of frames.

## Install

Copy this line and send it to your agent.

```text
Install this skill from https://github.com/AKCodez/blur-self-test
```

[Download the skill ZIP](https://github.com/AKCodez/blur-self-test/releases/latest/download/blur-self-test.zip) · [Download the interactive demo](https://github.com/AKCodez/blur-self-test/releases/latest/download/blur-self-test-demo.html)

## Try it

Open a new chat, choose GPT-6.3 Astra if available, and attach a short video of yourself or a willing participant. Your agent needs local Python access.

> $blur-self-test Test my pixelated video. Give me the before-and-after slider and tell me which details hold up in both checks.

No video handy? Ask your agent to **run the built-in demo**. It uses 64 pixelated views of a moving robot. You can also download the demo above and open it in a browser.

[![Blur Self-Test showing the estimate on the left and the pixelated synthetic robot on the right](assets/demo.jpg)](https://github.com/AKCodez/blur-self-test/releases/latest/download/blur-self-test-demo.html)

## What the result means

The local script looks for a mosaic grid, lines up frames and estimates colors from the blocks. For smooth blur it averages aligned frames. Slight motion helps. Repeated frames, a changing pose or a solid cover can leave little to work with.

Open `comparison.html` locally. It embeds the images, so keep the file private. The measurements run on your machine. Your chat app may handle attachments separately.

You can ask an agent with an image editor to make an **optional AI approximation** from the saved estimate, then compare it with a real camera frame. Generated features are guesses. Resemblance cannot establish identity.

<details>
<summary>Run the demo yourself with Python 3.10+</summary>

From this repository in a virtual environment, run

```sh
python -m pip install -r blur-self-test/scripts/requirements.txt
python blur-self-test/scripts/blur_test.py --demo --out ../blur-demo
```

Open `../blur-demo/comparison.html`. Use a fresh folder for each run. See [controls and examples](blur-self-test/references/controls.md) for picking a crop, testing a different shot and adding a camera comparison.

Run `python tests/smoke.py` to check the demo, video decoding, shot selection, smooth blur, repeated frames and file integrity with synthetic inputs.
</details>
