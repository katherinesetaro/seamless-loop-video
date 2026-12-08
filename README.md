# seamless-loop-video

A production system that converts short AI-generated scenes into seamless, stream-ready video, with automated compliance testing before release.

**Commercial application:** long-form ambient programming for [BF Beauty Studio](https://www.youtube.com/@bfbeautystudio), a monetized YouTube channel with approximately 10,000 subscribers.

**Status:** in production. Tested on Windows 11 with Python 3.11+, FFmpeg and OpenCV. GPU workloads run on [Modal](https://modal.com). Reported results come from production build logs.

## Production stack

| Function | In production | Evaluated, experimental or fallback |
|---|---|---|
| Scene generation | Higgsfield (Wan 3.0) | Kling and MiniMax (evaluated); LTX and Wan2GP on Modal (experimental); RunComfy and Kie (fallback) |
| Music | Stable Audio 3.0, licensed and original audio files | ACE-Step 1.5 |
| Frame interpolation | RIFE v4.25 | |
| Stem separation | Demucs htdemucs_ft | |
| Upscaling | | Real-ESRGAN x4plus (reference only) |
| Loop and media engineering | OpenCV DIS optical flow, FFmpeg | |
| Development environment | Claude Code | |

## Engineering challenge

AI video models return short clips whose last frame does not match the first. A plain crossfade double-exposes the mismatch, so fine detail loses sharpness on every loop. Re-encoding a long file is slow and reduces quality. A streaming service also rejects files whose keyframes are more than 4 s apart.

## Pipeline

| Step | Script | What happens |
|---|---|---|
| 1. Intake | `src/ambient_one.py` | Checks the clip is real 1920x1080 at 30 fps, not an upscaled 480p render (PSNR test), and measures object drift between the first and last frame with optical flow. Drift over 25 px stops the run (floating objects that never return cannot loop cleanly). |
| 2. Sharp loop | `src/flow_loop.py` | Optical-flow aligned crossfade (OpenCV DIS): each fade frame warps the tail toward the head and the head toward the tail before blending, so detail stays sharp. Options: a water mask (plain blend where flow is unreliable) and a forward/backward flow check (falls back to a blend where flow disagrees, e.g. sun glitter). Encodes with a 2 s GOP so the unit can be concat-copied to any length without re-encoding. |
| 3. Stream file | `src/stream_from_loop.py` | Repeats whole loop units by stream copy (never re-encoded), adds two songs with an equal-power crossfade, loudness-normalises to a target LUFS, and makes song 2 ring out over the start so the stream's wrap-around is continuous. Writes a 19 s check clip of the wrap. |
| 4. Spec gate | `src/gyrespec.py`, `scripts/verify-gyre-spec.sh` | Whole-file audit: H.264 High/Main, 1920x1080, yuv420p, 30/1 constant frame rate on every frame, keyframe on frame 0, keyframe gap at most 4 s, total bitrate at most 6000 kbps, AAC 44.1 kHz stereo, audio length = video length, faststart. Reports full compliance or each failed requirement. |
| 5. QA measurements | `src/ambient_qa.py` | Colour shift against the source clip (green-share change over 3% fails), loop-join jump against the clip's normal frame-to-frame step, sharpness dip in the join, true 1080 check, music level. Writes full-resolution PNGs for visual review. Metrics alone do not approve a release. |
| Full build | `src/ambient_gyre.py` | The original consolidated build (`go`, `check`, `speedtest`, `gradesheet`, `build`, `regrade`): clean slow-down speeds only (30 / (fps x S) must be a whole number), colour grades in `src/grades/`, dissolve loop, spec gate. |

GPU workloads on Modal:

| Script | Model | Use |
|---|---|---|
| `src/modal_rife30.py` | RIFE v4.25 (PyTorch, CUDA) | Converts a clip to 30 fps at real speed. PyTorch was used because rife-ncnn-vulkan only saw a CPU renderer on Modal. |
| `src/modal_ambient_unit.py` | RIFE + the build functions | Runs the frame work for a whole loop unit on Modal; a clip URL goes straight to Modal without local transfer. |
| `src/modal_demucs.py` | Demucs htdemucs_ft | Splits a music track into stems (used to remove drums and bass from an ambient track). |
| `src/modal_esrgan_video.py` | Real-ESRGAN x4plus | Upscales a 480p clip to 1920x1080. Retained for reference: output met every metric but not the visual standard, which established the visual review in step 5. |

## Production results

- Optical-flow loop vs plain crossfade on the same clip: worst-frame sharpness of the left trees 8.9 (flow) vs 7.4 (plain fade) vs 10.0 in the clip's own frames. Processing takes about 5 minutes on a standard workstation CPU.
- A plain swscale round trip was found to shift colour on every loop built before the fix (about 1.5 luma, +14 to 18% measured saturation). Fixed with accurate swscale flags and no colour tags.
- A stream file was rejected by the streaming service for an 8.7 s keyframe gap. The encoder now uses a 60-frame GOP and the gate fails any gap over 4 s.
- Drift test calibrated on two clips: 9 px looped cleanly; 37 px (floating candles) doubled at every join and was stopped in 22 s, before any build time was spent.

## Usage

```bash
pip install -r requirements.txt     # plus FFmpeg on PATH; Modal CLI only for the GPU helpers
export AMBIENT_ROOT=/path/to/your/work/folder

python -I -u src/ambient_one.py clip.mp4 song1.mp3 [song2.mp3] --name MyScene --out ./out
python -I src/gyrespec.py ./out/MAIN-MyScene.mp4

# GPU helpers
modal run src/modal_rife30.py --clip in.mp4 --out out_30fps.mp4
modal run src/modal_demucs.py --src music.wav --outdir stems/
```

Set `MODAL_BIN` if the Modal CLI is not on PATH.

## Engineering standards

- Motion is never slowed by frame blending; only exact interpolation ratios are used.
- Finished long-form files are never re-encoded; loop units are stream-copied.
- Release requires both measured compliance and visual review.
- Intake checks run before GPU or build time is committed.

## Third-party components

| Component | License | Used for |
|---|---|---|
| [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (weights v4.25 via Hugging Face) | MIT | frame interpolation |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | upscaling (reference only) |
| [Demucs](https://github.com/facebookresearch/demucs) | MIT | stem separation |
| [OpenCV](https://opencv.org) | Apache-2.0 | optical flow (DIS), image checks |
| [FFmpeg](https://ffmpeg.org) | LGPL/GPL | decode, encode, mux |
| [Modal](https://modal.com) | service | serverless GPU |

Model weights are downloaded from their original sources at run time; none are redistributed here.

## License

MIT for the code in this repository. See [LICENSE](LICENSE).
