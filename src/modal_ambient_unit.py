"""All the slow ambient frame work on Modal (v5: MAIN only, no LOGO); the local PC only copy-joins and muxes the music afterward.

  modal run modal_ambient_unit.py --clip <RunComfy URL or local file> --outdir DIR [--blend 5 --trim 12 --fix auto --dissolve 2]

A URL goes straight from RunComfy to Modal without touching the local PC. Runs: RIFE to 30 fps (a clip retimed to fps*S for a clean
slowdown gets its in-between frames here) -> glitch fix -> blend -> trim -> 2 s dissolve loop -> Gyre-spec encode. Writes unit.mp4.
Reuses the functions in ambient_gyre.py so there is still one standard. Cost: GPU and 8 cores for about 2-3 minutes, cents.
"""
import modal, os, subprocess, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "numpy<2", "huggingface_hub==0.25.2", "opencv-python-headless==4.10.0.84")
    .run_commands(
        "git clone --depth 1 https://github.com/hzwer/Practical-RIFE /rife",
        "python -c \"from huggingface_hub import snapshot_download as s; s('MonsterMMORPG/Practical-RIFE', local_dir='/rife', allow_patterns=['train_log/*.py','train_log/flownet.pkl'])\"")
    .add_local_file(os.path.join(HERE, "ambient_gyre.py"), "/app/ambient_gyre.py")
    .add_local_file(os.path.join(HERE, "ambient_paths.py"), "/app/ambient_paths.py"))
app = modal.App("ambient-unit", image=image)


@app.function(gpu=["T4", "L4", "A10G", "L40S"], cpu=8.0, memory=32768, timeout=1800)
def make(clip, fix: str, blend: int, trim: int, dissolve: float) -> dict:
    import sys, numpy as np, torch, torch.nn.functional as F
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:.0f}s] {m}", flush=True)
    sys.path.insert(0, "/app"); import ambient_gyre as g
    os.chdir("/rife"); sys.path.insert(0, "/rife")
    from train_log.RIFE_HDv3 import Model
    model = Model(); model.load_model("train_log", -1); model.eval(); model.device()
    log(f"model on {torch.cuda.get_device_name(0)}")
    if isinstance(clip, str): urllib.request.urlretrieve(clip, "/tmp/c.mp4")
    else: open("/tmp/c.mp4", "wb").write(clip)
    p = subprocess.run("ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 /tmp/c.mp4",
                       shell=True, capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(p[0]), int(p[1]); n, d = p[2].split("/"); fps = float(n) / float(d)
    if abs(w / h - 16 / 9) > 0.02: raise SystemExit("STOP: clip is not 16:9. Never crop or pad; ask the owner to re-render.")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/tmp/c.mp4", "-vf", f"scale={w}:{h}:{g.DEC}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3); del raw
    log(f"{len(fr)} frames {w}x{h} at {fps:.3f} fps")
    ph, pw = ((h - 1) // 64 + 1) * 64, ((w - 1) // 64 + 1) * 64
    ten = lambda a: F.pad(torch.from_numpy(a.copy()).cuda().permute(2, 0, 1)[None].float() / 255., (0, pw - w, 0, ph - h))
    def between(a, b, t):
        with torch.no_grad(): m = model.inference(ten(a), ten(b), t)
        return (m[0, :, :h, :w].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    # Real-time resampling to 30 fps: output frame k sits at k/30 s; RIFE draws it between the two source frames around it.
    fs = []
    for k in range(int(round(len(fr) * 30 / fps))):
        t = k * fps / 30; i = int(t); a = t - i
        fs.append(fr[min(i, len(fr) - 1)] if a < 1e-4 or i >= len(fr) - 1 else between(fr[i], fr[i + 1], a))
    del fr; log(f"{len(fs)} frames at 30 fps")
    bad = g.check(fs)[0] if fix == "auto" else [int(x) for x in fix.split(",") if x]
    bad = [b for b in bad if trim <= b < len(fs) - trim and 0 < b < len(fs) - 1]
    for b in bad: fs[b] = between(fs[b - 1], fs[b + 1], 0.5)
    log(f"glitch frames fixed: {bad}")
    fs = [g.cv2.resize(f[..., ::-1].copy(), (g.W, g.H), interpolation=g.cv2.INTER_AREA) for f in fs]
    if blend > 1: fs = g.blend_frames(fs, blend)
    if trim: fs = fs[trim:-trim]
    unit = g.make_unit(fs, dissolve); U = len(unit); del fs
    log("frames ready, encoding")
    g.enc("/tmp/unit.mp4", unit); out = {"unit.mp4": open("/tmp/unit.mp4", "rb").read()}
    log(f"done, unit {U} frames, {len(out['unit.mp4'])} bytes, {g.vkbps('/tmp/unit.mp4'):.0f} kbps")
    return out


@app.local_entrypoint()
def main(clip: str, outdir: str, fix: str = "auto", blend: int = 0, trim: int = 0, dissolve: float = 2.0):
    t = time.time()
    src = clip if clip.startswith("http") else open(clip, "rb").read()
    out = make.remote(src, fix, blend, trim, dissolve)
    os.makedirs(outdir, exist_ok=True)
    for name, data in out.items():
        open(os.path.join(outdir, name), "wb").write(data); print("saved", name, len(data))
    print(f"total {time.time() - t:.0f}s from submit to result (includes any GPU queue)")
