"""RIFE v4.25 (PyTorch, CUDA) on a Modal GPU: convert a clip to 30 fps at REAL speed (never slowed). Returns a CRF 12 mp4 (Rec.709 in and out, v5).

  modal run modal_rife30.py --clip IN.mp4 --out OUT_30fps.mp4      (add --check for a 2-frame GPU test)
Run with the toolkit's modal.exe and PYTHONIOENCODING=utf-8. Cost: a T4/L4/A10 for a minute or two, cents.

Why not rife-ncnn-vulkan: on Modal its Vulkan sees only "llvmpipe" (a CPU renderer), so it crawled for 20+ min
and looked like a hang. PyTorch uses the NVIDIA GPU directly.
Code: github.com/hzwer/Practical-RIFE (MIT). Weights: hf.co/MonsterMMORPG/Practical-RIFE train_log (v4.25).
"""
import modal, os, subprocess, time

image = (modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "numpy<2", "huggingface_hub==0.25.2")
    .run_commands(
        "git clone --depth 1 https://github.com/hzwer/Practical-RIFE /rife",
        "python -c \"from huggingface_hub import snapshot_download as s; s('MonsterMMORPG/Practical-RIFE', local_dir='/rife', allow_patterns=['train_log/*.py','train_log/flownet.pkl'])\""))
app = modal.App("ambient-rife30", image=image)

# A single GPU type can queue for 20+ min when Modal has no capacity; take whichever is free.
@app.function(gpu=["T4", "L4", "A10G", "L40S"], timeout=1200)
def rife30(clip: bytes, check: bool = False) -> bytes:
    import sys, numpy as np, torch, torch.nn.functional as F
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:.0f}s] {m}", flush=True)
    os.chdir("/rife"); sys.path.insert(0, "/rife")
    from train_log.RIFE_HDv3 import Model
    model = Model(); model.load_model("train_log", -1); model.eval(); model.device()
    log(f"model {model.version} on {torch.cuda.get_device_name(0)}")
    open("/tmp/c.mp4", "wb").write(clip)
    p = subprocess.run("ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 /tmp/c.mp4",
                       shell=True, capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(p[0]), int(p[1]); n, d = p[2].split("/"); fps = float(n) / float(d)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/tmp/c.mp4", "-vf", f"scale={w}:{h}:in_color_matrix=bt709:in_range=tv", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if check: fr = fr[:2]
    log(f"{len(fr)} frames {w}x{h} at {fps:.3f} fps")
    ph, pw = ((h - 1) // 64 + 1) * 64, ((w - 1) // 64 + 1) * 64
    ten = lambda a: F.pad(torch.from_numpy(a.copy()).cuda().permute(2, 0, 1)[None].float() / 255., (0, pw - w, 0, ph - h))
    n_out = 2 if check else int(round(len(fr) * 30 / fps))
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-r", "30", "/tmp/out.mp4"], stdin=subprocess.PIPE)
    with torch.no_grad():
        for k in range(n_out):
            t = k * fps / 30 if not check else 0.5; i = int(t); a = t - i
            if a < 1e-4 or i >= len(fr) - 1:
                out = fr[min(i, len(fr) - 1)]
            else:  # real-time position k/30 s lies between source frames i and i+1
                m = model.inference(ten(fr[i]), ten(fr[i + 1]), a)
                out = (m[0, :, :h, :w].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            enc.stdin.write(out.tobytes())
    enc.stdin.close(); enc.wait()
    log(f"wrote {n_out} frames at 30 fps")
    return b"OK" if check else open("/tmp/out.mp4", "rb").read()

@app.local_entrypoint()
def main(clip: str, out: str = "out_30fps.mp4", check: bool = False):
    t = time.time()
    data = rife30.remote(open(clip, "rb").read(), check)
    print(f"total {time.time() - t:.0f}s from submit to result (includes any GPU queue)")
    if check: print("GPU CHECK OK"); return
    open(out, "wb").write(data); print("saved", out, len(data))
