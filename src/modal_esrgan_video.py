"""Real-ESRGAN on a Modal GPU: rebuild real detail in a 480p (or CapCut-upscaled 480p) clip -> true-looking 1920x1080 30 fps.
Singing Bowls, 2026-11-29: the owner's Higgsfield renders cost $20+, so a 480p render is upscaled here for cents instead.

  modal run modal_esrgan_video.py --clip IN.mov --out OUT_1080.mp4 [--model general|photo] [--seconds 3]
The clip is first brought back to its real 854x480 (CapCut's bicubic upscale adds nothing), then x4 by the model,
then Lanczos down to 1920x1080. Output CRF 12, Rec.709. Weights: github.com/xinntao/Real-ESRGAN (BSD-3).
Run with the toolkit's modal.exe and PYTHONIOENCODING=utf-8.
"""
import modal, subprocess, time

W = {"general": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
     "photo": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"}
image = (modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install("setuptools<70", "wheel", "numpy>=1.24.0,<2.0", "torch==2.1.2", "torchvision==0.16.2")
    .pip_install("basicsr>=1.4.2", extra_options="--no-build-isolation")
    .pip_install("numpy>=1.24.0,<2.0", "realesrgan>=0.3.0", "opencv-python-headless>=4.8.0,<4.12", "requests")
    .run_commands("mkdir -p /w", "python -c \"import requests; [open(f'/w/{k}.pth','wb').write(requests.get(v).content) for k,v in "
                  + repr(W) + ".items()]\""))
app = modal.App("ambient-esrgan-video", image=image)

@app.function(gpu=["A10G", "L4", "L40S", "T4"], timeout=3600)
def up(clip: bytes, model: str = "general", seconds: float = 0) -> bytes:
    import numpy as np, torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.archs.srvgg_arch import SRVGGNetCompact
    from realesrgan import RealESRGANer
    T0 = time.time(); log = lambda m: print(f"[{time.time() - T0:.0f}s] {m}", flush=True)
    net = (RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4) if model == "general"
           else SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"))
    sr = RealESRGANer(scale=4, model_path=f"/w/{model}.pth", model=net, tile=0, pre_pad=0, half=True, gpu_id=0)
    log(f"{model} on {torch.cuda.get_device_name(0)}")
    open("/tmp/c", "wb").write(clip)
    t = ["-t", str(seconds)] if seconds else []
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/tmp/c", *t, "-an", "-vf", "fps=30,scale=854:480:flags=area:in_color_matrix=bt709",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 480, 854, 3); log(f"{len(fr)} frames at 854x480")
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "3416x1920", "-r", "30", "-i", "-",
        "-vf", "scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", "12",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "/tmp/o.mp4"], stdin=subprocess.PIPE)
    for i, f in enumerate(fr):
        o, _ = sr.enhance(f, outscale=4); enc.stdin.write(o.tobytes())
        if i % 60 == 0: log(f"frame {i}")
    enc.stdin.close(); enc.wait(); log("done")
    return open("/tmp/o.mp4", "rb").read()

@app.local_entrypoint()
def main(clip: str, out: str, model: str = "general", seconds: float = 0):
    t = time.time(); open(out, "wb").write(up.remote(open(clip, "rb").read(), model, seconds))
    print(f"total {time.time() - t:.0f}s, wrote {out}")
