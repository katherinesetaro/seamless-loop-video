"""Split a music file into stems with Demucs htdemucs_ft on a Modal GPU.
  modal run modal_demucs.py --src music.wav --outdir DIR
Writes drums.wav, bass.wav, other.wav, vocals.wav into DIR (44.1 kHz stereo float).
Use: remove drums/bass from an ambient track (Dark Candles 2026-11-13)."""
import modal, os, time

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("ffmpeg")
         .pip_install("torch==2.3.1", "torchaudio==2.3.1", "demucs==4.0.1", "soundfile", "numpy<2")
         .run_commands("python -c \"from demucs.pretrained import get_model; get_model('htdemucs_ft')\""))
app = modal.App("ambient-demucs", image=image)


@app.function(gpu=["T4", "L4", "A10G", "L40S"], timeout=1800)
def split(data: bytes, name: str) -> dict:
    import subprocess, glob
    t = time.time()
    os.makedirs("/w", exist_ok=True); p = f"/w/{name}"; open(p, "wb").write(data)
    subprocess.run(["python", "-m", "demucs", "-n", "htdemucs_ft", "--float32", "--shifts", "2",
                    "-o", "/w/out", p], check=True)
    out = {os.path.basename(f): open(f, "rb").read() for f in glob.glob("/w/out/htdemucs_ft/*/*.wav")}
    print(f"[{time.time() - t:.0f}s] stems: {sorted(out)}")
    return out


@app.local_entrypoint()
def main(src: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    out = split.remote(open(src, "rb").read(), os.path.basename(src))
    for k, v in out.items():
        open(os.path.join(outdir, k), "wb").write(v); print("saved", k, len(v))
