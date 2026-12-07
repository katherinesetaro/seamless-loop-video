"""Sharp loop for a clip whose end doesn't match its start (Blue Stream Ocean, 2026-11-29).
A plain crossfade double-exposes the mismatched ends (blur). Here each blend frame is optical-flow
aligned first: the tail frame is warped toward the head frame and vice versa, then blended.
Usage: python -I flow_loop.py CLIP OUT.mp4 [--fade 2.5]
Unit = morph(tail -> head) + body; it ends on the frame before the head continues, so it loops.
"""
import argparse, subprocess, numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("out")
ap.add_argument("--fade", type=float, default=2.5)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--hq", action="store_true")  # 2026-12-03: intermediate output (crf 8, no 5500k cap) when another encode follows
ap.add_argument("--watermask", default=None)  # 2026-12-03: white = water: plain blend there (the fade the owner approved), flow only on trees/rock
ap.add_argument("--fbcheck", action="store_true")  # 2026-12-02 Sunset Beauty: flow smeared sun glitter into streaks; where flow is unreliable (forward/backward disagree) use a plain blend instead  # 2026-12-02: 24 fps clips (Seedance) keep real speed; GOP stays 2 s
ap.add_argument("--restore", action="store_true"); ap.add_argument("--restore-gain", type=float, default=2.0)
ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None); a = ap.parse_args()

W, H = 1920, 1080
SWS = ["-sws_flags", "lanczos+accurate_rnd+full_chroma_int+full_chroma_inp"]  # 2026-12-01: default swscale lost ~1.5 luma levels per round trip (+14-18% saturation in OpenCV); these flags match a direct encode
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a.clip, *SWS, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                     capture_output=True, check=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)[a.start:a.end]  # shorten to the best-matching frames
n = len(fr); F = int(round(a.fade * a.fps))
tail, head, body = fr[n - F:], fr[:F], fr[F:n - F]

dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
def flow(p, q):
    gp = cv2.cvtColor(cv2.resize(p, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
    gq = cv2.cvtColor(cv2.resize(q, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
    f = dis.calc(gp, gq, None)
    return cv2.resize(f, (W, H)) * 2.0
def warp(img, f, s):
    return cv2.remap(img, gx + s * f[..., 0], gy + s * f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps),
    "-i", "-", *SWS, "-an", "-c:v", "libx264", "-preset", "slow", *(["-crf", "8"] if a.hq else ["-crf", "16", "-maxrate", "5500k", "-bufsize", "5500k"]),
    "-pix_fmt", "yuv420p", "-g", str(2 * a.fps), "-keyint_min", str(2 * a.fps), "-sc_threshold", "0",  # keyframe every 2 s (Gyre/YouTube need <= 4 s; one per 9.5 s unit was rejected 2026-11-30); the unit still starts on an IDR, so concat-copy works
    a.out], stdin=subprocess.PIPE)  # NO colour tags (2026-12-01 checker: on untagged clips they made ffmpeg convert pixels, +14% saturation)
def fbu(A, B):
    fab, fba = flow(A, B), flow(B, A)
    back = cv2.remap(fba, gx + fab[..., 0], gy + fab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return fab, fba, np.clip((np.linalg.norm(fab + back, axis=2) - 1.0) / 3.0, 0, 1)
if a.watermask:
    U = cv2.GaussianBlur(cv2.resize(cv2.imread(a.watermask, 0), (W, H)).astype(np.float32) / 255.0, (0, 0), 15)[..., None]
    a.fbcheck = True; print("watermask: plain blend on %.0f%% of the frame" % (100 * float(U.mean())))
elif a.fbcheck:
    # ONE mask for the whole fade (2026-12-03 Sunset Beauty: a per-frame mask flipped warp/plain over the sun glitter = visible shake)
    U = np.mean([fbu(tail[k], head[k])[2] for k in range(0, F, 4)], axis=0)
    U = cv2.GaussianBlur(np.clip(U * 2.0, 0, 1), (0, 0), 25)[..., None]
    print("fbcheck: plain blend on %.0f%% of the frame (fixed for the whole fade)" % (100 * float(U.mean())))
for k in range(F):
    t = (k + 0.5) / F; t = t * t * (3 - 2 * t)  # smoothstep
    A, B = tail[k], head[k]
    fab, fba = flow(A, B), flow(B, A)
    At = warp(A, fba, t)          # A moved toward B's layout
    Bt = warp(B, fab, 1 - t)      # B moved toward A's layout
    if a.fbcheck:
        u = U
        At = (At * (1 - u) + A * u).astype(np.uint8); Bt = (Bt * (1 - u) + B * u).astype(np.uint8)
    if not a.restore:
        enc.stdin.write(cv2.addWeighted(At, 1 - t, Bt, t, 0).tobytes()); continue
    # detail restore (Blue Stream Ocean water, 2026-11-30): blending two different water patterns averages their detail away
    # (contrast drops by up to 1/sqrt(2) mid-fade = a soft pulse). Put the lost detail back, only where the two frames differ.
    Af, Bf = At.astype(np.float32), Bt.astype(np.float32)
    M = Af * (1 - t) + Bf * t
    g = (1.0 / np.sqrt((1 - t) ** 2 + t ** 2)) ** a.restore_gain  # 1 = theory; the flow warp softens too, so 2 measured better
    m = cv2.GaussianBlur(np.abs(Af - Bf).mean(axis=2), (0, 0), 15)
    m = np.clip(m / 20.0, 0, 1)[..., None]
    if a.fbcheck: m = m * (1 - u)  # no detail boost where flow is unreliable (water glitter): boosting there smeared it
    L = cv2.GaussianBlur(M, (0, 0), 3)
    enc.stdin.write(np.clip(L + (M - L) * (1 + (g - 1) * m), 0, 255).astype(np.uint8).tobytes())
for f in body: enc.stdin.write(f.tobytes())
enc.stdin.close(); enc.wait()
print("unit frames", F + len(body), "=", (F + len(body)) / a.fps, "s")
