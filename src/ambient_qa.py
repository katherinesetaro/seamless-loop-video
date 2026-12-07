"""Measurements for the ambient-qa-agent. usage: python -I ambient_qa.py MAIN.mp4 SOURCE_CLIP.mp4 OUTDIR [--seconds 30]
Writes full-resolution PNGs the checker MUST look at, and prints numbers. Numbers alone never pass a video."""
import argparse, json, os, subprocess, sys
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('main'); ap.add_argument('source'); ap.add_argument('out')
ap.add_argument('--seconds', type=float, default=30.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))

def run(cmd): return subprocess.run(cmd, capture_output=True, text=True)

def frames(path, start=0.0, n=None):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)))
    out = []
    while n is None or len(out) < n:
        ok, f = cap.read()
        if not ok: break
        out.append(f)
    cap.release(); return out, fps

def count(path):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release(); return n, fps

def sharp(f): return cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

def color(f):
    b, g, r = [float(c.mean()) for c in cv2.split(f.astype(np.float32))]
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    return dict(R=round(r, 1), G=round(g, 1), B=round(b, 1), luma=round(0.2126 * r + 0.7152 * g + 0.0722 * b, 1),
                green_tint=round(g - (r + b) / 2, 1), sat=round(float(hsv[..., 1].mean()), 1))

def crop(f): h, w = f.shape[:2]; return f[h // 4:h // 4 + 540, w // 4:w // 4 + 960]

rep = {}
# 1. Gyre spec (whole file)
g = run([sys.executable, '-I', os.path.join(HERE, 'gyrespec.py'), a.main])
rep['gyrespec'] = 'ALL PASS' if 'ALL PASS' in g.stdout else 'FAIL'
print(g.stdout.strip())

# 2. Color vs the original (same moment of the scene is not guaranteed after slowing: compare averages over many frames)
src, _ = frames(a.source, 0, 240)
mainf, fps = frames(a.main, 0, int(a.seconds * 30))
cs = color(np.mean(src[::8], axis=0).astype(np.uint8)); cm = color(np.mean(mainf[::8], axis=0).astype(np.uint8))
rep['color_source'] = cs; rep['color_main'] = cm
rep['brightness_change_pct'] = round(100 * (cm['luma'] - cs['luma']) / max(cs['luma'], 1), 1)
rep['saturation_change_pct'] = round(100 * (cm['sat'] - cs['sat']) / max(cs['sat'], 1), 1)
rep['green_tint_shift'] = round(cm['green_tint'] - cs['green_tint'], 1)
# relative channel balance: G share of total, source vs main (catches "the clouds look green")
gs = cs['G'] / (cs['R'] + cs['G'] + cs['B']); gm = cm['G'] / (cm['R'] + cm['G'] + cm['B'])
rep['green_share_change_pct'] = round(100 * (gm - gs) / gs, 1)
s0, m0 = src[len(src) // 2], mainf[len(mainf) // 2]
cv2.imwrite(os.path.join(a.out, '1-COLOR-original-top-vs-main-bottom-FULL.png'), np.vstack([s0, m0]))
cv2.imwrite(os.path.join(a.out, '2-COLOR-crop-1to1-original-left-main-right.png'), np.hstack([crop(s0), crop(m0)]))

# 3. Sharpness + jumps through the first N seconds (covers at least 2 loop dissolves) and the file's own wrap
sh = np.array([sharp(f) for f in mainf])
gray = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (480, 270)).astype(np.float32) for f in mainf]
steps = np.array([np.abs(gray[i + 1] - gray[i]).mean() for i in range(len(gray) - 1)])
med_s, med_step = float(np.median(sh)), float(np.median(steps))
imin = int(np.argmin(sh)); ijump = int(np.argmax(steps))
rep['sharpness_min_vs_median_pct'] = round(100 * sh.min() / med_s, 1)
rep['sharpness_dip_at_s'] = round(imin / 30, 2)
rep['max_step_vs_median'] = round(float(steps.max()) / max(med_step, 1e-6), 2)
rep['max_step_at_s'] = round(ijump / 30, 2)
src_sh = float(np.median([sharp(f) for f in src[::4]]))
rep['main_sharpness_vs_original_pct'] = round(100 * med_s / src_sh, 1)
body = int(np.argmax(sh))
cv2.imwrite(os.path.join(a.out, '3-PULSE-crop-1to1-sharpest-left-softest-right.png'), np.hstack([crop(mainf[body]), crop(mainf[imin])]))
cv2.imwrite(os.path.join(a.out, '4-JUMP-crop-1to1-before-left-after-right.png'), np.hstack([crop(mainf[ijump]), crop(mainf[ijump + 1])]))
# file wrap: last frame -> first frame (Gyre replays MAIN back to back)
n, _ = count(a.main)
last, _ = frames(a.main, (n - 1) / 30, 1)
if last:
    lg = cv2.resize(cv2.cvtColor(last[0], cv2.COLOR_BGR2GRAY), (480, 270)).astype(np.float32)
    rep['file_wrap_step_vs_median'] = round(float(np.abs(gray[0] - lg).mean()) / max(med_step, 1e-6), 2)
    cv2.imwrite(os.path.join(a.out, '5-WRAP-crop-1to1-last-frame-left-first-frame-right.png'), np.hstack([crop(last[0]), crop(mainf[0])]))

# 4. Real 1080 (not an upscaled 480p)
f = mainf[len(mainf) // 3]
up = cv2.resize(cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA), (1920, 1080), interpolation=cv2.INTER_CUBIC)
rep['upscale_test_psnr_db'] = round(float(cv2.PSNR(f, up)), 1)

# 5. Music: loudness and silence at the ends
e = run(['ffmpeg', '-hide_banner', '-nostats', '-i', a.main, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-'])
for line in e.stderr.splitlines()[::-1]:
    if line.strip().startswith('I:') and 'LUFS' in line: rep['lufs'] = float(line.split()[1]); break
s = run(['ffmpeg', '-hide_banner', '-nostats', '-i', a.main, '-vn', '-af', 'silencedetect=n=-45dB:d=0.3', '-f', 'null', '-'])
rep['silences'] = [l.split('silence_start:')[1].strip() for l in s.stderr.splitlines() if 'silence_start' in l][:10]

# Hard limits (any breach = FAIL; the agent still has to look at the PNGs)
fails = []
if rep['gyrespec'] != 'ALL PASS': fails.append('gyrespec')
if rep['sharpness_min_vs_median_pct'] < 85: fails.append('pulse: detail drops below 85% in the dissolve')
rep['sharpness_max_vs_median_pct'] = round(100 * sh.max() / med_s, 1)
if rep['sharpness_max_vs_median_pct'] > 120: fails.append('join over-sharp/warped (Candlewood Drift 2026-12-01: doubled flames read as 152%)')
if rep['max_step_vs_median'] > 3: fails.append('jump inside the file')
if rep.get('file_wrap_step_vs_median', 0) > 3: fails.append('MAIN end -> start jump')
if rep['upscale_test_psnr_db'] > 40: fails.append('upscaled 480p, not real 1080')
if abs(rep['green_share_change_pct']) > 3: fails.append('color cast: green share moved %+.1f%% vs the original' % rep['green_share_change_pct'])
if rep['silences']: fails.append('silence in the music')
if 'lufs' in rep and abs(rep['lufs'] - (-14.8)) > 1: fails.append('loudness off -14.8')
rep['hard_fails'] = fails
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(a.out, 'qa.json'), 'w'), indent=1)
print('PNGs to LOOK AT:', a.out)
