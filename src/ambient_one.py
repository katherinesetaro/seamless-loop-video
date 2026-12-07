"""ONE COMMAND, clip -> staged-ready MAIN (2026-12-01: "over 6 hours to post one video, tighten it up").
usage: python -I -u ambient_one.py CLIP.mp4 SONG1 [SONG2] --name NAME --out OUTDIR [--detwang] [--force]
Step 1 INTAKE (about 1 min): real 1920x1080, 30 fps, not upscaled 480p, and OBJECT DRIFT between the clip's first and last frame.
  Drift = largest per-tile optical-flow shift at 960x540. Calibrated 2026-12-01 on two clips only:
  Blue Stream Ocean 9 px (looped fine), Candlewood Drift 37 px (floating candles doubled at every join).
  <= 15 px GO, > 25 px NO (stop, say so in one line), between = build but LOOK at the join first. Writes INTAKE-first-vs-last.png.
Step 2 flow_loop (about 5 min). Step 3 MAIN via stream_from_loop (about 2 min; one song is used twice).
Step 4 ambient_qa.py measurements (about 4 min). The ambient-qa-agent still has to LOOK before anything goes to the owner.
"""
import argparse, os, subprocess, sys, time
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PY = [sys.executable, '-I', '-u']
ap = argparse.ArgumentParser(); ap.add_argument('clip'); ap.add_argument('songs', nargs='+')
ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--detwang', action='store_true', help='-3 dB at 1.2 and 2.5 kHz + gentle 2:1 compression (the owner approved the result on Source (1).mp3)')
ap.add_argument('--force', action='store_true', help='only when the owner says build anyway')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
def say(m): print(f'[{(time.time()-T0)/60:4.1f} min] {m}', flush=True)

# ---- 1. intake
cap = cv2.VideoCapture(a.clip); fps = cap.get(cv2.CAP_PROP_FPS); W = int(cap.get(3)); H = int(cap.get(4)); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
problems = []
if (W, H) != (1920, 1080): problems.append(f'not 1920x1080 ({W}x{H})')
if abs(fps - 30) > 0.01: problems.append(f'{fps:.2f} fps, not 30')
mid = F[len(F) // 3]
up = cv2.resize(cv2.resize(mid, (854, 480), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC)
psnr = cv2.PSNR(mid, up)
if psnr > 40: problems.append(f'upscaled 480p (PSNR {psnr:.1f} dB > 40)')
g0, g1 = [cv2.cvtColor(cv2.resize(x, (960, 540)), cv2.COLOR_BGR2GRAY) for x in (F[0], F[-1])]
fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g1, g0, None)
mag = np.hypot(fl[..., 0], fl[..., 1]); tiles = [(np.median(mag[y:y+90, x:x+120]), y, x) for y in range(0, 540, 90) for x in range(0, 960, 120)]
drift, ty, tx = max(tiles)
s0, s1 = F[0].copy(), F[-1].copy()
for s in (s0, s1): cv2.rectangle(s, (tx*2, ty*2), (tx*2+240, ty*2+180), (0, 0, 255), 4)
cv2.imwrite(os.path.join(a.out, 'INTAKE-first-left-last-right.png'), np.hstack([cv2.resize(s0, (960, 540)), cv2.resize(s1, (960, 540))]))
verdict = 'NO' if drift > 25 else ('LOOK' if drift > 15 else 'GO')
say(f'INTAKE {W}x{H} {fps:.0f} fps, upscale test {psnr:.1f} dB, object drift {drift:.0f} px (red box) -> {verdict}')
if problems or verdict == 'NO':
    say('STOP: ' + '; '.join(problems + ([f'objects drift {drift:.0f} px and never return: every join will double/warp them'] if verdict == 'NO' else [])))
    if not a.force: sys.exit(2)

# ---- 2. loop unit
loop = os.path.join(a.out, f'LOOP-{a.name}-9.5s.mp4')
subprocess.run(PY + [os.path.join(HERE, 'flow_loop.py'), a.clip, loop], check=True); say('loop unit done')

# ---- 3. music + MAIN
songs = a.songs if len(a.songs) == 2 else [a.songs[0], a.songs[0]]
if a.detwang:
    fixed = []
    for i, s in enumerate(dict.fromkeys(songs)):
        o = os.path.join(a.out, f'music-{i+1}-detwang.wav')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', s, '-vn', '-af',
                        'equalizer=f=1200:t=q:w=1:g=-3,equalizer=f=2500:t=q:w=1:g=-3,acompressor=threshold=-20dB:ratio=2:attack=20:release=250',
                        '-ar', '44100', '-ac', '2', '-c:a', 'pcm_s16le', o], check=True); fixed.append(o)
    songs = [fixed[0], fixed[-1]]
subprocess.run(PY + [os.path.join(HERE, 'stream_from_loop.py'), loop, songs[0], songs[1], a.name, a.out], check=True); say('MAIN done')

# ---- 4. measurements (12 s window: covers a full unit + join and fits in the local PC's memory)
main = os.path.join(a.out, f'MAIN-{a.name}.mp4')
r = subprocess.run(PY + [os.path.join(HERE, 'ambient_qa.py'), main, a.clip, os.path.join(a.out, '_qa'), '--seconds', '12'], capture_output=True, text=True)
tail = r.stdout.strip().splitlines()
say('QA: ' + next((l for l in tail if 'hard_fails' in l), 'see _qa/qa.json'))
say(f'DONE. Next: ambient-qa-agent on {main} (LOOK at _qa PNGs + the join), then send the owner the CHECK clip.')
