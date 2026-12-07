"""One-command ambient build for Gyre (YouTube Live). STANDARD v5, 2026-11-28 (video 40 review). ONE file: MAIN.

  python ambient_gyre.py go         FOLDER [--speed 0.625] [--minutes 5]   # THE command: check -> estimate -> build -> gate
  python ambient_gyre.py speedtest  FOLDER S1 S2                           # 20 s phone clip, two clean speeds stacked (A top, B bottom)
  python ambient_gyre.py check      CLIP                                    # 1-line loop verdict + details, no GPU
  python ambient_gyre.py gradesheet CLIP OUT.png --grade night_dark         # one still, Now + 3 strengths
  python ambient_gyre.py build      CLIP MUSIC NAME OUTDIR [--modal] [--speed S] [--minutes 5] [--grade G --strength 1.0]
  python ambient_gyre.py regrade    FINALDIR [OUTDIR] --grade G --suffix NIGHT [--music M] [--channel night] [--strength 1.2]
Options: --fix 124,125, --dissolve 2 (s), --lufs, --blend 5, --trim 12 (MiniMax), --anyway (build a clip that fails the pre-check)

v5 layout (Gyre loop mode restarts the playlist from the top, so there is no LOGO file):
  MAIN-<name>.mp4 = K whole loop units (MAIN end -> MAIN start is the loop's own dissolve). Music: frame 0 of MAIN = 0:00 of the
  track; whole music cycles fill MAIN, and each cycle's tail rings out over the next start, so the wrap is continuous.
Speed: only clean RIFE factors (30 / (fps*S) a whole number). The original is retimed to fps*S with no new frames, then RIFE
  (Modal GPU) draws the 30 fps frames. Never ffmpeg framerate blending.
Spec gate (fails the build): H.264 yuv420p Rec.709 1920x1080 30 fps, video 4,500-6,000 kbps, total <= 6,000, AAC 44.1 kHz stereo 192-320 kbps.
Quality: one encode from the master. Never re-encode a finished MAIN; rerun go/build/regrade from the master.
Work files go to %TEMP%\\ambient_work (never Drive); only MAIN, the 22 s CHECK clip and build_args.json reach the output folder.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ambient_paths as P
ROOT = P.find_root() if os.name == 'nt' else ''   # only for the music cache; Modal never needs it
RIFE = os.path.join(ROOT, r'tools\rife-ncnn-vulkan-20221029-windows\rife-ncnn-vulkan.exe')  # local, only for 1-3 glitch frames
MODAL = os.environ.get('MODAL_BIN', 'modal')
GRADES = os.path.join(HERE, 'grades')
W, H, FPS, GOP, SR = 1920, 1080, 30, 60, 44100
# Gyre: "Bitrate 6,000 kbps" (gyre.pro/features, read 2026-11-04). Video floor 4,500 and AAC 44.1 kHz: v5 SOP (2026-11-28).
GYRE_MAX_KBPS, VMIN, VMAX, AMIN, AMAX, ABR = 6000, 4500, 6000, 192, 320, '256k'
DEC = 'in_color_matrix=bt709:in_range=tv'  # 1080p source clips are untagged HD; read them as Rec.709 like every player does
COLOR = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
ENC = ['-vf', 'scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv', '-c:v', 'libx264', '-profile:v', 'high', '-crf', '16',
       '-maxrate', '5500k', '-bufsize', '5500k', '-preset', 'slow', '-pix_fmt', 'yuv420p', *COLOR,
       '-x264-params', 'keyint=60:min-keyint=60:scenecut=0:open-gop=0', '-r', '30', '-fps_mode', 'cfr']
EXT_V, EXT_A = ('.mp4', '.mov', '.m4v'), ('.mp3', '.wav', '.m4a', '.flac', '.aac', '.ogg')
OURS = ('MAIN-', 'CHECK-', 'SPEEDTEST-', 'PREVIEW-', '1-LOGO', '2-MAIN', 'master_', 'src_')
T0 = time.time(); TIMES = {}

def log(m): print(f'[{int(time.time() - T0) // 60}:{int(time.time() - T0) % 60:02d}] {m}', flush=True)

def lap(name, t):  # record a real step timing (seconds) for build_args.json and the SKILL.md benchmarks
    TIMES[name] = round(time.time() - t, 1); return time.time()

def run(*a): subprocess.run(['ffmpeg', '-v', 'error', '-y', *a], check=True)

def modal(script, *args): subprocess.run([MODAL, 'run', os.path.join(HERE, script), *args], check=True, env=dict(os.environ, PYTHONIOENCODING='utf-8'))

def ffprobe(path, entries, sel='v:0'):
    j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', sel, '-show_entries', entries, '-of', 'json', path],
                                  capture_output=True, text=True).stdout)
    return (j.get('streams') or [{}])[0], j.get('format', {})

def probe(path):
    s, f = ffprobe(path, 'stream=width,height,r_frame_rate,nb_frames:format=duration'); n, d = s['r_frame_rate'].split('/')
    return s['width'], s['height'], float(n) / float(d), float(f['duration'])

def vkbps(path): return float(ffprobe(path, 'stream=bit_rate')[0]['bit_rate']) / 1000

def lufs(path):
    r = subprocess.run(['ffmpeg', '-nostats', '-i', path, '-vn', '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr
    return float(r.split('Integrated loudness:')[1].split('I:')[1].split('LUFS')[0])

def true_peak(path):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', path, '-vn', '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    return float(r.split('True peak:')[1].split('Peak:')[1].split('dBFS')[0])

def grade_chain(g):
    # a preset name in ref/grades (night, night_dark, dusk), a file holding an ffmpeg -vf chain, or the chain itself
    if not g: return None
    for p in (os.path.join(GRADES, g + '.txt'), g):
        if os.path.exists(p): return open(p, encoding='utf-8').read().strip()
    return g

def frames(clip, vf=None, size=(W, H)):
    # Decode with ffmpeg; the grade (if any) runs here, on the master, before the one and only encode.
    w, h = size; chain = ','.join(x for x in (vf, f'scale={w}:{h}:flags=area:{DEC}') if x)  # the LAST scale does yuv->rgb
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', clip, '-vf', chain, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.stdout.close(); p.wait()

def read_frames(clip, grade=None, strength=1.0):
    vf = grade_chain(grade)
    if not vf: return [f.copy() for f in frames(clip)]
    if strength == 1.0: return [f.copy() for f in frames(clip, vf)]
    return [mix(o, g, strength) for o, g in zip(frames(clip), frames(clip, vf))]

def mix(o, g, s):
    # Grade strength s, per channel and multiplicative: s=0 original, s=1 exactly the grade, s>1 pushed further, s<1 lighter.
    o = o.astype(np.float32) + 1; g = g.astype(np.float32) + 1
    return np.clip(o * (g / o) ** s - 0.5, 0, 255).astype(np.uint8)

def check(fs, quiet=False):
    small = [cv2.resize(f, (480, 270)).astype(np.float32) if f.shape[1] != 480 else f.astype(np.float32) for f in fs]
    step = np.array([np.abs(small[i + 1] - small[i]).mean() for i in range(len(small) - 1)])
    med = np.median(step)
    spikes = [i + 1 for i, s in enumerate(step) if s > 2.5 * med and s > 1.0]
    end_vs_start = np.abs(small[-1] - small[0]).mean()
    thirds = [round(float(step[k * len(step) // 3:(k + 1) * len(step) // 3].mean()), 2) for k in range(3)]
    if not quiet:
        print(f'frames {len(fs)}  median step {med:.2f}  motion by thirds {thirds}')
        print(f'glitch frames (step > 2.5x median): {spikes or "none"}')
        print(f'last frame vs first: {end_vs_start:.1f} (x{end_vs_start / med:.0f} of a normal step)')
        if max(thirds) > 1.6 * min(thirds): print('NOTE: motion speed varies through the clip; fine for texture scenes (Aurora was 1.8x)')
        if max(thirds) > 2.5 * min(thirds): print('WARNING: strong speed surge; expect a visible pulse each loop, consider a new clip')
    return spikes, end_vs_start / max(med, 1e-6), thirds

def upscale_psnr(clip):
    # 1080p on paper is not proof (Dark Clouds Ledge): down to 854x480 and back; above about 40 dB = an upscaled 480p render
    f = next(frames(clip, 'select=eq(n\\,30)')).copy()
    back = cv2.resize(cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC)
    # 2026-11-29: measured against the frame's own peak, so a darker grade (half brightness = +6 dB raw) is not flagged as 480p
    peak = max(float(np.percentile(f, 99.9)), 1.0)
    return cv2.PSNR(f, back) - 20 * np.log10(255.0 / peak)

# ---------- speed (v5: clean RIFE factors only) ----------
def clean_speeds(fps): return [30 / (fps * k) for k in range(2, 9)]  # k whole output frames per source frame (k=1 is real speed)

def check_speed(fps, s):
    if abs(s - 1) < 1e-9: return
    k = 30 / (fps * s)
    if abs(k - round(k)) < 1e-3 and round(k) >= 2: return
    near = sorted(clean_speeds(fps), key=lambda c: abs(c - s))[:2]
    sys.exit(f'SPEED {s:g}x is not clean for a {fps:g} fps clip ({k:.2f} frames per source frame judders); use {near[0]:.4g}x or {near[1]:.4g}x')

def retime(clip, fps, s, out):
    # Same frames, new timestamps: fps*S, no new frames (RIFE on Modal draws the 30 fps ones). CRF 10, no native audio.
    if not os.path.exists(out):
        run('-i', clip, '-an', '-vf', f'setpts=PTS/{s}', '-r', f'{fps * s:.6f}', '-fps_mode', 'cfr',
            '-c:v', 'libx264', '-crf', '10', '-preset', 'fast', '-pix_fmt', 'yuv420p', *COLOR, out)
    n_in, n_out = (int(ffprobe(p, 'stream=nb_frames')[0]['nb_frames']) for p in (clip, out))
    if n_in != n_out: sys.exit(f'retime changed the frame count ({n_in} -> {n_out}); frames were dropped or duplicated')
    return out

# ---------- frames -> loop unit ----------
def fix_glitches(fs, bad, tmp):
    bad = sorted(bad); runs = []
    for b in bad:
        if runs and b == runs[-1][-1] + 1: runs[-1].append(b)
        else: runs.append([b])
    for r in runs:
        a, z = r[0] - 1, r[-1] + 1; cv2.imwrite(f'{tmp}/a.png', fs[a]); cv2.imwrite(f'{tmp}/z.png', fs[z])
        for k, i in enumerate(r):
            t = (k + 1) / (len(r) + 1)
            subprocess.run([RIFE, '-0', f'{tmp}/a.png', '-1', f'{tmp}/z.png', '-o', f'{tmp}/m.png', '-m', 'rife-v4.6', '-s', f'{t:.6f}'],
                           check=True, capture_output=True, cwd=os.path.dirname(RIFE))
            fs[i] = cv2.imread(f'{tmp}/m.png')
    return fs

def blend_frames(fs, n):
    # Centred n-frame box blend. n=5 at 30 fps nulls MiniMax's 6-per-second motion bursts (measured -96%, about 2% softer).
    out = []
    for i in range(len(fs)):
        lo, hi = max(0, i - n // 2), min(len(fs), i + n // 2 + 1)
        out.append(np.clip(np.sum([fs[k].astype(np.uint16) for k in range(lo, hi)], axis=0) / (hi - lo) + 0.5, 0, 255).astype(np.uint8))
    return out

def unit_frames(n, dissolve_s=2.0):  # the loop unit length for an n-frame 30 fps clip: whole 60-frame GOPs
    return ((n - int(dissolve_s * FPS)) // GOP) * GOP

def make_unit(fs, dissolve_s):
    # Unit length must be a whole number of 60-frame GOPs: pick the dissolve D so len - D is a multiple of 60.
    N = unit_frames(len(fs), dissolve_s); D = len(fs) - N
    assert N >= GOP and D >= 15, 'clip too short for a loop'
    unit = []
    for j in range(N):
        f = fs[j].astype(np.float32)
        if j < D:
            w = (j + 0.5) / D; w = w * w * (3 - 2 * w)
            f = f * w + fs[N + j].astype(np.float32) * (1 - w)
        unit.append(np.clip(f + 0.5, 0, 255).astype(np.uint8))
    print(f'loop unit {N} frames = {N / FPS:.0f} s, dissolve {D / FPS:.1f} s')
    return unit

def _enc(path, frames, args):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '30', '-i', '-',
                          *args, '-frames:v', str(len(frames)), path], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()

def enc(path, frames):
    # CRF 16 capped at 5500k. A calm scene can land under the 4,500 kbps floor: then the same frames again at 5000k ABR
    # (still one generation from the master).
    _enc(path, frames, ENC)
    if vkbps(path) < VMIN:
        a = list(ENC); i = a.index('-crf'); a[i:i + 2] = ['-b:v', '5000k']
        print(f'unit {vkbps(path):.0f} kbps < {VMIN}: re-encoding the same frames at 5000k ABR', flush=True); _enc(path, frames, a)

# ---------- music (v5: 44.1 kHz, frame 0 = 0:00 of the track) ----------
def decode_audio(music):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', music, '-map', '0:a:0', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()

def music_long(a, Ns, xf=4.0):
    """Ns samples of music for MAIN: n whole cycles, each = the track from 0:00, trimmed so the cycles fill MAIN exactly.
    Each cycle's natural continuation (xf s) rings out (equal-power fade) over the next cycle's start, and the LAST cycle's rings
    out over sample 0, so MAIN's end flows into its own start. Frame 0 of MAIN is 0:00 of the song at full level."""
    X = int(xf * SR); n = -(-Ns // (len(a) - X))
    edges = [round(i * Ns / n) for i in range(n + 1)]; out = np.zeros((Ns, 2), np.float32)
    fout = np.cos((np.arange(X) + 0.5) / X * np.pi / 2)[:, None]
    for i in range(n):
        s, e = edges[i], edges[i + 1]; out[s:e] += a[:e - s]
        nxt = edges[i + 1] % Ns; out[nxt:nxt + X] += a[e - s:e - s + X] * fout  # tail rings over the next start (wraps to 0)
    print(f'music: {n} whole cycle(s) of {Ns / n / SR:.1f} s from 0:00 (track {len(a) / SR:.1f} s), {xf:.0f} s ring-out at each restart')
    return out, n

def write_wav(path, a):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-i', '-', '-c:a', 'pcm_f32le', path], stdin=subprocess.PIPE)
    p.stdin.write(a.astype(np.float32).tobytes()); p.stdin.close(); p.wait()

def gyre_audio(music, Ns, target, tp, tmp):
    """am.m4a: all of MAIN, AAC stereo 44.1 kHz 256k, at the target LUFS. Gain and limiter run on a circular pad, so the
    wrap stays sample-continuous (no edge fades, no limiter delay at 0:00)."""
    long, n = music_long(decode_audio(music), Ns); P_ = SR
    write_wav(f'{tmp}/long.wav', long)
    gain = target - lufs(f'{tmp}/long.wav'); lim = 10 ** ((tp - 0.5) / 20)  # limiter 0.5 dB under the true-peak target (AAC adds a little)
    write_wav(f'{tmp}/pad.wav', np.concatenate([long[-P_:], long, long[:P_]]))
    run('-i', f'{tmp}/pad.wav', '-af', f'volume={gain:.2f}dB,alimiter=limit={lim:.4f}:level=false:latency=1,atrim=start_sample={P_}:end_sample={P_ + Ns},asetpts=PTS-STARTPTS',
        '-c:a', 'aac', '-b:a', ABR, '-ar', str(SR), '-ac', '2', f'{tmp}/am.m4a')
    for f in ('long.wav', 'pad.wav'): os.remove(f'{tmp}/{f}')
    info = {'music': os.path.abspath(music), 'cycles': n, 'gain': round(gain, 2), 'lufs': lufs(f'{tmp}/am.m4a'), 'peak': true_peak(f'{tmp}/am.m4a')}
    log(f'music: gain {gain:+.1f} dB, {info["lufs"]:.1f} LUFS, peak {info["peak"]:.1f} dBTP')
    return f'{tmp}/am.m4a', info

# ---------- checks ----------
def gray(path, t=None):  # one 480x270 grey frame at time t, or the very last frame if t is None
    a = ['-sseof', '-0.5'] if t is None else ['-ss', f'{t:.4f}']
    lim = [] if t is None else ['-frames:v', '1']  # without this ffmpeg decodes the whole file into RAM (MemoryError 2026-11-26)
    raw = subprocess.run(['ffmpeg', '-v', 'error', *a, '-i', path, *lim, '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '480x270', '-'], capture_output=True).stdout
    n = 480 * 270; return np.frombuffer(raw[-n:] if t is None else raw[:n], np.uint8).astype(np.float32)

def spec_gate(path):
    """v5 Gyre spec. Returns a list of failures (empty = PASS)."""
    v, f = ffprobe(path, 'stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,bit_rate,color_space,color_primaries,color_transfer:format=bit_rate')
    a, _ = ffprobe(path, 'stream=codec_name,sample_rate,channels,bit_rate', 'a:0')
    vk, tk, ak = float(v.get('bit_rate', 0)) / 1000, float(f.get('bit_rate', 0)) / 1000, float(a.get('bit_rate', 0)) / 1000
    rules = [('video H.264', v.get('codec_name') == 'h264'), ('yuv420p', v.get('pix_fmt') == 'yuv420p'),
             ('Rec.709', all(v.get(k) == 'bt709' for k in ('color_space', 'color_primaries', 'color_transfer'))),
             ('1920x1080', (v.get('width'), v.get('height')) == (W, H)), ('30 fps', v.get('r_frame_rate') == '30/1'),
             (f'video {vk:.0f} kbps in {VMIN}-{VMAX}', VMIN <= vk <= VMAX), (f'total {tk:.0f} kbps <= {GYRE_MAX_KBPS}', tk <= GYRE_MAX_KBPS),
             ('audio AAC', a.get('codec_name') == 'aac'), ('44.1 kHz', a.get('sample_rate') == str(SR)), ('stereo', a.get('channels') == 2),
             (f'audio {ak:.0f} kbps in {AMIN}-{AMAX}', AMIN <= ak <= AMAX)]
    print('SPEC GATE: ' + ', '.join(f'{n} {"ok" if ok else "FAIL"}' for n, ok in rules))
    return [n for n, ok in rules if not ok]

def check_clip(main, out):
    # Phone-size 22 s: MAIN's last 11 s -> MAIN's first 11 s (the wrap is at 0:11)
    run('-sseof', '-11', '-i', main, '-t', '11', '-i', main, '-filter_complex',
        '[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a];[v]scale=1280:720[w]', '-map', '[w]', '-map', '[a]',
        '-c:v', 'libx264', '-crf', '22', '-preset', 'veryfast', '-c:a', 'aac', '-b:a', '128k', out)

def gradesheet(clip, out, grade, strengths):
    # One still for the owner to pick from: Now + each strength, 2x2 grid, labelled. Decodes one frame only.
    sel = 'select=eq(n\\,100)'; vf = grade_chain(grade)
    o = next(frames(clip, sel)).copy(); g = next(frames(clip, sel + ',' + vf)).copy()
    tiles = [('Now', o)] + [(f'{chr(65 + i)}  {int(s * 100)}%', mix(o, g, s)) for i, s in enumerate(strengths)]
    cols = 2; rows = -(-len(tiles) // cols); sheet = np.zeros((rows * 540, cols * 960, 3), np.uint8)
    for i, (lab, t) in enumerate(tiles):
        t = cv2.resize(t, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.putText(t, lab, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.putText(t, lab, (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        r, c = divmod(i, cols); sheet[r * 540:(r + 1) * 540, c * 960:(c + 1) * 960] = t
    cv2.imwrite(out, sheet); print('grade sheet', out, 'strengths', strengths)

# ---------- folder mode ----------
def find_inputs(folder):
    files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and not f.startswith(OURS)]
    vids = [f for f in files if f.lower().endswith(EXT_V) and '_30fps' not in f and '_x0.' not in f]
    auds = [f for f in files if f.lower().endswith(EXT_A)]
    if len(vids) != 1 or len(auds) != 1:
        sys.exit(f'STOP: need exactly one clip and one music file in {folder}; found clips {vids or "none"}, music {auds or "none"}')
    return os.path.join(folder, vids[0]), os.path.join(folder, auds[0])

def precheck(clip, speed, dissolve):
    """The v5 pre-check, no GPU: one line, plus whether it is safe to build."""
    w, h, fps, dur = probe(clip)
    if abs(w / h - 16 / 9) > 0.02: return False, f'PRE-CHECK: {w}x{h} is not 16:9. Never crop or pad; re-render 16:9 1920x1080.', fps
    check_speed(fps, speed)
    psnr = upscale_psnr(clip); fs = list(frames(clip, size=(480, 270))); _, ratio, thirds = check(fs, quiet=True)
    N = unit_frames(int(round(len(fs) * 30 / (fps * speed))), dissolve)
    up = psnr > 40; surge = max(thirds) > 2.5 * min(thirds); clean = ratio <= 5
    parts = [f'{w}x{h} {fps:g} fps' + (' (looks like an UPSCALED 480p render)' if up else ' (true 1080p)'),
             'loops cleanly' if clean else f'does NOT loop cleanly: will visibly reset every {N / FPS:.0f} s',
             f'last vs first x{ratio:.0f} of a normal step'] + (['speed surge, expect a pulse each loop'] if surge else [])
    return clean and not up, 'PRE-CHECK: ' + '; '.join(parts), fps

def free_outdir(folder):
    for i, n in enumerate(['FINAL'] + [f'FINAL-v5{"" if k == 0 else f"-{k + 1}"}' for k in range(20)]):
        d = os.path.join(folder, n)
        if not os.path.exists(d) or not os.listdir(d): return d
    sys.exit('STOP: no free FINAL folder name')

def speedtest(folder, s1, s2):
    t = time.time(); clip, _ = find_inputs(folder); _, _, fps, _ = probe(clip)
    for s in (s1, s2): check_speed(fps, s)
    tmp = os.path.join(tempfile.gettempdir(), 'ambient_work', 'speedtest'); os.makedirs(tmp, exist_ok=True)
    jobs, outs = [], []
    for s in (s1, s2):
        r = retime(clip, fps, s, f'{tmp}/x{s:g}.mp4'); o = f'{tmp}/x{s:g}_30fps.mp4'; outs.append(o)
        if not os.path.exists(o):
            jobs.append(subprocess.Popen([MODAL, 'run', os.path.join(HERE, 'modal_rife30.py'), '--clip', r, '--out', o],
                                         env=dict(os.environ, PYTHONIOENCODING='utf-8')))
    log(f'RIFE {s1:g}x and {s2:g}x on Modal (in parallel) ...')
    if any(j.wait() for j in jobs): sys.exit('Modal RIFE failed')
    font = 'C\\:/Windows/Fonts/arial.ttf'; inp, fc = [], []
    for i, (o, s) in enumerate(zip(outs, (s1, s2))):
        d = probe(o)[3]; k = max(1, int(-(-19 // (d - 1))))  # repeat with a 1 s dissolve to 20 s, so a wrap never looks like a speed fault
        i0 = len(inp) // 2; inp += ['-i', o] * k; cur = f'[{i0}:v]'
        for j in range(1, k):
            fc.append(f'{cur}[{i0 + j}:v]xfade=transition=fade:duration=1:offset={j * (d - 1):.3f}[p{i}{j}]'); cur = f'[p{i}{j}]'
        fc.append(f"{cur}trim=duration=20,setpts=PTS-STARTPTS,scale=720:405,drawtext=fontfile='{font}':text='{chr(65 + i)}   {s:g}x':"
                  f"x=20:y=16:fontsize=34:fontcolor=white:borderw=3[s{i}]")
    out = os.path.join(folder, f'SPEEDTEST-{os.path.basename(os.path.normpath(folder)).replace(" ", "-")}-A{s1:g}x-B{s2:g}x-20s.mp4')
    run(*inp, '-filter_complex', ';'.join(fc) + ';[s0][s1]vstack[v]', '-map', '[v]', '-t', '20', '-c:v', 'libx264', '-crf', '20',
        '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-an', out)
    log(f'speed test {out} ({time.time() - t:.0f} s). Reply A or B.')

# ---------- build ----------
def build(o):
    t = time.time(); tmp = os.path.join(tempfile.gettempdir(), 'ambient_work', o.name)
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    clip = o.clip
    if o.speed != 1:
        w, h, fps, _ = probe(clip); check_speed(fps, o.speed)
        clip = retime(clip, fps, o.speed, f'{tmp}/master_x{o.speed:g}.mp4'); t = lap('retime', t)
        log(f'retimed to {fps * o.speed:g} fps ({o.speed:g}x, same frames); RIFE to 30 fps next')
    if o.modal:
        src = clip if clip.startswith('http') else os.path.abspath(clip)
        modal('modal_ambient_unit.py', '--clip', src, '--outdir', tmp, '--fix', o.fix or 'auto', '--blend', str(o.blend),
              '--trim', str(o.trim), '--dissolve', str(o.dissolve))
        U = probe(f'{tmp}/unit.mp4'); U = int(round(U[3] * FPS)); t = lap('modal_unit', t)
    else:
        w, h, fps, dur = probe(clip); print(f'clip {w}x{h} {fps:.3f} fps {dur:.2f} s')
        if abs(w / h - 16 / 9) > 0.02: sys.exit('STOP: clip is not 16:9. Never crop or pad; ask the owner to re-render 16:9 1920x1080.')
        if abs(fps - 30) > 0.01:  # RIFE on a Modal GPU
            c30 = os.path.splitext(clip)[0] + '_30fps.mp4'
            if not os.path.exists(c30): modal('modal_rife30.py', '--clip', os.path.abspath(clip), '--out', os.path.abspath(c30))
            clip = c30
        fs = read_frames(clip, o.grade, o.strength); log(f'decoded {len(fs)} frames' + (f', grade {o.grade} at {o.strength:.0%}' if o.grade else ''))
        spikes = check(fs)[0]
        if o.fix: fs = fix_glitches(fs, [int(x) for x in o.fix.split(',')], tmp)
        elif spikes: print(f'NOTE: glitch frames {spikes} not fixed; rerun with --fix if they show')
        if o.blend > 1: fs = blend_frames(fs, o.blend)
        if o.trim: fs = fs[o.trim:-o.trim]
        unit = make_unit(fs, o.dissolve); del fs; U = len(unit)
        enc(f'{tmp}/unit.mp4', unit); del unit; t = lap('local_unit', t)
    K = max(1, round(o.minutes * 60 * FPS / U)); T = K * U / FPS
    am, info = gyre_audio(o.music, K * U * SR // FPS, o.lufs, o.tp, tmp); t = lap('music', t)
    open(f'{tmp}/list.txt', 'w').write("file 'unit.mp4'\n" * K)
    main = f'{tmp}/MAIN-{o.name}.mp4'
    run('-f', 'concat', '-safe', '0', '-i', f'{tmp}/list.txt', '-i', am, '-map', '0:v', '-map', '1:a', '-c', 'copy', '-movflags', '+faststart', main)
    t = lap('join', t); log(f'joined MAIN: {K} units of {U / FPS:.0f} s = {T // 60:.0f}m{T % 60:02.0f}s')
    fails = spec_gate(main)
    if info['peak'] > o.tp: fails.append(f'true peak {info["peak"]:.1f} > {o.tp}')
    q = upscale_psnr(main)  # never ship a file that is secretly 480p: above about 40 dB = upscaled 480p
    print(f'QUALITY: 480p-upscale test {q:.1f} dB ({"real 1080p" if q <= 40 else "LOOKS LIKE UPSCALED 480p"})')
    if q > 40: fails.append(f'looks like upscaled 480p ({q:.1f} dB)')
    ns, Ns = len(decode_audio(main)), K * U * SR // FPS  # decoded samples must equal MAIN exactly: extra = a gap at every wrap
    if ns != Ns: fails.append(f'audio {ns} samples, MAIN needs {Ns} (a {abs(ns - Ns) / SR * 1000:.0f} ms gap or overlap at the wrap)')
    m0 = gray(main, 0); step = np.abs(gray(main, 1 / 30) - m0).mean(); wrap = np.abs(m0 - gray(main)).mean()
    print(f'music {info["lufs"]:.1f} LUFS (target {o.lufs}), true peak {info["peak"]:.1f} dBTP; video join MAIN->MAIN {wrap:.2f} vs normal step {step:.2f}')
    if fails: sys.exit(f'GATE FAILED ({", ".join(fails)}): not delivered; files kept in {tmp}')
    chk = f'{tmp}/CHECK-loop-wrap-{o.name}-22s.mp4'; check_clip(main, chk); t = lap('gate_and_check', t)
    base = o.name[:-len(o.suffix) - 1] if o.suffix else o.name
    args = {'clip': os.path.abspath(o.clip), 'music': os.path.abspath(o.music), 'base_name': base, 'name': o.name, 'speed': o.speed,
            'dissolve': o.dissolve, 'minutes': o.minutes, 'fix': o.fix, 'blend': o.blend, 'trim': o.trim, 'tp': o.tp, 'channel': o.channel,
            'lufs': o.lufs, 'grade': o.grade, 'strength': o.strength, 'modal': o.modal, 'timings_s': TIMES, 'v': 5}
    os.makedirs(o.outdir, exist_ok=True)
    for f in (main, chk): shutil.move(f, os.path.join(o.outdir, os.path.basename(f)))
    json.dump(args, open(os.path.join(o.outdir, 'build_args.json'), 'w'), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    mf = os.path.join(o.outdir, os.path.basename(main))
    log(f'DONE: {mf} ({os.path.getsize(mf) / 1e6:.0f} MB, {T // 60:.0f}m{T % 60:02.0f}s) + CHECK clip (wrap at 0:11). Timings {TIMES}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['go', 'speedtest', 'check', 'gradesheet', 'build', 'regrade']); ap.add_argument('clip')
    ap.add_argument('music', nargs='?'); ap.add_argument('name', nargs='?'); ap.add_argument('outdir', nargs='?')
    ap.add_argument('--minutes', type=float, default=5); ap.add_argument('--dissolve', type=float, default=2.0)
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--channel', choices=['day', 'night'], default='day')
    ap.add_argument('--lufs', type=float)  # default: the channel's level in config.json (-14.8)
    ap.add_argument('--tp', type=float, default=-1.0)  # true-peak ceiling, dBTP
    ap.add_argument('--grade'); ap.add_argument('--strength', type=float, default=1.0)
    ap.add_argument('--strengths', default='0.7,1.0,1.3'); ap.add_argument('--suffix'); ap.add_argument('--music', dest='music_opt')
    ap.add_argument('--fix', default=''); ap.add_argument('--blend', type=int, default=0)  # --blend 5: always for MiniMax clips
    ap.add_argument('--trim', type=int, default=0)  # --trim 12: drop this many frames at each end (MiniMax's ends jump)
    ap.add_argument('--modal', action='store_true'); ap.add_argument('--anyway', action='store_true')
    ap.add_argument('--out')  # go: output folder (default <folder>\FINAL, or FINAL-v5 if FINAL is in use)
    o = ap.parse_args()
    if o.mode == 'gradesheet': return gradesheet(o.clip, o.music, o.grade, [float(x) for x in o.strengths.split(',')])
    if o.mode == 'speedtest': return speedtest(o.clip, float(o.music), float(o.name))
    if o.mode == 'check':
        print(precheck(o.clip, o.speed, o.dissolve)[1]); return check(list(frames(o.clip, size=(480, 270))))
    if o.mode == 'go':
        folder = os.path.abspath(o.clip); o.clip, o.music = find_inputs(folder)
        o.name = o.name or os.path.basename(folder).replace(' ', '-'); o.outdir = o.out or free_outdir(folder); o.modal = not o.grade
        t = time.time(); ok, line, fps = precheck(o.clip, o.speed, o.dissolve); lap('precheck', t); print(line, flush=True)
        if not ok and not o.anyway: sys.exit('STOP before any GPU spend: re-render (prompts file), or add --anyway to build it as is.')
        est = 4 + o.minutes * 0.25
        print(f'ESTIMATE: about {est:.0f} min ({"Modal GPU for the frames, about 3 min, about $0.05-0.15" if o.modal else "the local PC, grade build, no cost"}; '
              f'join + gate on the local PC). Output: {o.outdir}', flush=True)
    if o.mode == 'regrade':  # rerun a finished build from its MASTER with a new grade: one encode, nothing re-encoded twice
        src = os.path.abspath(o.clip); a = json.load(open(os.path.join(src, 'build_args.json')))
        if not o.suffix or not o.grade: sys.exit('regrade needs --grade and --suffix (e.g. --grade night_dark --suffix NIGHT-DARK)')
        out = o.music
        o.clip, o.music = a['clip'], o.music_opt or a['music']
        o.name = f'{a["base_name"]}-{o.suffix}'; o.outdir = out or os.path.join(os.path.dirname(src), f'FINAL-{o.suffix}')
        for k in ('dissolve', 'minutes', 'fix', 'blend', 'trim', 'tp'): setattr(o, k, a[k])
        o.speed = a.get('speed', 1.0); o.modal = False
        if '--channel' not in sys.argv: o.channel = 'night' if 'NIGHT' in o.suffix.upper() else a['channel']
        log(f'regrade {a["base_name"]} from master {a["clip"]} -> {o.outdir}')
    if o.music_opt and o.mode != 'regrade': o.music = o.music_opt
    if o.lufs is None: o.lufs = P.channel_lufs(o.channel)
    if o.modal and o.grade: sys.exit('--modal is for an ungraded build only; grades run locally')
    if not (o.music and o.name and o.outdir): sys.exit('build needs CLIP MUSIC NAME OUTDIR')
    build(o)

if __name__ == '__main__':
    main()
