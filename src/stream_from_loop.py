"""MAIN from a ready flow_loop unit + two songs (2026-11-29: ~7 min, 2 songs crossfaded, Gyre loops MAIN).
Usage: python -I -u stream_from_loop.py LOOP.mp4 SONG1 SONG2 NAME OUTDIR [--xf 8] [--lufs -14.8]
Song 1 crossfades into song 2 (equal power, --xf s). MAIN = whole loop units (video concat-copied, never re-encoded),
audio frame 0 = 0:00 of song 1, song 2's end rings out over MAIN's start so the Gyre wrap flows.
Writes MAIN-<NAME>.mp4 + CHECK-loop-wrap-<NAME>-19s.mp4 (last unit -> first unit, full 1080, video copied).
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ambient_gyre as ag

ap = argparse.ArgumentParser()
for k in ('loop', 'song1', 'song2', 'name', 'outdir'): ap.add_argument(k)
ap.add_argument('--xf', type=float, default=8.0); ap.add_argument('--lufs', type=float, default=-14.8)
a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

def probe(f, *e):
    return json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', *e, f], capture_output=True, check=True).stdout)
v = probe(a.loop, '-select_streams', 'v:0', '-count_packets', '-show_entries', 'stream=nb_read_packets,width,height,r_frame_rate')['streams'][0]
uf = int(v['nb_read_packets']); assert (v['width'], v['height'], v['r_frame_rate']) == (1920, 1080, '30/1'), v
unit_s = uf / 30

s1, s2 = ag.decode_audio(a.song1), ag.decode_audio(a.song2); X = int(a.xf * ag.SR)
t = (np.arange(X) + 0.5) / X; fo, fi = np.cos(t * np.pi / 2)[:, None], np.sin(t * np.pi / 2)[:, None]
track = np.concatenate([s1[:-X], s1[-X:] * fo + s2[:X] * fi, s2[X:]])
L = len(track) / ag.SR
K = int((L - 4.0) // unit_s)  # whole units that fit inside one pass of the two songs (4 s left for the ring-out)
Ns = round(K * unit_s * ag.SR)
print(f'songs {len(s1)/ag.SR:.1f} s + {len(s2)/ag.SR:.1f} s, crossfade {a.xf:.0f} s -> {L:.1f} s; MAIN = {K} x {unit_s:.2f} s = {K*unit_s:.1f} s '
      f'(song 2 trimmed by {L - K*unit_s:.1f} s, rings out over 0:00)', flush=True)

tmp = tempfile.mkdtemp(prefix='sfl_', dir=os.environ.get('TEMP'))
ag.write_wav(f'{tmp}/two.wav', track)
am, info = ag.gyre_audio(f'{tmp}/two.wav', Ns, a.lufs, -1.0, tmp)

with open(f'{tmp}/list.txt', 'w') as f: f.write(f"file '{os.path.abspath(a.loop)}'\n" * K)
main = os.path.join(a.outdir, f'MAIN-{a.name}.mp4')
ag.run('-f', 'concat', '-safe', '0', '-i', f'{tmp}/list.txt', '-i', am, '-map', '0:v', '-map', '1:a', '-c', 'copy', '-movflags', '+faststart', main)

# spec gate
p = probe(main, '-show_entries', 'format=duration,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,sample_rate,channels,bit_rate')
st = {s['codec_type']: s for s in p['streams']}; tot = int(p['format']['bit_rate']) / 1000
vk, ak = int(st['video']['bit_rate']) / 1000, int(st['audio']['bit_rate']) / 1000
ok = (st['video']['codec_name'] == 'h264' and st['video']['pix_fmt'] == 'yuv420p' and st['video']['width'] == 1920 and st['video']['height'] == 1080
      and st['video']['r_frame_rate'] == '30/1' and 4500 <= vk <= 6000 and tot <= 6000 and st['audio']['sample_rate'] == '44100'
      and st['audio']['channels'] == 2 and 192 <= ak <= 320)
# keyframes: Gyre/YouTube reject an interval over 4 s ("keyframe frequency 8.7 s", Blue Stream Ocean, 2026-11-30)
kf = [float(x) for x in subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-skip_frame', 'nokey', '-show_entries',
      'frame=pts_time', '-of', 'csv=p=0', '-read_intervals', f'%+{3*unit_s+1:.0f}', main], capture_output=True, text=True).stdout.replace(',', ' ').split()]
kgap = max(b - a for a, b in zip(kf, kf[1:])) if len(kf) > 1 else 999
print(f'max keyframe gap {kgap:.2f} s (limit 4)', flush=True); ok = ok and kgap <= 4.0
print(f"MAIN {float(p['format']['duration']):.2f} s, video {vk:.0f} kbps, total {tot:.0f} kbps, audio {ak:.0f} kbps 44.1 kHz, "
      f"{info['lufs']:.1f} LUFS, peak {info['peak']:.1f} dBTP -> GATE {'PASS' if ok else 'FAILED'}", flush=True)

# check clip: last unit -> first unit (video copied, audio = the same samples of MAIN's track)
wav = f'{tmp}/am.wav'; ag.run('-i', am, '-c:a', 'pcm_f32le', wav)
U = round(unit_s * ag.SR); aa = ag.decode_audio(wav)[:Ns]; ag.write_wav(f'{tmp}/chk.wav', np.concatenate([aa[-U:], aa[:U]]))
with open(f'{tmp}/l2.txt', 'w') as f: f.write(f"file '{os.path.abspath(a.loop)}'\n" * 2)
chk = os.path.join(a.outdir, f'CHECK-loop-wrap-{a.name}-{round(2*unit_s)}s.mp4')
ag.run('-f', 'concat', '-safe', '0', '-i', f'{tmp}/l2.txt', '-i', f'{tmp}/chk.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
       '-c:a', 'aac', '-b:a', '256k', '-ar', '44100', chk)
json.dump({'loop': os.path.abspath(a.loop), 'song1': os.path.abspath(a.song1), 'song2': os.path.abspath(a.song2), 'xf': a.xf,
           'units': K, 'unit_s': unit_s, **info}, open(os.path.join(a.outdir, 'build_args.json'), 'w'), indent=1)
import shutil; shutil.rmtree(tmp, ignore_errors=True)
print('wrote', main, 'and', chk); sys.exit(0 if ok else 1)
