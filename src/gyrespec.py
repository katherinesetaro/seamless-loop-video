"""Full Gyre/YouTube spec audit of whole MP4 files. usage: python -I gyrespec.py FILE..."""
import json, subprocess, sys
def pr(f, *a): return json.loads(subprocess.run(['ffprobe', '-v', 'error', '-of', 'json', *a, f], capture_output=True, text=True).stdout)
for f in sys.argv[1:]:
    p = pr(f, '-show_format', '-show_streams'); v = [s for s in p['streams'] if s['codec_type'] == 'video'][0]
    a = [s for s in p['streams'] if s['codec_type'] == 'audio'][0]
    fr = pr(f, '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags')['packets']
    pts = sorted(float(x['pts_time']) for x in fr); kf = sorted(float(x['pts_time']) for x in fr if 'K' in x['flags'])
    d = [b - a_ for a_, b in zip(pts, pts[1:])]
    kg = max(b - a_ for a_, b in zip(kf, kf[1:])) if len(kf) > 1 else 999
    with open(f, 'rb') as h: head = h.read(64 * 1024)
    faststart = head.find(b'moov') != -1 and (head.find(b'mdat') == -1 or head.find(b'moov') < head.find(b'mdat'))
    dur = float(p['format']['duration']); tot = int(p['format']['bit_rate']) / 1000
    rows = [('video codec', v['codec_name'], v['codec_name'] == 'h264'), ('profile', v.get('profile'), v.get('profile') in ('High', 'Main')),
            ('size', f"{v['width']}x{v['height']}", (v['width'], v['height']) == (1920, 1080)), ('pix_fmt', v['pix_fmt'], v['pix_fmt'] == 'yuv420p'),
            ('fps r/avg', f"{v['r_frame_rate']} / {v['avg_frame_rate']}", v['r_frame_rate'] == v['avg_frame_rate'] == '30/1'),
            ('frame step min/max', f'{min(d):.4f} / {max(d):.4f} s', abs(min(d) - 1/30) < 0.002 and abs(max(d) - 1/30) < 0.002),
            ('frames', f"{len(pts)} (= {dur*30:.0f} expected)", abs(len(pts) - dur * 30) <= 2),
            ('keyframes', f'{len(kf)}, max gap {kg:.2f} s', kg <= 4.0), ('first frame keyframe', kf[0] if kf else None, bool(kf) and kf[0] == pts[0]),
            ('total bitrate', f'{tot:.0f} kbps', tot <= 6000), ('audio', f"{a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch {int(a.get('bit_rate', 0))//1000} kbps",
             a['codec_name'] == 'aac' and a['sample_rate'] == '44100' and a['channels'] == 2),
            ('audio/video length', f"{float(a['duration']):.2f} / {float(v['duration']):.2f} s", abs(float(a['duration']) - float(v['duration'])) < 0.1),
            ('faststart (moov first)', faststart, faststart)]
    print(f'\n== {f}'); bad = 0
    for n, val, ok in rows: print(f"  {'OK  ' if ok else 'FAIL'} {n}: {val}"); bad += not ok
    print(f"  -> {'ALL PASS' if not bad else str(bad) + ' FAIL'}")
