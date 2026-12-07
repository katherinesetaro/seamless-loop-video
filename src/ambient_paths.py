"""Where the owner's ambient folder is, and the per-channel loudness. Stdlib only (the Modal venv imports it too).

The folder has been renamed three times (ambient-hour -> Fall Foilage -> AMBIENT HOUR). Never hardcode it:
ROOT is the folder that holds logo_intro\\logo_intro_AI_depth_Use_all_Youtube.mp4. It is cached in config.json and
found again automatically (search under Documents) if it moves. AMBIENT_ROOT in the environment overrides both.
"""
import glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, 'config.json')
LOGO_REL = os.path.join('logo_intro', 'logo_intro_AI_depth_Use_all_Youtube.mp4')
DEFAULTS = {'root': '', 'lufs': {'day': -14.8, 'night': -14.8}}


def load():
    c = json.loads(json.dumps(DEFAULTS))
    if os.path.exists(CONFIG): c.update(json.load(open(CONFIG, encoding='utf-8')))
    return c


def save(c): json.dump(c, open(CONFIG, 'w', encoding='utf-8'), indent=2)


def find_root():
    env = os.environ.get('AMBIENT_ROOT')
    if env and os.path.exists(os.path.join(env, LOGO_REL)): return env
    c = load()
    if c['root'] and os.path.exists(os.path.join(c['root'], LOGO_REL)): return c['root']
    docs = os.path.join(os.path.expanduser('~'), 'Documents')
    hits = glob.glob(os.path.join(docs, '*', LOGO_REL)) + glob.glob(os.path.join(docs, '*', '*', LOGO_REL))
    if not hits: raise SystemExit(f'ambient folder not found: no {LOGO_REL} under {docs}. Ask the owner where it went.')
    root = os.path.dirname(os.path.dirname(max(hits, key=os.path.getmtime)))
    if c['root'] != root: print(f'ambient folder is now {root} (was {c["root"] or "unset"}); saved to config.json')
    c['root'] = root; save(c)
    return root


def channel_lufs(channel): return float(load()['lufs'][channel])
