"""«الفوري برو»: the fast model taught to write the vowels too. The fast model itself is not touched.

Starts from the fast model as it is in the app (three quarters of the way from Abdou/quran-asr-tiny,
MIT, to our first lesson). Its 29 letters become letter+vowel pieces (بَ بِ بُ بْ بّ …), each beginning as
a copy of its letter, so on the first step it hears letters exactly as before; only the vowels are new.
Writing a letter with its vowel as one piece keeps it as fast and nearly as small as the old one.
It is kept only at a moment when its letters are no worse than the fast model's on the same clips.
"""
import concurrent.futures as cf, glob, io, json, math, os, random, sys, time, urllib.request
import numpy as np, soundfile as sf, librosa, torch
import torch.nn.functional as F
import pyarrow.parquet as pq
sys.path.insert(0, 'm/code')
from quran_asr import features, model as model_mod, text, quran, config as config_mod  # noqa: E402

E = os.environ.get
BUDGET, T0 = float(E('HOURS', '4.7')) * 3600, time.time()
N_REC, STEPS, EVERY = int(E('RECITER_CLIPS', '9000')), int(E('STEPS', '9000')), int(E('EVERY', '200'))
FROZEN = int(E('FROZEN', '2'))
random.seed(5); np.random.seed(5); torch.manual_seed(5); torch.set_num_threads(os.cpu_count())
say = lambda *a: print(*a, flush=True)

# ---------------------------------------------------------------- the text with its vowels
FA, KA, DA, SU, SH = '\u064e', '\u0650', '\u064f', '\u0652', '\u0651'
MARK = {FA: FA, KA: KA, DA: DA, '\u06e1': SU, '\u064b': '\u064b', '\u08f0': '\u064b', '\u064d': '\u064d',
        '\u08f2': '\u064d', '\u064c': '\u064c', '\u08f1': '\u064c'}  # U+0652 in this text only marks a silent alif


def vowelled(words, end=True):
    """[(letter, marks)] with ('▁','') between words; the letters are exactly text.normalize's."""
    out = []
    for w in words:
        cur, sh = [], False
        for c in w:
            if c == SH:
                if len(cur) > 1:  # a doubling at the head of a word is only there when joined to the one before
                    cur[-1][1] = SH + cur[-1][1]
            elif c in MARK:
                if cur:
                    cur[-1][1] = (SH if SH in cur[-1][1] else '') + MARK[c]
            else:
                f = text._FOLD.get(c, c)
                if not text._is_mark(c) and f in text.TOKEN_ID and f != text.WORD:
                    cur.append([f, ''])
        s = ''.join(x[0] for x in cur)
        if not cur:
            continue
        if out and s not in ('ا', 'ي'):
            out.append([text.WORD, ''])
        out += cur
    if end and out:  # a reciter stops on a still letter: the last vowel is not heard
        if len(out) > 1 and out[-2][1].endswith('\u064b'):
            out[-2][1] = out[-2][1][:-1] + FA
        out[-1][1] = ''
    return [tuple(x) for x in out]


hafs = quran.load_hafs('qdata')
LABEL = {k: vowelled(ws) for k, ws in hafs.items()}
bad = [k for k in LABEL if ''.join(' ' if l == text.WORD else l for l, _ in LABEL[k]) != quran.hafs_label(hafs, *k)]
assert not bad, bad[:5]
pieces = sorted({p for v in LABEL.values() for p in v} | {(l, '') for l in text.LETTERS},
                key=lambda p: (text.TOKEN_ID[p[0]], p[1]))
VOCAB = [('', '')] + pieces
ID = {p: i for i, p in enumerate(VOCAB)}
TOKENS = [text.BLANK] + [l + m for l, m in pieces]
say(f'{len(TOKENS)} pieces')


# ---------------------------------------------------------------- the two models
def load_old():
    a = torch.load('m/model.pt', map_location='cpu', weights_only=False)
    b = torch.load('ctc2.pt', map_location='cpu', weights_only=False)['model']
    sd = {k: .25 * v + .75 * b[k] if v.is_floating_point() else v for k, v in a['model'].items()}
    m = model_mod.build(config_mod._wrap(a['model_config']), len(text.VOCAB))
    m.load_state_dict(sd)
    return m.eval(), a['model_config'], sd


old, model_config, sd = load_old()
m = model_mod.build(config_mod._wrap(model_config), len(VOCAB))
src = torch.tensor([0] + [text.TOKEN_ID[l] for l, _ in pieces])
many = torch.bincount(src).float()
new = dict(sd)
new['head.weight'] = sd['head.weight'][src].clone()
new['head.bias'] = (sd['head.bias'][src] - many[src].log()).clone()
m.load_state_dict(new)
for mod in m.modules():
    if isinstance(mod, model_mod.MaskedBatchNorm):
        mod.requires_grad_(False)
for part in (m.subsample, m.input_norm, *m.blocks[:FROZEN]):
    part.requires_grad_(False)

# ---------------------------------------------------------------- recordings
NAMES = {'Al-Faatihah': 1, 'Al-Asr': 103, 'Al-Humazah': 104, 'Al-Kauthar': 108, 'Al-Kafiroon': 109, 'An-Nasr': 110,
         'Al-Masad': 111, 'Al-Ikhlas': 112, 'Al-Falaq': 113, 'An-Nas': 114, 'Ayat al-Kursi': 2}
RECITERS = [l.strip().strip("',") for l in open('tool/finetune.py').read().split('RECITERS = [')[1].split(']')[0].replace(',', '\n').split('\n') if l.strip()]
ASIDE = {2, 3, 17, 18, 37, 78}
i16 = lambda w: (np.clip(w, -1, 1) * 32767).astype(np.int16)
f32 = lambda w: w.astype(np.float32) / 32767

by_text = {}
for (s, a) in LABEL:
    by_text.setdefault((s, quran.hafs_label(hafs, s, a).replace('ا', '')), (s, a))
people = []
for f in sorted(glob.glob('real/**/*.parquet', recursive=True)):
    for r in pq.read_table(f, columns=['audio', 'Surah', 'Aya', 'final_label', 'reciter_id']).to_pylist():
        k = by_text.get((NAMES.get(r['Surah'], 0), text.normalize(r['Aya'] or '').replace('ا', '')))
        if not k:
            continue
        try:
            w, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
            w = librosa.resample(w.mean(axis=1), orig_sr=sr, target_sr=16000) if sr != 16000 else w.mean(axis=1)
        except Exception:
            continue
        if 8000 <= len(w) <= 20 * 16000:
            people.append({'w': i16(w), 'k': k, 'label': r['final_label'], 'who': r['reciter_id']})
if E('SMOKE'):
    people = random.sample(people, 160)
judged = [p for p in people if p['label'] == 'correct']
test_who = {p['who'] for p in people if p['label'] in ('correct', 'in_correct')}
rest = [p for p in people if p['label'] is None and p['who'] not in test_who]


def fetch(job):
    folder, k = job
    for t in range(2):
        try:
            u = urllib.request.Request(f'https://everyayah.com/data/{folder}/{k[0]:03d}{k[1]:03d}.mp3', headers={'User-Agent': 'Mozilla/5.0'})
            w = librosa.load(io.BytesIO(urllib.request.urlopen(u, timeout=60).read()), sr=16000)[0]
            return {'w': i16(w), 'k': k, 'who': folder} if 8000 <= len(w) <= 20 * 16000 else None
        except urllib.error.HTTPError:
            return None
        except Exception:
            time.sleep(2)


def reciters(keys, n):
    jobs = [(RECITERS[i % len(RECITERS)], k) for i, k in enumerate(keys)][: int(n * 1.25) + 4]
    with cf.ThreadPoolExecutor(6) as ex:
        return [x for x in ex.map(fetch, jobs) if x][:n]


import urllib.error
near = [k for k in LABEL if k[0] not in ASIDE and 3 <= len(hafs[k]) <= 24]
far = [k for k in LABEL if k[0] in ASIDE and 4 <= len(hafs[k]) <= 22]
random.shuffle(near); random.shuffle(far)
dev_keys, near = near[:200], near[200:]
rounds = []
while len(rounds) < N_REC * 1.3 + 50:
    random.shuffle(near); rounds += near
small = bool(E('SMOKE'))
train_rec = reciters(rounds, N_REC)
dev_rec = reciters(dev_keys, 12 if small else 110)
test_rec = reciters(far, 16 if small else 220)
hrs = lambda c: sum(len(p['w']) for p in c) / 16000 / 3600
say(f'reciters: train {len(train_rec)} ({hrs(train_rec):.1f} h) dev {len(dev_rec)} aside {len(test_rec)} | {(time.time() - T0) / 60:.0f} min')


# ---------------------------------------------------------------- measuring
@torch.no_grad()
def ids(model, w):
    f = features.fbank(torch.from_numpy(f32(w)))
    lp, ln = model(f[None], torch.tensor([f.shape[0]]))
    return model_mod.greedy_decode(lp, ln)[0]


def pairs(h, r):
    """Letters lined up between what was heard and the text: (edits, [(heard piece, true piece)])."""
    n, k = len(h), len(r)
    d = np.zeros((n + 1, k + 1), np.int32); d[:, 0] = range(n + 1); d[0] = range(k + 1)
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (h[i - 1][0] != r[j - 1][0]))
    i, j, out = n, k, []
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + (h[i - 1][0] != r[j - 1][0]):
            if h[i - 1][0] == r[j - 1][0]:
                out.append((h[i - 1], r[j - 1]))
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[n, k]), out


def score(model, clips, vocab=None):
    """(letters wrong %, vowels wrong % among the letters heard right that carry one)"""
    model.eval(); e = t = vb = vt = 0
    for p in clips:
        r = [x for x in LABEL[p['k']] if x[0] != text.WORD]
        h = ids(model, p['w'])
        h = [vocab[i] for i in h] if vocab else [(text.VOCAB[i], '') for i in h]
        a, prs = pairs([x for x in h if x[0] != text.WORD], r)
        e, t = e + a, t + len(r)
        for x, y in prs:
            if y[1] and not (y[1] == SU):
                vt += 1; vb += x[1].replace(SH, '') != y[1].replace(SH, '')
    return 100 * e / max(1, t), 100 * vb / max(1, vt)


keep = [p for p in rest if score(old, [p])[0] <= 40]
whos = sorted({p['who'] for p in keep}, key=str); random.shuffle(whos)
dw = set(whos[: max(1, len(whos) // 12)])
dev_people, train_people = [p for p in keep if p['who'] in dw], [p for p in keep if p['who'] not in dw]
say(f'people: train {len(train_people)} ({hrs(train_people):.1f} h) dev {len(dev_people)} judged correct {len(judged)}')

# Places where Warsh reads another vowel than Hafs: does it write what is SAID, or what it knows by heart?
W = [((2, 177), 'ٱلۡبِرَّ', 'ٱلۡبِرُّ'), ((2, 10), 'يَكۡذِبُونَ', 'يُكَذِّبُونَ'), ((111, 4), 'حَمَّالَةَ', 'حَمَّالَةُ'), ((36, 5), 'تَنزِيلَ', 'تَنزِيلُ'),
     ((7, 26), 'وَلِبَاسُ', 'وَلِبَاسَ'), ((3, 146), 'قَٰتَلَ', 'قُتِلَ')]
said = []
for k, hw, ww in W:
    ws = hafs[k]
    at = [i for i, x in enumerate(ws) if vowelled([x], False) == vowelled([hw], False)]
    if not at:
        say('no such word', k, hw); continue
    lab = {}
    for name, w in (('hafs', hw), ('warsh', ww)):
        lab[name] = vowelled(ws[:at[0]] + [w] + ws[at[0] + 1:])
    for name, folders in (('hafs', RECITERS[:6]), ('warsh', ['warsh/warsh_ibrahim_aldosary_128kbps', 'warsh/warsh_yassin_al_jazaery_64kbps', 'warsh/warsh_Abdul_Basit_128kbps'])):
        for fo in folders:
            c = fetch_long = None
            try:
                u = urllib.request.Request(f'https://everyayah.com/data/{fo}/{k[0]:03d}{k[1]:03d}.mp3', headers={'User-Agent': 'Mozilla/5.0'})
                c = librosa.load(io.BytesIO(urllib.request.urlopen(u, timeout=60).read()), sr=16000)[0][: 100 * 16000]
            except Exception:
                continue
            said.append((name, k, lab, i16(c)))
say(f'places where the vowel is different in another reading: {len(said)} clips')


@torch.no_grad()
def by_ear(model):
    model.eval(); got = {'hafs': [0, 0], 'warsh': [0, 0]}
    for name, k, lab, w in said:
        f = features.fbank(torch.from_numpy(f32(w)))
        lp, ln = model(f[None], torch.tensor([f.shape[0]]))
        c = {}
        for v in lab:
            t = torch.tensor([ID.get(x, ID[(x[0], '')]) for x in lab[v]])
            c[v] = float(F.ctc_loss(lp.transpose(0, 1), t, ln, torch.tensor([len(t)]), blank=0, reduction='sum'))
        got[name][1] += 1; got[name][0] += min(c, key=c.get) == name
    return ' | '.join(f'{n} {a}/{b}' for n, (a, b) in got.items())


def report(model, name, vocab=None):
    for tag, c in (('people judged correct', judged), ('reciters, surahs never trained on', test_rec)):
        a, b = score(model, c, vocab)
        say(f'RESULT {name} | {tag} ({len(c)}): letters wrong {a:.2f}%' + (f' | vowels wrong {b:.2f}%' if vocab else ''))
    if vocab:
        say(f'RESULT {name} | vowel written as it was said: {by_ear(model)}')


report(old, 'fast (old)')
report(m, 'pro before the lesson', VOCAB)
o1, o2 = score(old, dev_people)[0], score(old, dev_rec)[0]
say(f'dev, the old one: people {o1:.2f}% reciters {o2:.2f}%')

# ---------------------------------------------------------------- the lesson
LR = float(E('LR', '6e-5'))
opt = torch.optim.AdamW([{'params': [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith('head')], 'k': 1},
                         {'params': m.head.parameters(), 'k': 12}], lr=LR, weight_decay=1e-3)


def rough(w, studio):
    w = f32(w) * random.uniform(.25, 1)
    if random.random() < (.7 if studio else .3):
        w = w + np.random.normal(0, math.sqrt(float(np.mean(w * w)) + 1e-9) / 10 ** (random.uniform(8, 30) / 20), len(w)).astype(np.float32)
    return np.clip(w, -1, 1)


def batch(pool, studio, sec):
    out, tot = [], 0
    while tot < sec * 16000:
        p = random.choice(pool); out.append((rough(p['w'], studio), LABEL[p['k']])); tot += len(p['w'])
    return out


def step():
    m.train()
    for mod in m.modules():
        if isinstance(mod, model_mod.MaskedBatchNorm):
            mod.eval()
    items = batch(train_people, False, 12) + batch(train_rec, True, 48)
    fs = [features.fbank(torch.from_numpy(w)) for w, _ in items]
    ln = torch.tensor([f.shape[0] for f in fs])
    x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True)
    tg = [torch.tensor([ID[p] for p in r]) for _, r in items]
    lp, ol = m(x, ln)
    loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(tg), ol, torch.tensor([len(t) for t in tg]), blank=0, zero_infinity=True)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 5.0)
    opt.step()
    return float(loss.detach())


best, kept, n, ls = 1e9, None, 0, []


def save(name, state, n):
    torch.save({'model': state, 'model_config': model_config, 'tokens': TOKENS, 'step': n}, name)


while n < STEPS and time.time() - T0 < BUDGET:
    done = max(n / STEPS, (time.time() - T0) / BUDGET)
    for g in opt.param_groups:
        g['lr'] = LR * g['k'] * min(1, (n + 1) / 100) * max(.05, .5 * (1 + math.cos(math.pi * done)))
    ls.append(step()); n += 1
    if n % (5 if small else 50) == 0:
        say(f'step {n} loss {np.mean(ls[-50:]):.3f} | {(time.time() - T0) / 60:.0f} min')
    if n % EVERY == 0:
        (a, va), (b, vb) = score(m, dev_people, VOCAB), score(m, dev_rec, VOCAB)
        ok = a <= o1 + .15 and b <= o2 + .15  # the letters are no worse than the old one's
        s = va + vb + 2 * (a + b)
        if ok and s < best:
            best, kept = s, {k: v.clone() for k, v in m.state_dict().items()}
            save('tuned.pt', kept, n)
        save('last.pt', m.state_dict(), n)
        say(f'dev {n}: letters people {a:.2f}% reciters {b:.2f}% | vowels people {va:.2f}% reciters {vb:.2f}%{"  <- kept" if ok and s == best else ""}')

report(m, 'pro, last step', VOCAB)
if kept is None:
    say('RESULT at no step were its letters as good as the old one: nothing to ship'); sys.exit(0)
m.load_state_dict(kept)
report(m, 'pro, kept', VOCAB)
