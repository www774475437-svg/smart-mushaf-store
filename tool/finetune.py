"""A first, small lesson for the fast recitation model on ordinary people's phone recordings.

Starts from Abdou/quran-asr-tiny (MIT; its own code is used for the model and the features) and
goes on training it, gently, on two things mixed half and half:
  - RetaSy/quranic_audio_dataset: volunteers reading short ayahs into their phones (the clips
    the annotators judged are kept aside for measuring; no reciter is on both sides);
  - everyayah.com reciters across the whole Quran, so it does not forget what it knows.
Runs on a free build machine without a graphics card, so it is short on purpose: the point is to
learn whether this road helps before any money is spent.
"""
import gc, glob, io, json, math, os, random, resource, sys, time, urllib.request

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq

sys.path.insert(0, 'm/code')
from quran_asr import features, model as model_mod, text, quran, config as config_mod  # noqa: E402

BUDGET = float(os.environ.get('HOURS', '3.3')) * 3600
T0 = time.time()
random.seed(3)
np.random.seed(3)
torch.manual_seed(3)
torch.set_num_threads(4)

QURAN = {'Al-Asr', 'Al-Faatihah', 'Al-Falaq', 'Al-Humazah', 'Al-Ikhlas', 'Al-Kafiroon', 'Al-Kauthar', 'Al-Masad', 'An-Nas', 'An-Nasr', 'Ayat al-Kursi'}
RECITERS = [
    'Husary_64kbps', 'Alafasy_64kbps', 'Minshawy_Murattal_128kbps', 'Abu_Bakr_Ash-Shaatree_128kbps',
    'Hudhaify_128kbps', 'Abdurrahmaan_As-Sudais_192kbps', 'Ghamadi_40kbps', 'MaherAlMuaiqly128kbps',
    'Hani_Rifai_192kbps', 'Nasser_Alqatami_128kbps', 'Yasser_Ad-Dussary_128kbps', 'Abdullah_Basfar_192kbps',
    'Maher_AlMuaiqly_64kbps', 'Alafasy_128kbps', 'Saood_ash-Shuraym_128kbps', 'Fares_Abbad_64kbps',
    'Abdullaah_3awwaad_Al-Juhaynee_128kbps', 'Khaalid_Abdullaah_al-Qahtaanee_192kbps', 'Abdul_Basit_Murattal_192kbps', 'Abdul_Basit_Mujawwad_128kbps',
    'Husary_128kbps', 'Husary_128kbps_Mujawwad', 'Ahmed_ibn_Ali_al-Ajamy_128kbps_ketaballah.net', 'Muhammad_Ayyoub_128kbps',
    'Muhammad_Jibreel_128kbps', 'Ali_Jaber_64kbps', 'Akram_AlAlaqimy_128kbps', 'Muhsin_Al_Qasim_192kbps',
    'Salaah_AbdulRahmaan_Bukhatir_128kbps', 'Mohammad_al_Tablaway_128kbps', 'Mustafa_Ismail_48kbps', 'Ibrahim_Akhdar_32kbps',
    'Ayman_Sowaid_64kbps', 'Yaser_Salamah_128kbps', 'Abdullah_Matroud_128kbps', 'Mahmoud_Ali_Al_Banna_32kbps',
    'aziz_alili_128kbps', 'Sahl_Yassin_128kbps', 'Salah_Al_Budair_128kbps', 'Nabil_Rifa3i_48kbps',
    'khalefa_al_tunaiji_64kbps', 'Ali_Hajjaj_AlSuesy_128kbps', 'Karim_Mansoori_40kbps',
]
KEPT_ASIDE = {2, 3, 17, 18, 37, 78}  # the pages the app is measured on come from these surahs


def load_model():
    ck = torch.load('m/model.pt', map_location='cpu', weights_only=False)
    m = model_mod.build(config_mod._wrap(ck['model_config']), len(text.VOCAB))
    m.load_state_dict(ck['model'])
    return m, ck['model_config']


@torch.no_grad()
def hear(m, waves):
    m.eval()
    out = []
    for w in waves:
        f = features.fbank(torch.from_numpy(w))
        lp, ln = m(f[None], torch.tensor([f.shape[0]]))
        out.append(text.decode(model_mod.greedy_decode(lp, ln)[0]))
    return out


def errors(hyps, refs):
    ce = ct = we = wt = 0
    for h, r in zip(hyps, refs):
        a, b, c, d, *_ = text.error_counts(h, r)
        ce, ct, we, wt = ce + a, ct + b, we + c, wt + d
    return 100 * ce / max(1, ct), 100 * we / max(1, wt)


# ---------------------------------------------------------------- the people's recordings
people = []
for f in sorted(glob.glob('real/**/*.parquet', recursive=True)):
    for r in pq.read_table(f, columns=['audio', 'Surah', 'Aya', 'final_label', 'reciter_id']).to_pylist():
        if r['Surah'] not in QURAN:
            continue
        ref = text.normalize(r['Aya'])
        if not ref or ref == quran.ISTIADHA.replace('أ', 'ا') or 'الشيطن' in ref or 'الشيطان' in ref:
            continue
        try:
            w, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32', always_2d=True)
            w = w.mean(axis=1)
            if sr != 16000:
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        except Exception:
            continue
        if not 8000 <= len(w) <= 20 * 16000:
            continue
        people.append({'w': w.astype(np.float32), 'ref': ref, 'label': r['final_label'], 'who': r['reciter_id']})
judged = [p for p in people if p['label'] in ('correct', 'in_correct')]
test_who = {p['who'] for p in judged}
rest = [p for p in people if p['label'] is None and p['who'] not in test_who]
whos = sorted({p['who'] for p in rest}, key=str)
random.shuffle(whos)
dev_who = set(whos[: max(1, len(whos) // 12)])
print(f'people: {len(people)} clips; judged (kept aside) {len(judged)} from {len(test_who)} reciters; '
      f'unjudged from other reciters {len(rest)} from {len(whos)} reciters', flush=True)

base, model_config = load_model()
# an unjudged clip is used only when the model already hears something like the ayah it claims
heard = hear(base, [p['w'] for p in rest])
keep = []
for p, h in zip(rest, heard):
    ce, ct, *_ = text.error_counts(h, p['ref'])
    p['cer0'] = ce / max(1, ct)
    if p['cer0'] <= 0.5:
        keep.append(p)
train_people = [p for p in keep if p['who'] not in dev_who]
dev_people = [p for p in keep if p['who'] in dev_who]
n_rest = len(rest)
del rest, people, heard
gc.collect()
print(f'usable {len(keep)} of {n_rest} (the rest sound like something else); train {len(train_people)} '
      f'({sum(len(p["w"]) for p in train_people) / 16000 / 3600:.2f} h), dev {len(dev_people)}', flush=True)

# ---------------------------------------------------------------- the reciters
hafs = quran.load_hafs('qdata')
ayahs = [(s, a) for (s, a), ws in hafs.items() if s not in KEPT_ASIDE and 3 <= len(ws) <= 22]
aside = [(s, a) for (s, a), ws in hafs.items() if s in KEPT_ASIDE and 4 <= len(ws) <= 22]
random.shuffle(ayahs)
random.shuffle(aside)


def fetch(folder, s, a):
    req = urllib.request.Request(f'https://everyayah.com/data/{folder}/{s:03d}{a:03d}.mp3', headers={'User-Agent': 'Mozilla/5.0'})
    raw = urllib.request.urlopen(req, timeout=60).read()
    w = librosa.load(io.BytesIO(raw), sr=16000)[0].astype(np.float32)
    return w if 8000 <= len(w) <= 20 * 16000 else None


def reciters(pairs, n):
    out = []
    for k, (s, a) in enumerate(pairs):
        if len(out) >= n:
            break
        try:
            w = fetch(RECITERS[k % len(RECITERS)], s, a)
        except Exception:
            # a reciter whose folder is not there: one of the first, known ones reads the ayah instead
            try:
                w = fetch(RECITERS[k % 12], s, a)
            except Exception:
                continue
        if w is not None:
            out.append({'w': w, 'ref': quran.hafs_label(hafs, s, a)})
    return out


train_rec = reciters(ayahs, int(os.environ.get('RECITER_CLIPS', '1400')))
dev_rec = reciters(ayahs[::-1], 80)  # from the other end of the shuffled list: none of the training ayahs
test_rec = reciters(aside, 150)
print(f'reciters: train {len(train_rec)} ({sum(len(p["w"]) for p in train_rec) / 16000 / 3600:.2f} h), dev {len(dev_rec)}, kept aside {len(test_rec)}; '
      f'prepared in {(time.time() - T0) / 60:.0f} min', flush=True)


def report(m, name):
    for tag, clips in (('people judged correct', [p for p in judged if p['label'] == 'correct']),
                       ('people judged incorrect', [p for p in judged if p['label'] == 'in_correct']),
                       ('reciters, surahs kept aside', test_rec)):
        c, w = errors(hear(m, [p['w'] for p in clips]), [p['ref'] for p in clips])
        print(f'RESULT {name} | {tag} ({len(clips)} clips): letters wrong {c:.2f}% | words wrong {w:.2f}%', flush=True)


def dev_score(m):
    a, _ = errors(hear(m, [p['w'] for p in dev_people]), [p['ref'] for p in dev_people])
    b, _ = errors(hear(m, [p['w'] for p in dev_rec]), [p['ref'] for p in dev_rec])
    return a, b


report(base, 'before')
d0 = dev_score(base)
print(f'dev before: people {d0[0]:.2f}% reciters {d0[1]:.2f}%', flush=True)

# ---------------------------------------------------------------- the lesson
m = base
for mod in m.modules():
    if isinstance(mod, model_mod.MaskedBatchNorm):
        mod.requires_grad_(False)
LR = float(os.environ.get('LR', '2e-5'))
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=1e-3)


def roughen(w, studio):
    w = w * random.uniform(0.25, 1.0)
    if random.random() < (0.7 if studio else 0.3):
        snr = random.uniform(8, 30)
        w = w + np.random.normal(0, math.sqrt(float(np.mean(w * w)) + 1e-9) / (10 ** (snr / 20)), len(w)).astype(np.float32)
    return np.clip(w, -1, 1)


def batch(pool, studio, seconds):
    out, total = [], 0
    while total < seconds * 16000:
        p = random.choice(pool)
        out.append((roughen(p['w'], studio), p['ref']))
        total += len(p['w'])
    return out


def step():
    m.train()
    for mod in m.modules():
        if isinstance(mod, model_mod.MaskedBatchNorm):
            mod.eval()  # the running statistics stay those of the long training
    items = batch(train_people, False, 20) + batch(train_rec, True, 40)  # two thirds reciters: it must not forget them
    feats = [features.fbank(torch.from_numpy(w)) for w, _ in items]
    lens = torch.tensor([f.shape[0] for f in feats])
    x = torch.zeros(len(feats), int(lens.max()), features.NUM_BINS)
    for i, f in enumerate(feats):
        x[i, : f.shape[0]] = f
    tg = [torch.tensor(text.encode(r)) for _, r in items]
    lp, ol = m(x, lens)
    loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(tg), ol, torch.tensor([len(t) for t in tg]), blank=0, zero_infinity=True)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
    opt.step()
    return float(loss.detach())


best, best_state, n, losses = d0[0] + d0[1], None, 0, []
MAX = int(os.environ.get('STEPS', '3000'))
EVERY = int(os.environ.get('EVERY', '150'))
while n < MAX and time.time() - T0 < BUDGET:
    for g in opt.param_groups:
        g['lr'] = LR * min(1.0, (n + 1) / 50)
    losses.append(step())
    n += 1
    if n % 25 == 0:
        print(f'step {n} loss {sum(losses[-25:]) / 25:.3f} | {(time.time() - T0) / 60:.0f} min | memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB', flush=True)
    if n % EVERY == 0:
        a, b = dev_score(m)
        mark = ''
        # better on people, and not worse on reciters by more than a hair
        if a + b < best and b <= d0[1] + 0.05:
            best, best_state, mark = a + b, {k: v.clone() for k, v in m.state_dict().items()}, '  <- kept'
            torch.save({'model': best_state, 'model_config': model_config, 'vocab': text.VOCAB, 'step': n}, 'tuned.pt')
        print(f'dev at step {n}: people {a:.2f}% reciters {b:.2f}%{mark}', flush=True)

if best_state is None:
    print('RESULT no step was better than the model as it is: nothing to ship')
    sys.exit(0)
m.load_state_dict(best_state)
report(m, 'after')
torch.save({'model': m.state_dict(), 'model_config': model_config, 'vocab': text.VOCAB, 'step': n}, 'tuned.pt')
