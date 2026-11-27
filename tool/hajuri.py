"""Indexes, and copies into this repository's releases, the audio of الشيخ يحيى الحجوري:
  - the lessons of تفسير ابن كثير from his site (sh-yahia.net), series by series;
  - the murattal mushaf, surah by surah, from midad.com.

usage: hajuri.py index            -> hajuri/tafsir.json (titles, links, sizes)
       hajuri.py mushaf           -> release `hajuri-mushaf` with 001.mp3 … 114.mp3
       hajuri.py tafsir FROM TO   -> releases `hajuri-tafsir-NNN` for the surahs FROM..TO"""
import html, json, os, re, subprocess, sys, time, urllib.parse, urllib.request

SITE = 'https://sh-yahia.net/'
NAMES = json.load(open('tool/surahs.json', encoding='utf-8'))
TASHKEEL = re.compile('[ً-ٰٟۖ-ۭـ]')


def key(s):
    s = TASHKEEL.sub('', s)
    s = re.sub('[أإآٱ]', 'ا', s).replace('ى', 'ي').replace('ة', 'ه')
    return re.sub(r'\s+', ' ', s).strip()


ALIAS = {'الم السجده': 32, 'ياسين': 36, 'محمد': 47, 'الاسراء': 17, 'المومنون': 23, 'المؤمنون': 23, 'عبس': 80,
         'نوح': 71, 'ق': 50, 'ص': 38, 'المنافقون': 63, 'المنافقين': 63, 'المطففين': 83}


def surah_of(title):
    t = key(html.unescape(title))
    m = re.match(r'^\s*(\d{1,3})\s*[-–]?', t)
    if m and 1 <= int(m.group(1)) <= 114:
        return int(m.group(1))
    best = None
    for i, n in enumerate(NAMES):
        k = key(n)
        if re.search(r'(?<![ء-ي])' + re.escape(k) + r'(?![ء-ي])', t):
            if best is None or len(k) > len(key(NAMES[best - 1])):
                best = i + 1
    if best:
        return best
    for a, n in ALIAS.items():
        if re.search(r'(?<![ء-ي])' + re.escape(key(a)) + r'(?![ء-ي])', t):
            return n
    return 0


def get(url, tries=5, binary=False):
    last = None
    for i in range(tries):
        try:
            u = urllib.parse.quote(url, safe=':/?&=%#+,;@')
            req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) Chrome/120'})
            d = urllib.request.urlopen(req, timeout=180).read()
            return d if binary else d.decode('utf-8', 'replace')
        except Exception as e:  # noqa
            last = e
            time.sleep(2 + 3 * i)
    raise last


def size(url):
    try:
        u = urllib.parse.quote(url, safe=':/?&=%#+,;@')
        req = urllib.request.Request(u, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'})
        return int(urllib.request.urlopen(req, timeout=60).headers.get('Content-Length') or 0)
    except Exception:  # noqa
        return 0


def strip(t):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', t))).strip()


def pages(base):
    """All the pages of a paginated list, as html."""
    out, seen = [], set()
    for p in range(1, 200):
        h = get(SITE + base + ('?page=%d' % p if p > 1 else ''))
        ids = tuple(re.findall(r'show_sound_(\d+)\.html', h)) + tuple(re.findall(r'sounds_(\d+)\.html', h))
        if not ids or ids in seen:
            break
        seen.add(ids)
        out.append(h)
        if 'page=%d' % (p + 1) not in h:
            break
    return out


def lessons(series):
    res, seen = [], set()
    for h in pages('sounds_%d.html' % series):
        # every lesson: a link to its page with its title, and the mp3 next to it
        parts = re.split(r'(?=<a[^>]+show_sound_\d+\.html)', h)
        for part in parts:
            m = re.match(r'<a[^>]+show_sound_(\d+)\.html[^>]*>(.*?)</a>', part, re.S)
            if not m:
                continue
            sid, title = int(m.group(1)), strip(m.group(2))
            mp3 = re.search(r'https?://cdn\.sh-yahia\.net/sounds/[^"\'<>]+?\.mp3', part)
            if sid in seen:
                # the same lesson is linked more than once (image, title, button): keep the richest
                for r in res:
                    if r['id'] == sid:
                        if len(title) > len(r['t']):
                            r['t'] = title
                        if mp3 and not r['u']:
                            r['u'] = html.unescape(mp3.group(0))
                continue
            seen.add(sid)
            res.append({'id': sid, 't': title, 'u': html.unescape(mp3.group(0)) if mp3 else ''})
    for r in res:
        if not r['u']:
            h = get(SITE + 'show_sound_%d.html' % r['id'])
            mp3 = re.search(r'https?://cdn\.sh-yahia\.net/sounds/[^"\'<>]+?\.mp3', h)
            r['u'] = html.unescape(mp3.group(0)) if mp3 else ''
            if not r['t']:
                tm = re.search(r'<title>(.*?)</title>', h, re.S)
                r['t'] = strip(tm.group(1)).split(' - موقع')[0] if tm else ''
    res = [r for r in res if r['u']]
    res.sort(key=lambda r: r['id'])
    return res


def gh(*a, check=True):
    return subprocess.run(['gh', *a], check=check, capture_output=True, text=True)


_last = [0.0]


def pace():
    # GitHub allows about 500 new items an hour: keep under it
    w = 8.5 - (time.time() - _last[0])
    if w > 0:
        time.sleep(w)
    _last[0] = time.time()


def release(tag, title):
    if gh('release', 'view', tag, check=False).returncode != 0:
        for i in range(8):
            pace()
            if gh('release', 'create', tag, '--title', title, '--notes', title, check=False).returncode == 0:
                break
            print('waiting to create', tag, flush=True)
            time.sleep(300)
    r = gh('release', 'view', tag, '--json', 'assets', check=False)
    try:
        return {a['name'] for a in json.loads(r.stdout)['assets']}
    except Exception:  # noqa
        return set()


def upload(tag, name, data):
    p = '/tmp/' + name
    open(p, 'wb').write(data)
    for i in range(8):
        pace()
        if gh('release', 'upload', tag, p, '--clobber', check=False).returncode == 0:
            os.remove(p)
            return True
        print('waiting to upload', name, flush=True)
        time.sleep(300)
    os.remove(p)
    return False


cmd = sys.argv[1]
if cmd == 'index':
    series = {}
    for h in pages('sounds_33.html'):
        for m in re.finditer(r'<a[^>]+sounds_(\d+)\.html[^>]*>(.*?)</a>', h, re.S):
            t = strip(m.group(2))
            if 'تفسير' in t or 'سور' in key(t):
                sid = int(m.group(1))
                if sid != 33 and (sid not in series or len(t) > len(series[sid])):
                    series[sid] = t
    print('series found', len(series), flush=True)
    out, total, n = [], 0, 0
    for sid, t in sorted(series.items()):
        s = surah_of(t)
        ls = lessons(sid)
        for r in ls:
            r['z'] = size(r['u'])
            total += r['z']
        n += len(ls)
        out.append({'series': sid, 'title': t, 'surah': s, 'lessons': ls})
        print(sid, '| surah', s, '|', t, '| lessons', len(ls), '| MB', round(sum(r['z'] for r in ls) / 1e6), flush=True)
    out.sort(key=lambda e: (e['surah'] or 999, e['series']))
    json.dump(out, open('hajuri/tafsir.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print('TOTAL series', len(out), 'lessons', n, 'GB', round(total / 1e9, 2))
    for e in out[:3]:
        print(json.dumps(e, ensure_ascii=False)[:600])

elif cmd == 'mushaf':
    have = release('hajuri-mushaf', 'المصحف المرتل — يحيى الحجوري')
    h = get('https://midad.com/collection/35652')
    ids = list(dict.fromkeys(re.findall(r'/recitation/(\d+)', h)))
    print('recitations', len(ids), flush=True)
    done, total = 0, 0
    for rid in ids:
        ph = get('https://midad.com/recitation/' + rid)
        m = re.search(r'https://[^"\'<> ]+?/(\d{3})\.mp3[^"\'<> ]*', ph)
        if not m:
            print('no mp3 on', rid)
            continue
        name = m.group(1) + '.mp3'
        if name in have:
            done += 1
            continue
        data = get(html.unescape(m.group(0)).replace('\\/', '/'), binary=True)
        total += len(data)
        if upload('hajuri-mushaf', name, data):
            done += 1
            have.add(name)
        print(name, round(len(data) / 1e6, 1), 'MB', flush=True)
    print('MUSHAF files', done, 'of 114, uploaded GB', round(total / 1e9, 2), 'missing',
          [i for i in range(1, 115) if '%03d.mp3' % i not in have])

elif cmd == 'tafsir':
    a, b = int(sys.argv[2]), int(sys.argv[3])
    idx = json.load(open('hajuri/tafsir.json', encoding='utf-8'))
    for e in idx:
        if not (a <= e['surah'] <= b):
            continue
        tag = 'hajuri-tafsir-%03d' % e['surah']
        have = release(tag, 'تفسير ابن كثير — يحيى الحجوري — سورة ' + NAMES[e['surah'] - 1])
        for r in e['lessons']:
            name = '%d.mp3' % r['id']
            if name in have:
                continue
            try:
                data = get(r['u'], binary=True)
            except Exception as ex:  # noqa
                print('FAILED', r['id'], ex, flush=True)
                continue
            ok = upload(tag, name, data)
            print(tag, name, round(len(data) / 1e6, 1), 'MB', 'ok' if ok else 'UPLOAD FAILED', flush=True)
