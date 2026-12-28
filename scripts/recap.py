# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy>=1.26", "opencv-python-headless>=4.9,<5", "pillow>=10", "pillow-heif>=0.16", "imageio-ffmpeg>=0.5"]
# ///
"""Year recap: your clips and photos, cut to your song.

  recap.py scan FOLDER                      look through the clips, find the faces and the action
  recap.py make --word 2026 --song FILE     plan the cuts and make the video
  recap.py swap 12=beach.mp4@3.5            replace the clip in cut 12, then make the video again

Everything stays on this computer. Files are written to ./year-recap.
"""
import argparse, hashlib, json, os, random, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
cv2.setNumThreads(1)
FF = imageio_ffmpeg.get_ffmpeg_exe()
ASSETS = Path(__file__).resolve().parent.parent / "assets"
OUT = Path("year-recap")
FPS = 30
VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp"}
PHOTO = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
SFACE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/088c3571ec70df15100a5e4c26894d95951e92e9/models/face_recognition_sface/face_recognition_sface_2021dec_int8.onnx"
SFACE_SHA = "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a"
HW = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []   # Macs open phone video much faster this way
WORKERS = max(2, min(6, (os.cpu_count() or 4) // 2))


def die(msg):
    sys.exit("STOP: " + msg)


def ff(args, **kw):
    return subprocess.run([FF, "-nostdin", "-hide_banner", *args], capture_output=True, **kw)


# ---------- reading clips ----------
_info = {}


def info(p):
    """width and height as shown on screen, length in seconds, and a colour fix for phone HDR video"""
    p = str(p)
    if p in _info:
        return _info[p]
    e = ff(["-i", p]).stderr.decode("utf8", "ignore")
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", e)
    v = next((l for l in e.splitlines() if "Video:" in l and "attached pic" not in l), "")
    s = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,]", v)
    if not d or not s:
        return None
    w, h = int(s[1]), int(s[2])
    r = re.search(r"rotation of (-?[\d.]+)", e)
    if r and round(abs(float(r[1]))) % 180 == 90:
        w, h = h, w
    hdr = "arib-std-b67" in v or "smpte2084" in v
    _info[p] = dict(w=w, h=h, dur=int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), audio="Audio:" in e,
                    fix="zscale=t=linear:npl=203,format=gbrpf32le,tonemap=hable:desat=0,zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p," if hdr and has_zscale() else "")
    return _info[p]


_z = []


def has_zscale():
    if not _z:
        _z.append(b" zscale " in ff(["-filters"]).stdout)
    return _z[0]


def video(p, t, n, fps, w, h, crop=None, quick=False):
    """n frames of w x h, starting at t seconds; the last frame repeats if the clip runs out"""
    c = "crop={}:{}:{}:{},".format(*crop) if crop else ""
    i = info(p)
    o = ff(["-v", "error", "-threads", "2", *HW, *(["-skip_frame", "noref"] if quick else []), "-ss", f"{max(0, t):.4f}", "-i", str(p), "-an", "-vf",
            f"fps={fps},{c}scale={w}:{h}:flags=area,{i['fix']}format=bgr24", "-frames:v", str(n), "-f", "rawvideo", "-"])
    return np.frombuffer(o.stdout, np.uint8).reshape(-1, h, w, 3)


def photo(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((3200, 3200))
    return np.asarray(im)[:, :, ::-1].copy()


def sound(p, rate, t=None, dur=None):
    cut = (["-ss", f"{t:.3f}"] if t else []) + (["-t", f"{dur:.3f}"] if dur else [])
    o = ff(["-v", "error", *cut, "-i", str(p), "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"])
    return np.frombuffer(o.stdout, np.int16).astype(np.float32) / 32768


def small(w, h, side=640):
    k = min(1, side / max(w, h))
    return max(2, int(w * k) // 2 * 2), max(2, int(h * k) // 2 * 2)


# ---------- faces ----------
def sface():
    p = Path.home() / ".cache" / "year-recap" / "sface.onnx"
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != SFACE_SHA:
        print("Getting the free face matcher (10 MB, first run only)...", flush=True)
        try:
            data = urllib.request.urlopen(SFACE_URL, timeout=120).read()
        except OSError as e:
            die(f"could not download the face matcher ({e}). Check the internet connection and run this again.")
        if hashlib.sha256(data).hexdigest() != SFACE_SHA:
            die("the face matcher download did not match the expected file, so it was not used. Try again later.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return p


class Faces:
    """one per thread: finds faces, and turns a face into numbers that can be compared"""

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(str(ASSETS / "yunet.onnx"), "", (320, 320), .7, .3, 50)
        self.rec = cv2.FaceRecognizerSF.create(str(sface()), "")

    def find(self, im):
        self.det.setInputSize((im.shape[1], im.shape[0]))
        f = self.det.detect(im)[1]
        return [] if f is None else list(f)

    def code(self, im, f):
        v = self.rec.feature(self.rec.alignCrop(im, f)).ravel()
        return v / (np.linalg.norm(v) + 1e-9)


def frontal(f):
    """side views match badly, so they never decide who is who"""
    a, b, nose = sorted((f[4], f[6])) + [f[8]]
    return bool(b - a > .28 * f[2] and a + .12 * (b - a) < nose < b - .12 * (b - a))


# ---------- scan ----------
def scan_photo(p, F):
    im = photo(p)
    h, w = im.shape[:2]
    sw, sh = small(w, h, 960)
    s = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
    faces = [dict(t=0, x=float((f[0] + f[2] / 2) / sw), y=float((f[1] + f[3] / 2) / sh), h=float(f[3] / sh), code=F.code(s, f), front=frontal(f),
                  thumb=face_thumb(s, f)) for f in F.find(s) if f[3] > 24]
    return dict(file=str(p), kind="photo", w=w, h=h, dur=0, faces=faces, hits=[], cuts=[], sharp=[[0, 100., float(s.mean())]])


def face_thumb(im, f):
    x, y, w, h = f[:4]
    r = int(max(w, h) * .85)
    cx, cy = int(x + w / 2), int(y + h / 2)
    im = cv2.copyMakeBorder(im, r, r, r, r, cv2.BORDER_REPLICATE)
    return cv2.resize(im[max(0, cy):cy + 2 * r, max(0, cx):cx + 2 * r], (150, 150))


def scan_video(p, F):
    i = info(p)
    if not i or i["dur"] < .8:
        return None
    w, h, dur = i["w"], i["h"], i["dur"]
    sw, sh = small(w, h)
    parts = [(0, dur)] if dur <= 40 else [(k * (dur - 5) / 7, 5) for k in range(8)]   # long clips: eight 5 second looks
    faces, cuts, sharp, peaks = [], [], [], []
    for t0, d in parts:
        v = video(p, t0, int(d * 10), 10, sw, sh, quick=True)
        if len(v) < 4:
            continue
        g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32) for f in v]
        m = np.array([0] + [np.abs(a - b).mean() for a, b in zip(g[1:], g)])
        for k in range(1, len(m)):   # a jump far above both neighbours is an edit inside the clip
            near = max(m[k - 1] if k > 1 else 0, m[k + 1] if k + 1 < len(m) else 0)
            if m[k] > 22 and m[k] > 2.5 * near:
                cuts.append(t0 + k / 10)
                m[k] = near
        loud = np.zeros(len(m))
        if i["audio"]:
            a = sound(p, 8000, t0, d)
            e = np.array([np.sqrt((a[k * 800:(k + 1) * 800] ** 2).mean()) if len(a) > k * 800 else 0 for k in range(len(m))])
            loud = np.clip(np.diff(e, prepend=e[:1]) / (e.mean() + 1e-3), 0, 3)
        for k in range(0, len(v), 5):
            sharp.append([t0 + k / 10, float(cv2.Laplacian(cv2.cvtColor(v[k], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()), float(v[k].mean())])
            for f in F.find(v[k]):
                if f[3] > 22:
                    faces.append(dict(t=t0 + k / 10, x=float((f[0] + f[2] / 2) / sw), y=float((f[1] + f[3] / 2) / sh), h=float(f[3] / sh),
                                      code=F.code(v[k], f), front=frontal(f), thumb=face_thumb(v[k], f)))
        s = np.convolve(m, [.25, .5, .25], "same") * (1 + .5 * np.convolve(loud, [1, 1, 1], "same"))
        base = np.median(m) + 1.5
        for k in np.argsort(-s):
            t = t0 + k / 10
            if s[k] < max(7, 1.8 * base):
                break
            if t < .5 or t > dur - .5 or any(abs(t - q["t"]) < 1.5 for q in peaks) or any(abs(t - c) < .5 for c in cuts):
                continue
            peaks.append(dict(t=t, score=float(s[k] / base)))
    hits = []
    for q in sorted(peaks, key=lambda q: -q["score"])[:4]:   # find the exact frame where the movement lands
        t0 = max(0, q["t"] - .4)
        v = video(p, t0, 25, FPS, 96, 96)
        if len(v) < 10:
            continue
        g = cv2.GaussianBlur(v.mean(3).transpose(1, 2, 0), (3, 3), 0)
        m = np.abs(np.diff(g, axis=2)).mean((0, 1))
        k = int(np.argmax(np.convolve(m, [.25, .5, .25], "same")))
        hits.append(dict(t=t0 + (k + 1) / FPS, score=q["score"]))
    return dict(file=str(p), kind="video", w=w, h=h, dur=dur, faces=faces, hits=hits, cuts=cuts, sharp=sharp)


def group_people(clips):
    """put matching faces together, so each person gets one number"""
    fs = sorted(((f, c) for c, cl in enumerate(clips) for f in cl["faces"]), key=lambda q: (not q[0]["front"], -q[0]["h"]))
    people = []
    for f, c in fs:
        s = [float(q["sum"] @ f["code"] / np.linalg.norm(q["sum"])) for q in people]
        k = int(np.argmax(s)) if s else -1
        if not f["front"]:
            if k >= 0 and s[k] > .38:
                people[k]["items"].append((f, c))
            continue
        if k < 0 or s[k] < .38:
            people.append(dict(sum=f["code"].copy(), items=[]))
            k = len(people) - 1
        else:
            people[k]["sum"] += f["code"]
        people[k]["items"].append((f, c))
    merged = []
    for q in sorted(people, key=lambda q: -len(q["items"])):
        for m in merged:
            if q["sum"] @ m["sum"] / np.linalg.norm(q["sum"]) / np.linalg.norm(m["sum"]) > .5:
                m["sum"] += q["sum"]
                m["items"] += q["items"]
                break
        else:
            merged.append(q)
    merged.sort(key=lambda q: (-len({c for _, c in q["items"]}), -len(q["items"])))
    for n, q in enumerate(merged, 1):
        for f, _ in q["items"]:
            f["who"] = n
    return merged


def scan(a):
    folder = Path(a.folder).expanduser()
    if not folder.is_dir():
        die(f"there is no folder at {folder}")
    here = OUT.resolve()
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO | PHOTO and not p.name.startswith(".") and here not in p.resolve().parents)
    if not files:
        die(f"no videos or photos in {folder}")
    if len(files) > 150:
        print(f"{len(files)} files found. Using 150 of them, spread evenly.")
        files = [files[int(k)] for k in np.linspace(0, len(files) - 1, 150)]
    OUT.mkdir(exist_ok=True)
    sface()
    t0, done, skipped = time.time(), [0], []
    import threading
    tl = threading.local()

    def one(p):
        if not hasattr(tl, "F"):
            tl.F = Faces()
        try:
            r = (scan_photo if p.suffix.lower() in PHOTO else scan_video)(p, tl.F)
        except Exception as e:
            r = None
            print(f"  could not read {p.name}: {str(e)[:80]}")
        if r is None:
            skipped.append(p.name)
        done[0] += 1
        if done[0] % 10 == 0:
            print(f"  {done[0]} of {len(files)}", flush=True)
        return r

    with ThreadPoolExecutor(WORKERS) as ex:
        clips = [c for c in ex.map(one, files) if c]
    if not clips:
        die("none of the files could be read")
    people = group_people(clips)
    show = [q for q in people if len(q["items"]) > 1][:6] or people[:6]
    if show:
        sheet = np.full((len(show) * 170 + 10, 890, 3), 24, np.uint8)
        for r, q in enumerate(show):
            y, best = 10 + r * 170, {}
            for f, c in sorted(q["items"], key=lambda z: -z[0]["h"]):
                best.setdefault(c, f)
            pics = (list(best.values()) + [f for f, _ in q["items"]])[:4]
            cv2.putText(sheet, str(r + 1), (24, y + 90), 0, 2, (255, 255, 255), 4)
            cv2.putText(sheet, f"{len(best)} clips", (14, y + 130), 0, .6, (200, 200, 200), 1)
            for k, f in enumerate(pics):
                sheet[y:y + 150, 130 + k * 160:280 + k * 160] = f["thumb"]
        cv2.imwrite(str(OUT / "people.jpg"), sheet)
    for c in clips:
        for f in c["faces"]:
            f.pop("thumb")
            f["code"] = None
    codes = [(q["sum"] / np.linalg.norm(q["sum"])).round(4).tolist() for q in people[:20]]
    (OUT / "scan.json").write_text(json.dumps(dict(clips=clips, people=codes)))
    print(json.dumps(dict(videos=sum(c["kind"] == "video" for c in clips), photos=sum(c["kind"] == "photo" for c in clips), skipped=skipped,
                          action_moments=sum(len(c["hits"]) for c in clips),
                          people=[dict(number=r + 1, clips=len({c for _, c in q["items"]})) for r, q in enumerate(show)],
                          faces_picture=str(OUT / "people.jpg") if show else None, seconds=round(time.time() - t0)), indent=1))


# ---------- the song ----------
def beats(song, count, drop, start):
    """time of each beat for the video, starting where the song gets big at the white flash"""
    sr, hop = 22050, 256
    x = sound(song, sr)
    if len(x) < sr * 8:
        die("that song file could not be read, or is under 8 seconds")
    n = (len(x) - 1024) // hop
    win = np.hanning(1024).astype(np.float32)
    o, prev = np.zeros(n), None
    for s in range(0, n, 2000):
        k = np.arange(s, min(n, s + 2000))
        S = np.log1p(30 * np.abs(np.fft.rfft(x[k[:, None] * hop + np.arange(1024)] * win, axis=1))[:, :300])
        o[k] = np.maximum(0, np.diff(S, axis=0, prepend=S[:1] if prev is None else prev)).mean(1)
        prev = S[-1:]
    fr = sr / hop
    o = np.clip(o - np.convolve(o, np.ones(35) / 35, "same"), 0, None)
    o = np.convolve(o, [.25, .5, .25], "same")
    e = np.cumsum(np.pad(x.astype(np.float64) ** 2, sr // 4))
    rms = np.sqrt((e[sr // 2 - 1:] - np.pad(e[:-sr // 2], (1, 0)))[::hop][:n] / (sr // 2))
    at = lambda t: np.interp(t * fr, np.arange(n), o, 0, 0)

    def fit(t0, t1, Ps):
        best = (-1, .5, 0)
        for P in Ps:
            for ph in np.arange(0, P, .012):
                g = np.arange(t0 + ph, t1, P)
                s = at(g).mean() + .35 * at(g + P / 2).mean()
                s *= np.exp(-.5 * (np.log2(P / .48) / .6) ** 2)
                if s > best[0]:
                    best = (s, P, t0 + ph)
        return best
    T = len(x) / sr
    mid = max(0, T / 2 - 15)
    ac = np.correlate(o[int(mid * fr):int((mid + 30) * fr)], o[int(mid * fr):int((mid + 30) * fr)], "full")
    ac = ac[len(ac) // 2:]
    lags = np.arange(int(.34 * fr), int(.72 * fr))
    P0 = [lags[k] / fr for k in np.argsort(-ac[lags])[:4]]
    _, P, ph = max(fit(mid, min(T, mid + 25), np.arange(p - .008, p + .008, .001)) for p in P0)
    need = count * P
    if start is None:
        cand = np.arange(ph % P, max(ph % P + 1e-6, T - need), P)
        E = lambda t, d: rms[int(max(0, t) * fr):int(max(1 / fr, t + d) * fr) + 1].mean()
        start = max(cand, key=lambda s: E(s + drop * P, 8 * P) - E(s + (drop - 6) * P, 6 * P) + .4 * E(s, need))
    _, P, ph = fit(max(0, start - P / 2), min(T, start + need), np.arange(P - .004, P + .004, .0005))
    b = ph + P * np.arange(count + 1)
    if b[0] < 0:
        b = b + P
    snap = []
    for t in b:   # follow small timing changes in the playing
        q = np.arange(t - .02, t + .021, .005)
        s = at(q)
        snap.append(float(q[int(np.argmax(s))]) if s.max() > 1.5 * o.mean() else float(t))
    return np.array(snap), P


# ---------- the cut list ----------
def letters(word, W, H):
    """white letter shapes in one row, and each letter split in pieces of equal size"""
    font = ImageFont.truetype(str(ASSETS / "Anton.ttf"), 600)
    g = []
    for c in word:
        im = Image.new("L", (900, 1100))
        ImageDraw.Draw(im).text((100, 50), c, font=font, fill=255)
        if im.getbbox() is None:
            die(f"the letter font has no shape for '{c}'")
        g.append(im.crop(im.getbbox()))
    gap = .018 * W
    avail = W * .92 - gap * (len(g) - 1)
    natural = sum(q.width / q.height for q in g)
    h = min(H * .86, avail / natural * 1.25)
    sx = min(1.35, avail / (natural * h))
    x = (W - (natural * h * sx + gap * (len(g) - 1))) / 2
    y, h, out = int((H - h) / 2), int(h), []
    for q in g:
        w = int(q.width / q.height * h * sx)
        m = np.asarray(q.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
        out.append((int(x), y, m))
        x += w + gap
    return out


def split(m, n):
    """n pieces (x0, y0, x1, y1), each holding about the same amount of letter"""
    cum = lambda a: np.cumsum(a) / a.sum()
    h, w = m.shape
    if w < h * .28:
        cols = [(0, w)]
    else:
        c = int(np.searchsorted(cum(m.sum(0)), .5))
        cols = [(0, c), (c, w)]
    per = n // len(cols)
    out = []
    for k, (a, b) in enumerate(cols):
        c = cum(m[:, a:b].sum(1))
        cut = [(j + (.16 if k else -.12)) / per for j in range(1, per)]
        ys = [0] + [int(np.searchsorted(c, q)) for q in cut] + [h]
        out.append([(a, y0, b, y1) for y0, y1 in zip(ys, ys[1:])])
    return [out[k % len(out)][k // len(out)] for k in range(per * len(cols))]


def timeline(word, W, H):
    """every cut, in beats from the start"""
    n, L = len(word), []
    each = 4 if n <= 4 else 3 if n == 5 else 2
    head = -(-n * each // 4) * 4
    for k, (X, Y, m) in enumerate(letters(word, W, H)):
        for j, (x0, y0, x1, y1) in enumerate(split(m, 6 if n <= 5 else 4)):
            q = m[y0:y1, x0:x1]
            yy, xx = np.mgrid[0:q.shape[0], 0:q.shape[1]]
            L.append(dict(kind="letter", b0=k * each + j / 3 * min(1, each / 3), b1=head, x=X + x0, y=Y + y0, w=x1 - x0, h=y1 - y0, mask=(k, x0, y0, x1, y1),
                          ax=float((q * xx).sum() / q.sum() / q.shape[1]), ay=float((q * yy).sum() / q.sum() / q.shape[0])))
    full = lambda a, b, **k: L.append(dict(kind="full", b0=head + a, b1=head + b, x=0, y=0, w=W, h=H, ax=.5, ay=.5, **k))
    tw, th = int(W * .35) // 2 * 2, int(H * .35) // 2 * 2

    def window(a, b, x, y, w=tw, h=th):
        L.append(dict(kind="window", b0=head + a, b1=head + b, x=int(x * W), y=int(y * H), w=w, h=h, ax=.5, ay=.5))
    full(0, 1, big=1)
    for a in (1, 1.5, 2, 2.5):
        full(a, a + .5)
    full(3, 7)
    for a, x, y in ((4, .62, .05), (4.5, .42, .22), (5, .22, .40), (5.5, .03, .60)):
        window(a, 7, x, y)
    for a in (7, 7.5, 8, 8.5):
        full(a, a + .5)
    full(9, 13)
    for a, x, y in ((10, .03, .05), (10.5, .22, .22), (11, .42, .40), (11.5, .62, .60)):
        window(a, 13, x, y)
    full(13, 13.5)
    full(13.5, 14)
    for a, z in ((14, .42), (14.5, .62)):
        w, h = int(W * z) // 2 * 2, int(H * z) // 2 * 2
        window(a, a + .5, (1 - z) / 2, (1 - z) / 2, w, h)
    full(15, 17, big=1, grow=1)
    for a in range(17, 27):
        full(a, a + 1, big=1, bw=a in (20, 23))
    full(27, 29, big=1)
    return L, head + 16, head + 29


def choose(L, clips, person, style, seed):
    """give each cut a moment: spread over all clips, hits in the big cuts, nothing twice in a row"""
    M = []
    for c, cl in enumerate(clips):
        mine = [f for f in cl["faces"] if person == "any" or (person != "none" and str(f.get("who")) in person.split(","))]
        if cl["kind"] == "photo":
            M.append(dict(c=c, t=0, hit=0, face=bool(mine), other=bool(cl["faces"]) and not mine, s=0))
            continue
        ft = np.array([f["t"] for f in mine]) if mine else None
        bad = lambda t, r: any(abs(t - q) < r for q in cl["cuts"])
        for q in cl["hits"]:
            face = ft is not None and bool(np.abs(ft - q["t"]).min() < .8)
            M.append(dict(c=c, t=q["t"], hit=1, face=face, other=bool(cl["faces"]) and not mine, s=min(3, q["score"] / 3)))
        ts = [s for s in cl["sharp"] if .5 < s[0] < cl["dur"] - .7 and not bad(s[0], .7)] or [[cl["dur"] / 2, 1, 99]]
        top = max(s[1] for s in ts)
        step = max(1.5, cl["dur"] / 12)
        last = -9
        for t, s, _ in ts:
            if t - last < step or s < .35 * top:
                continue
            last = t
            M.append(dict(c=c, t=t, hit=0, face=ft is not None and bool(np.abs(ft - t).min() < .3), other=bool(cl["faces"]) and not mine, s=.5))
    for m in M:   # dark moments disappear inside the letters
        m["dark"] = min(clips[m["c"]]["sharp"], key=lambda q: abs(q[0] - m["t"]))[2] < 48
    rnd = random.Random(seed)
    used, seen = {}, {}
    order = sorted(range(len(L)), key=lambda k: (not L[k].get("big"), L[k]["b0"]))
    for k in order:
        l = L[k]
        want = {"action": 1, "calm": 0}.get(style, 1 if l.get("big") and k % 3 else k % 2)
        if l["b1"] - l["b0"] == 4:
            want = 0
        near = {L[j].get("m", {}).get("c") for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < len(L)}

        def cost(q):
            v = used.get(q["c"], 0) * 2.2 + 9 * seen.get((q["c"], round(q["t"], 1)), 0) + 6 * (q["c"] in near)
            v += 3 * (q["hit"] != want) + (0 if person == "none" else 4 * (not q["face"]) + 5 * q["other"])
            v += 2.5 * (clips[q["c"]]["kind"] == "photo" and bool(l.get("big") or l.get("grow")))
            v += 6 * (q["dark"] and l["kind"] == "letter")
            return v - q["s"] * (1.5 if l.get("big") else .5) + rnd.random()
        m = min(M, key=cost)
        l["m"] = m
        used[m["c"]] = used.get(m["c"], 0) + 1
        seen[(m["c"], round(m["t"], 1))] = seen.get((m["c"], round(m["t"], 1)), 0) + 1


# ---------- framing ----------
def smooth(a, s):
    r = int(3 * s)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
    return np.convolve(np.pad(a, r, "edge"), k / k.sum(), "valid")


def track(cl, t0, n, person, codes, F, side=960):
    """where the face is on every frame, as shares of the picture; None if it is not there"""
    w, h = small(cl["w"], cl["h"], side)
    v = [cv2.resize(photo(cl["file"]), (w, h), interpolation=cv2.INTER_AREA)] if cl["kind"] == "photo" else video(cl["file"], t0, n, FPS, w, h)
    T, last = [], None
    for i in range(0, len(v), 2):
        fs = [f for f in F.find(v[i]) if f[3] > 18]
        if not fs:
            continue
        if person == "any":
            sc = [f[3] / h * 3 for f in fs]
        else:
            sc = [max(float(np.dot(c, codes[int(q) - 1])) for q in person.split(",")) for c in (F.code(v[i], f) for f in fs)]
        pos = [((f[0] + f[2] / 2) / w, (f[1] + f[3] / 2) / h) for f in fs]
        if last:
            sc = [s - 2 * np.hypot(p[0] - last[0], p[1] - last[1]) for s, p in zip(sc, pos)]
        k = int(np.argmax(sc))
        if person != "any" and not last and sc[k] < .3:
            continue
        if last and np.hypot(pos[k][0] - last[0], pos[k][1] - last[1]) > .06 + .02 * (i - T[-1][0]):
            continue
        last = pos[k]
        T.append((i, *last, fs[k][3] / h))
    if len(T) < max(1, len(v) // 8):
        return None
    T = np.array(T)
    g = np.arange(n)
    return smooth(np.interp(g, T[:, 0], T[:, 1]), 2.5), smooth(np.interp(g, T[:, 0], T[:, 2]), 2.5), float(np.median(T[:, 3]))


def busy(cl, t0, n):
    """no face: aim at the part of the picture that moves"""
    v = video(cl["file"], t0, min(n, 20), FPS, 64, 36).astype(np.float32).mean(3)
    if len(v) < 3:
        return .5, .5
    d = np.abs(np.diff(v, axis=0)).mean(0)
    d = np.clip(d - np.percentile(d, 80), 0, None)
    if d.sum() < 1:
        return .5, .5
    yy, xx = np.mgrid[0:36, 0:64]
    return float((d * xx).sum() / d.sum() / 63), float((d * yy).sum() / d.sum() / 35)


def shot(l, clips, person, codes, F):
    """the finished frames of one cut, before colour"""
    m, w, h, n = l["m"], l["w"], l["h"], l["n"]
    cl = clips[m["c"]]
    W, H, r = cl["w"], cl["h"], w / h
    still = cl["kind"] == "photo"
    lead = l["n_hit"] if m["hit"] else min(n, 60) // 2
    n = min(n, 60 if l["kind"] == "letter" else n)
    t0 = 0 if still else min(max(0, m["t"] - lead / FPS), max(0, cl["dur"] - n / FPS - .05))
    tr = None if person == "none" or not (m["face"] or person == "any" or m.get("swap")) else track(cl, t0, n, person, codes, F)
    if not tr and person not in ("any", "none") and cl["faces"]:
        tr = track(cl, t0, n, "any", codes, F)
    if tr:
        X, Y, fh = tr[0] * W, tr[1] * H, tr[2] * H
        ch = fh * {"letter": 4.2 if m["hit"] else 2.5, "window": 5. if m["hit"] else 3.}.get(l["kind"], 6.5 if m["hit"] else 3.4)
    else:
        x, y = (.5, .5) if still else busy(cl, t0, n)
        X, Y, ch = np.full(n, x * W), np.full(n, y * H), H * (.75 if l["kind"] == "letter" else 1)
    top = min(H, W / r)
    low = min(top, h / (2.4 if l["kind"] == "letter" else 1.9))   # never blow a clip up until it is soft
    ch = float(np.clip(ch, low, top))
    fit = min((Y / l["ay"]).min(), ((H - Y) / (1 - l["ay"])).min(), (X / l["ax"] / r).min(), ((W - X) / (1 - l["ax"]) / r).min())
    ch = max(low, min(ch, fit))   # tighten until the face can sit exactly on the centre
    z = np.linspace(1, .93, n) if still else np.ones(n)
    cw = ch * r
    x0, y0 = np.clip(X - l["ax"] * cw * z, 0, W - cw * z), np.clip(Y - l["ay"] * ch * z, 0, H - ch * z)
    off = float(max(np.abs((X - x0) / (cw * z) - l["ax"]).max(), np.abs((Y - y0) / (ch * z) - l["ay"]).max())) if tr else None
    if still:
        v, bx, by, k = [photo(cl["file"])], 0, 0, 1.
        k = v[0].shape[1] / W
    else:
        bx, by = int(x0.min()) // 2 * 2, int(y0.min()) // 2 * 2
        qw, qh = min(W - bx, int(np.ceil((x0 + cw).max())) - bx + 2) // 2 * 2, min(H - by, int(np.ceil((y0 + ch).max())) - by + 2) // 2 * 2
        k = min(1, w / cw)
        a, b = max(2, int(qw * k) // 2 * 2), max(2, int(qh * k) // 2 * 2)
        v = video(cl["file"], t0, n, FPS, a, b, (qw, qh, bx, by))
        if not len(v):
            die(f"could not read {Path(cl['file']).name} at {t0:.1f}s")
    out = np.empty((n, h, w, 3), np.uint8)
    for i in range(n):
        s = v[min(i, len(v) - 1)]
        kx, ky = (s.shape[1] / qw, s.shape[0] / qh) if not still else (k, k)
        A = np.array([[cw * z[i] / w * kx, 0, (x0[i] - bx) * kx], [0, ch * z[i] / h * ky, (y0[i] - by) * ky]], np.float32)
        out[i] = cv2.warpAffine(s, A, (w, h), flags=cv2.WARP_INVERSE_MAP | (cv2.INTER_AREA if still and A[0, 0] > 1.6 else cv2.INTER_CUBIC), borderMode=cv2.BORDER_REPLICATE)
    return out, off, t0


# ---------- the look ----------
_x = np.linspace(0, 1, 256)
LUT = np.clip(255 * (_x + .055 * np.sin(2 * np.pi * (_x - .5))), 0, 255).astype(np.float32)
GREY = np.array([.114, .587, .299], np.float32)


def look(f, dark, bw):
    f = LUT[f]
    g = (f @ GREY)[:, :, None]
    f = np.repeat(g, 3, 2) if bw else (g + (f - g) * .86) * np.array([.97, .985, 1.03], np.float32)
    return 255 * (f / 255).clip(0, 1) ** 1.18 if dark else f


def render(plan, clips, codes, out):
    W, H = (1080, 608) if plan["shape"] == "vertical" else (1920, 1080)
    L, flash, total = timeline(plan["word"], W, H)
    B = np.array(plan["beats"])
    frame = lambda b: int(round((np.interp(b, np.arange(len(B)), B) - B[0]) * FPS))
    for l, m in zip(L, plan["cuts"]):
        l.update(m=m, f0=frame(l["b0"]), f1=frame(l["b1"]))
        l["n"] = max(2, l["f1"] - l["f0"])
        l["n_hit"] = frame(flash) - l["f0"] if l.get("grow") else min(l["n"], 60) // 2
    ff0, end = frame(flash), frame(total)
    glyph = letters(plan["word"], W, H)
    yy, xx = np.mgrid[0:H, 0:W]
    vig = (1 - .30 * np.clip((((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2 - .7) / 1.3, 0, 1))[:, :, None].astype(np.float32)
    OH = 1920 if plan["shape"] == "vertical" else 1080
    oy = (OH - H) // 2
    song = ["-ss", f"{B[0]:.3f}", "-i", plan["song"]] if plan["song"] else []
    sound_out = ["-map", "0:v", "-map", "1:a", "-af", f"apad,afade=t=out:st={end / FPS - .8:.2f}:d=0.8", "-c:a", "aac", "-b:a", "256k"] if song else []
    enc = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{OH}", "-r", str(FPS), "-i", "-", *song, *sound_out,
                            "-t", f"{end / FPS:.3f}", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    import threading
    tl = threading.local()

    def work(l):
        if not hasattr(tl, "F"):
            tl.F = Faces()
        return shot(l, clips, plan["person"], codes, tl.F)
    todo = sorted(range(len(L)), key=lambda k: L[k]["f0"])
    ready, thumbs, offs, black = {}, {}, [], np.zeros((OH, W, 3), np.uint8)
    with ThreadPoolExecutor(WORKERS) as ex:
        nxt = 0
        for f in range(end):
            while nxt < len(todo) and (L[todo[nxt]]["f0"] <= f + 75) and sum(1 for q in ready.values() if not q.done()) < WORKERS * 2:
                ready[todo[nxt]] = ex.submit(work, L[todo[nxt]])
                nxt += 1
            for k in [k for k in ready if L[k]["f1"] <= f]:
                del ready[k]
            while nxt < len(todo) and L[todo[nxt]]["f0"] <= f:
                ready[todo[nxt]] = ex.submit(work, L[todo[nxt]])
                nxt += 1
            c = np.zeros((H, W, 3), np.float32)
            live = [k for k in sorted(ready) if L[k]["f0"] <= f < L[k]["f1"]]
            for k in sorted(live, key=lambda k: (L[k]["kind"] == "window", L[k]["f0"])):
                l = L[k]
                v, off, t0 = ready[k].result()
                i = f - l["f0"]
                if k not in thumbs:
                    mid = min(l["n_hit"], len(v) - 1)
                    thumbs[k] = cv2.resize(v[mid], None, fx=(q := min(230 / l["w"], 130 / l["h"])), fy=q, interpolation=cv2.INTER_AREA)
                    offs.append((k, off))
                j = i % (2 * len(v) - 2) if l["kind"] == "letter" and len(v) > 1 else min(i, len(v) - 1)
                j = j if j < len(v) else 2 * len(v) - 2 - j
                p = look(v[j], f >= ff0, l.get("bw"))
                if l["kind"] == "letter":
                    g, a0, b0, a1, b1 = l["mask"]
                    c[l["y"]:l["y"] + l["h"], l["x"]:l["x"] + l["w"]] += p * 1.08 * glyph[g][2][b0:b1, a0:a1, None]
                elif l["kind"] == "window":
                    c[l["y"]:l["y"] + l["h"], l["x"]:l["x"] + l["w"]] = p
                elif l.get("grow") and f < ff0:   # grows until the flash fills the frame
                    z = .80 + .13 * i / max(1, l["n_hit"])
                    w, h = int(W * z) // 2 * 2, int(H * z) // 2 * 2
                    c[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w] = cv2.resize(p * vig, (w, h), interpolation=cv2.INTER_AREA)
                else:
                    c[:] = p * vig
            a = {0: .45, 1: .8, 2: .95, 3: .6, 4: .28}.get(f - ff0, 0)
            black[oy:oy + H] = (c * (1 - a) + 242 * a).clip(0, 255).astype(np.uint8)
            try:
                enc.stdin.write(black.tobytes())
            except BrokenPipeError:
                die("the video could not be written. Is the disk full?")
    enc.stdin.close()
    if enc.wait():
        die("the video could not be written")
    cells = []
    for k in range(len(L)):
        t = np.full((156, 236, 3), 24, np.uint8)
        if k in thumbs:
            q = thumbs[k]
            x = int((230 - q.shape[1]) / 2) + 3
            t[23:23 + q.shape[0], x:x + q.shape[1]] = q
        cv2.putText(t, f"{k + 1} {L[k]['kind']} {Path(clips[L[k]['m']['c']]['file']).stem[:16]}", (4, 15), 0, .38, (255, 255, 255), 1)
        cells.append(t)
    cells += [cells[0] * 0] * (-len(cells) % 8)
    cv2.imwrite(str(OUT / "cuts.jpg"), np.vstack([np.hstack(cells[i:i + 8]) for i in range(0, len(cells), 8)]), [1, 88])
    return end / FPS, offs


def finish(plan, scan_):
    t = time.time()
    out = OUT / f"{re.sub(r'[^A-Za-z0-9]+', '-', plan['word'])}-recap.mp4"
    secs, offs = render(plan, scan_["clips"], scan_["people"], out)
    faces = [(k, o) for k, o in offs if o is not None]
    print(json.dumps(dict(video=str(out.resolve()), length_seconds=round(secs, 1), cuts=len(plan["cuts"]), different_clips=len({m["c"] for m in plan["cuts"]}),
                          cuts_with_a_face=len(faces), face_on_centre=sum(o < .06 for _, o in faces), face_off_centre_cuts=[k + 1 for k, o in sorted(faces) if o >= .06],
                          action_cuts=sum(bool(m["hit"]) for m in plan["cuts"]), check_this_picture=str(OUT / "cuts.jpg"), seconds_to_make=round(time.time() - t)), indent=1))


def load(name):
    p = OUT / name
    if not p.exists():
        die("run the scan step first, from this same folder")
    return json.loads(p.read_text())


def make(a):
    s = load("scan.json")
    word = a.word.strip().upper().replace(" ", "")
    if not 1 <= len(word) <= 8:
        die("the year or word needs 1 to 8 letters or numbers")
    if a.person not in ("any", "none") and not all(q.isdigit() and 1 <= int(q) <= len(s["people"]) for q in a.person.split(",")):
        die("--person is a number from people.jpg, or any, or none")
    song = None if a.song.lower() == "none" else str(Path(a.song).expanduser().resolve())
    if song and not Path(song).is_file():
        die(f"there is no song at {song}")
    W, H = (1080, 608) if a.shape == "vertical" else (1920, 1080)
    L, flash, total = timeline(word, W, H)
    if song:
        b, P = beats(song, total, flash, a.song_start)
        print(f"Song: {60 / P:.0f} beats a minute, starting at {b[0]:.1f}s, white flash at {b[flash]:.1f}s")
    else:
        b = np.arange(total + 1) * 60 / a.bpm
    choose(L, s["clips"], a.person, a.style, a.seed)
    plan = dict(word=word, song=song, shape=a.shape, person=a.person, style=a.style, beats=[float(x) for x in b], cuts=[l["m"] for l in L])
    (OUT / "plan.json").write_text(json.dumps(plan))
    finish(plan, s)


def swap(a):
    s, plan = load("scan.json"), load("plan.json")
    names = {}
    for c, cl in enumerate(s["clips"]):
        names.setdefault(Path(cl["file"]).name.lower(), c)
        names.setdefault(Path(cl["file"]).stem.lower(), c)
    for q in a.changes:
        m = re.fullmatch(r"(\d+)=(.+?)(?:@([\d.]+))?(!)?", q)
        if not m or not 1 <= int(m[1]) <= len(plan["cuts"]):
            die(f"'{q}' should look like 12=beach.mp4@3.5 (cut number, clip, second). Add ! at the end if that second is an impact.")
        c = names.get(m[2].lower())
        if c is None:
            die(f"no clip called {m[2]} in the scan")
        plan["cuts"][int(m[1]) - 1] = dict(c=c, t=float(m[3] or 0), hit=int(bool(m[4])), face=False, other=False, s=0, swap=1)
    (OUT / "plan.json").write_text(json.dumps(plan))
    finish(plan, s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("scan")
    q.add_argument("folder")
    q.set_defaults(run=scan)
    q = sub.add_parser("make")
    q.add_argument("--word", required=True)
    q.add_argument("--song", required=True, help="song file, or none")
    q.add_argument("--song-start", type=float, help="second of the song to start at (default: picked for you)")
    q.add_argument("--bpm", type=float, default=130, help="cutting speed when there is no song")
    q.add_argument("--person", default="any", help="number from people.jpg (2,3 if one person has two rows), any, or none")
    q.add_argument("--style", choices=["action", "calm", "mix"], default="mix")
    q.add_argument("--shape", choices=["vertical", "wide"], default="vertical")
    q.add_argument("--seed", type=int, default=1, help="change it for a different mix of clips")
    q.set_defaults(run=make)
    q = sub.add_parser("swap")
    q.add_argument("changes", nargs="+")
    q.set_defaults(run=swap)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
