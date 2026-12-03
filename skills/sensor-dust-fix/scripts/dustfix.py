#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "scipy"]
# ///
"""dustfix - remove sensor-dust shadows from video by flat-field correction.

A dust speck or fibre on the sensor stack attenuates the light reaching a patch of
pixels by a fixed fraction. The picture underneath is still there, so instead of
painting over the patch we measure the attenuation and divide it back out in a
linear-light domain:

    out = phi_inv( phi(in) - a(p - s_t) )

  a(p)   attenuation template of one spot (log domain, <= 0)
  phi    the camera's tone response (code value -> log linear light), fitted from the clip
  s_t    per-frame sub-pixel drift of the shadow (stabiliser moves it by a few px)

Commands: detect, calibrate, apply, verify.  See ../SKILL.md for when to use which.
"""
import argparse, glob, json, math, os, re, subprocess, sys, time
from multiprocessing import get_context
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
import scipy.sparse as sparse
from scipy.sparse.linalg import factorized

K709 = 876 / 896          # BT.709 limited range: chroma excursion relative to luma excursion
OFF = 87.0                # log(v+87) ~ BT.709 OETF in mid tones (v = 10-bit code - 64); initial guess / dark toe
LV = np.arange(-60, 1100.01, 0.5).astype(np.float32)
PADW = 120                # window padding around a spot box: the context used to align a reference onto the frame
REF_EXT = 48              # extra margin stored around a reference patch: capture range of the coarse alignment
MAX_DISP = 900            # px: how far away in the frame a reference for the same scene content may sit
MAX_LAG = 600             # frames: how far away in time a reference is searched
MARGIN = 40               # sample box = mask bbox + MARGIN
ANCHOR = (100.0, 520.0)   # mid-tone range where the initial guess is trusted; fixes the gauge of phi
DXG = np.arange(-4, 4.01, 0.5)
DYG = np.arange(-4, 4.01, 0.5)
EPS = 0.006
TV_MIN_SPREAD = 0.004     # min normalised cost rise at +-1px for a TV-tracked axis to count as measured
TV_SIGMA = 8.0            # frames: default smoothing of the in-frame tracker's costs over time
TV_SIGMAS = (3.0, 5.0, 8.0, 12.0, 18.0)   # candidates the self-test chooses from
PRIOR_L1 = 3.0            # weight that keeps the response correction from growing a slope of its own where the clip has no samples
GROW_DEPTH = -0.12        # only a shadow at least this deep (11 %) may grow beyond its seed or claim unmeasured pixels; a faint spot stays where it was pointed at
SPOT_R = 14               # px: how far from its template a faint spot is searched for in the frame itself
SPOT_T = 10               # frames (Gaussian sigma) over which matched-filter responses are added up before a faint spot is looked for
SPOT_Z = 7.0              # a faint spot counts as seen when its response stands this many robust sigmas above the rest of the search area
SPOT_FULL, SPOT_GONE = 15, 50   # frames from the nearest sighting: corrected in full up to the first, not at all from the second
SPOT_Z_LOW = 4.5          # ... and this much on a frame next to one where it was seen, at the same place
SPOT_GAIN = 1.2           # a spot is never corrected by more than this times its template: readings above 1 are mostly scene detail adding to the response
SPOT_MIN = 20             # a spot is 'found' when at least this many frames agree on where it is
FLAT_GRAD = 6.0           # codes/px: the per-level check uses only reference pixels flatter than this (see cmd_verify)


def jclean(o):
    # strict JSON has no NaN: a number that could not be computed is reported as null
    if isinstance(o, dict): return {k: jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jclean(v) for v in o]
    if isinstance(o, (float, np.floating)): return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    return o


def drop_windows(work, keep=0):
    # The per-frame windows are the bulk of the work dir (about 16 MB per round spot per second of 1080p50, twice that for a fibre) and nothing after
    # calibration reads them: apply decodes the source again and verify uses pairs*.npz.
    for f in glob.glob(os.path.join(work, 'win*_?.npy')):
        m = re.search(r'win(\d+)_[YUV]\.npy$', f)
        if m and int(m.group(1)) >= keep: os.remove(f)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- colour / geometry helpers
def yuv2rgb(y, u, v):
    y = y - 64; cb = (u - 512) * K709; cr = (v - 512) * K709
    return np.stack([y + 1.5748 * cr, y - 0.1873 * cb - 0.4681 * cr, y + 1.8556 * cb])


def rgb2yuv(rgb):
    y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return y + 64, (rgb[2] - y) / 1.8556 / K709 + 512, (rgb[0] - y) / 1.5748 / K709 + 512


def up422(c):
    """co-sited 4:2:2 chroma -> 4:4:4 (linear)."""
    o = np.empty((c.shape[0], c.shape[1] * 2), np.float32)
    o[:, 0::2] = c; o[:, 1:-1:2] = (c[:, :-1] + c[:, 1:]) / 2; o[:, -1] = c[:, -1]
    return o


def shift(img, dx, dy, fl=cv2.INTER_CUBIC):
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=fl, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def shift_nan(L, dx, dy):
    nanm = np.isnan(L).astype(np.float32)
    Ls = shift(np.nan_to_num(L).astype(np.float32), dx, dy)
    ns = cv2.warpAffine(nanm, np.array([[1, 0, dx], [0, 1, dy]], np.float32), (L.shape[1], L.shape[0]),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
    Ls[ns > 0.01] = np.nan
    return Ls


def lut_default():
    return np.maximum.accumulate(np.log(np.maximum(LV + OFF, 0.5)) + 1e-7 * np.arange(len(LV))).astype(np.float64)


WLUM = np.array([0.2126, 0.7152, 0.0722], np.float32)[:, None, None]


def clamp_luma(out, rgb, clip):
    """A pixel the camera clipped stays clipped. The camera clips luma, not the individual channels: a saturated
    highlight carries a channel well above the luma clip (R reached 1000+ on the first clip while luma stopped at 959),
    so a per-channel clamp at the luma clip wrongly holds such pixels back. Bring luma back to the clip, keep chroma."""
    yc = (out * WLUM).sum(0); cap = np.maximum((rgb * WLUM).sum(0), clip)
    return (out - np.maximum(yc - cap, 0)[None]).astype(np.float32)


def correct_rgb(rgb, a, lut, clip):
    """rgb: (3,h,w) code-64 units; a: (h,w) template already shifted; clip: luma clip (code-64). Returns corrected rgb."""
    out = clamp_luma(np.interp(np.interp(rgb, LV, lut) - a[None], lut, LV), rgb, clip)
    return np.where(a[None] < 0, out, rgb)


# ----------------------------------------------------------------------------- ffmpeg io
def probe(src):
    j = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', src]))
    v = next(s for s in j['streams'] if s['codec_type'] == 'video')
    a = next((s for s in j['streams'] if s['codec_type'] == 'audio'), None)
    tc = None
    for s in j['streams']:
        tc = tc or s.get('tags', {}).get('timecode')
    num, den = v['r_frame_rate'].split('/')
    return dict(width=int(v['width']), height=int(v['height']), fps=v['r_frame_rate'], fps_f=float(num) / float(den),
                pix_fmt=v.get('pix_fmt'), nb_frames=int(v['nb_frames']) if v.get('nb_frames') else None,
                color_range=v.get('color_range'), colorspace=v.get('color_space'), codec=v.get('codec_name'), field_order=v.get('field_order'),
                audio=a.get('codec_name') if a else None, timecode=tc, duration=float(j['format'].get('duration', 0)))


def check_source(info, force):
    problems = []
    if info['colorspace'] not in ('bt709', None): problems.append(f"colorspace={info['colorspace']} (maths assumes BT.709)")
    if info['color_range'] not in ('tv', None): problems.append(f"color_range={info['color_range']} (maths assumes limited range)")
    if info['width'] != 1920: problems.append(f"width={info['width']} (pixel constants were tuned at 1920x1080 only)")
    if info['pix_fmt'] != 'yuv422p10le': problems.append(f"pix_fmt={info['pix_fmt']} (processed and written as 10-bit 4:2:2)")
    if info.get('field_order') not in ('progressive', 'unknown', None):
        problems.append(f"field_order={info['field_order']} (interlaced: the two fields are different instants, frame alignment and the template do not hold)")
    for p in problems: log('WARNING: untested source property:', p)
    if problems and not force:
        sys.exit('Refusing to run on an untested source format. Re-run with --force if you accept that and will check the verify report.')
    return problems


def frames(src, W, H):
    fs = W * H * 2 + 2 * (W // 2) * H * 2
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-map', '0:v:0', '-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-'],
                         stdout=subprocess.PIPE)
    try:
        while True:
            b = p.stdout.read(fs)
            if len(b) < fs: break
            a = np.frombuffer(b, np.uint16)
            yield a, a[:W * H].reshape(H, W), a[W * H:W * H + (W // 2) * H].reshape(H, W // 2), a[W * H + (W // 2) * H:].reshape(H, W // 2)
    finally:
        # stop the decoder before closing its pipe: closed first, ffmpeg writes once more and reports "Broken pipe",
        # which reads like a failure in the log when a caller simply had all the frames it wanted
        if p.poll() is None: p.kill()
        p.stdout.close()
        p.wait()


class Win:
    """A per-frame crop of the video stored on disk: Y (N,h,w), U/V (N,h,w/2). x0 is even."""
    def __init__(self, prefix, mode='r', shape=None, rect=None):
        self.prefix = prefix
        if mode == 'w+':
            N, (x0, x1, y0, y1) = shape, rect
            self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
            json.dump(dict(rect=[x0, x1, y0, y1], N=N), open(prefix + '.json', 'w'))
            self.Y = np.lib.format.open_memmap(prefix + '_Y.npy', 'w+', np.uint16, (N, y1 - y0, x1 - x0))
            self.U = np.lib.format.open_memmap(prefix + '_U.npy', 'w+', np.uint16, (N, y1 - y0, (x1 - x0) // 2))
            self.V = np.lib.format.open_memmap(prefix + '_V.npy', 'w+', np.uint16, (N, y1 - y0, (x1 - x0) // 2))
        else:
            m = json.load(open(prefix + '.json')); self.x0, self.x1, self.y0, self.y1 = m['rect']
            self.Y = np.load(prefix + '_Y.npy', mmap_mode='r'); self.U = np.load(prefix + '_U.npy', mmap_mode='r'); self.V = np.load(prefix + '_V.npy', mmap_mode='r')
        self.N = self.Y.shape[0]; self.h = self.y1 - self.y0; self.w = self.x1 - self.x0

    def yuv(self, t, rect=None):
        """float32 y, u444, v444 for absolute rect (x0,x1,y0,y1; x0 even) or the whole window."""
        x0, x1, y0, y1 = rect or (self.x0, self.x1, self.y0, self.y1)
        a, b, c, d = y0 - self.y0, y1 - self.y0, x0 - self.x0, x1 - self.x0
        return (self.Y[t, a:b, c:d].astype(np.float32), up422(self.U[t, a:b, c // 2:d // 2].astype(np.float32)),
                up422(self.V[t, a:b, c // 2:d // 2].astype(np.float32)))


def even_rect(x0, x1, y0, y1, W, H):
    x0 = max(0, int(x0)); x0 -= x0 % 2; x1 = min(W, int(x1)); x1 -= x1 % 2
    return x0, x1, max(0, int(y0)), min(H, int(y1))


def extract(src, info, rects, prefixes, N):
    """One decode pass; writes a Win for every rect. Also returns global motion and max luma code."""
    W, H = info['width'], info['height']
    wins = [Win(p, 'w+', N, r) for p, r in zip(prefixes, rects)]
    prev = None; sh = [(0.0, 0.0)]; ymax = 0; n = 0
    for _, Y, U, V in frames(src, W, H):
        if n >= N: break
        for w in wins:
            w.Y[n] = Y[w.y0:w.y1, w.x0:w.x1]; w.U[n] = U[w.y0:w.y1, w.x0 // 2:w.x1 // 2]; w.V[n] = V[w.y0:w.y1, w.x0 // 2:w.x1 // 2]
        s = cv2.resize(Y.astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, s); sh.append((dx * W / 480, dy * H / 270))
        prev = s; ymax = max(ymax, int(Y.max())); n += 1
    for w in wins: w.Y.flush(); w.U.flush(); w.V.flush()
    return np.cumsum(np.array(sh), axis=0), ymax, n


class RefStore:
    """Reference patches, one per planned pair: the spot window displaced by an integer offset in another frame, with
    REF_EXT px of extra context on every side. Y == 0 marks pixels that fall outside the frame."""
    def __init__(self, prefix, mode='r', count=None, rect=None):
        if mode == 'w+':
            x0, x1, y0, y1 = rect; h = y1 - y0 + 2 * REF_EXT; w = x1 - x0 + 2 * REF_EXT
            self.Y = np.lib.format.open_memmap(prefix + '_Y.npy', 'w+', np.uint16, (count, h, w))
            self.U = np.lib.format.open_memmap(prefix + '_U.npy', 'w+', np.uint16, (count, h, w // 2))
            self.V = np.lib.format.open_memmap(prefix + '_V.npy', 'w+', np.uint16, (count, h, w // 2))
        else:
            self.Y = np.load(prefix + '_Y.npy', mmap_mode='r'); self.U = np.load(prefix + '_U.npy', mmap_mode='r'); self.V = np.load(prefix + '_V.npy', mmap_mode='r')

    def yuv(self, j):
        return self.Y[j].astype(np.float32), up422(self.U[j].astype(np.float32)), up422(self.V[j].astype(np.float32))


def extract_refs(src, info, jobs, rect, prefix):
    """One decode pass that stores, for every planned pair (t, r, ox, oy), the window rect displaced by (ox, oy) in frame r."""
    W, H = info['width'], info['height']; x0, x1, y0, y1 = rect; E = REF_EXT
    store = RefStore(prefix, 'w+', len(jobs), rect); by = {}
    for j, (t, r, ox, oy) in enumerate(jobs): by.setdefault(int(r), []).append((j, int(ox), int(oy)))
    last = max(by)
    for n, (_, Y, U, V) in enumerate(frames(src, W, H)):
        if n > last: break
        for j, ox, oy in by.get(n, ()):
            a0, a1, b0, b1 = x0 - E + ox, x1 + E + ox, y0 - E + oy, y1 + E + oy
            c0, c1, d0, d1 = max(a0, 0), min(a1, W), max(b0, 0), min(b1, H)
            if c0 >= c1 or d0 >= d1: continue
            store.Y[j, d0 - b0:d1 - b0, c0 - a0:c1 - a0] = Y[d0:d1, c0:c1]
            store.U[j, d0 - b0:d1 - b0, (c0 - a0) // 2:(c1 - a0) // 2] = U[d0:d1, c0 // 2:c1 // 2]
            store.V[j, d0 - b0:d1 - b0, (c0 - a0) // 2:(c1 - a0) // 2] = V[d0:d1, c0 // 2:c1 // 2]
    store.Y.flush(); store.U.flush(); store.V.flush()


def crop_pad(img, x0, x1, y0, y1):
    """img[y0:y1, x0:x1] with zeros where the rectangle leaves the image."""
    out = np.zeros((y1 - y0, x1 - x0), img.dtype); H, W = img.shape
    c0, c1, d0, d1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if c0 < c1 and d0 < d1: out[d0 - y0:d1 - y0, c0 - x0:c1 - x0] = img[d0:d1, c0:c1]
    return out


# ----------------------------------------------------------------------------- detect
def rank_candidates(med, W, H):
    """Dark blobs of the fine map, each scored against the unrest of the map right around it: a 2 % spot on open sky
    is a clear find, the same dip inside a band of foliage residue is not."""
    sm = cv2.GaussianBlur(med, (0, 0), 2)
    loc = cv2.GaussianBlur(sm, (0, 0), 25); dev = np.sqrt(cv2.GaussianBlur((sm - loc) ** 2, (0, 0), 40))     # local unrest
    n, lab, st, cen = cv2.connectedComponentsWithStats(((sm - loc) < -np.maximum(0.004, 2.5 * dev)).astype(np.uint8))
    cands = []
    for j in range(1, n):
        x, y, w, h, area = st[j]
        if area < 30 or area > 30000 or max(w, h) > 500: continue
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2: continue          # the blur itself darkens the frame border
        m = lab[y:y + h, x:x + w] == j; depth = float((sm - loc)[y:y + h, x:x + w][m].min())
        x0, x1, y0, y1 = max(0, x - 70), min(W, x + w + 70), max(0, y - 70), min(H, y + h + 70)
        ring = np.ones((y1 - y0, x1 - x0), bool); ring[max(0, y - 12 - y0):y + h + 12 - y0, max(0, x - 12 - x0):x + w + 12 - x0] = False
        v = (sm - loc)[y0:y1, x0:x1][ring]; noise = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 5e-4
        cands.append(dict(x=int(cen[j][0]), y=int(cen[j][1]), r=int(max(w, h) / 2 + 8), w=int(w), h=int(h), depth=round(depth, 4),
                          fill=round(float(area) / float(w * h), 2), score=round(-depth / noise, 1)))
    return cands


def cmd_detect(a):
    info = probe(a.video); check_source(info, a.force); os.makedirs(a.work, exist_ok=True)
    W, H = info['width'], info['height']
    prev = None; cum = np.zeros(2); last = None; sel = []; fine = []; tex = []; allcum = []; ymax = 0
    for _, Y, U, V in frames(a.video, W, H):
        s = cv2.resize(Y.astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, s); cum = cum + (dx * W / 480, dy * H / 270)
        prev = s; allcum.append(cum.copy()); ymax = max(ymax, int(Y.max()))
        if last is None or np.hypot(*(cum - last)) >= 12:
            l = np.log(np.clip(Y.astype(np.float32) - 64, 4, None))
            sel.append((l - cv2.GaussianBlur(l, (0, 0), 40)).astype(np.float16)); last = cum.copy()
            f = l - cv2.GaussianBlur(l, (0, 0), 12); fine.append(f.astype(np.float16))
            tex.append(np.sqrt(cv2.GaussianBlur(f * f, (0, 0), 12)).astype(np.float16))
            if len(sel) > 160: sel = sel[::2]; fine = fine[::2]; tex = tex[::2]
    allcum = np.array(allcum); span = allcum.max(0) - allcum.min(0)
    np.savez(os.path.join(a.work, 'scan.npz'), cum=allcum, ymax=ymax)
    res = dict(frames=len(allcum), motion_span_px=[round(float(span[0]), 1), round(float(span[1]), 1)], frames_used=len(sel),
               max_luma_code=ymax, candidates=None, map=None, map_wide=None)
    if len(sel) < 12:
        res['error'] = 'insufficient camera motion: a fixed spot cannot be separated from the scene in this clip'
        print(json.dumps(res, ensure_ascii=False)); return
    # Wide map: everything brighter or darker than its 40 px surroundings, median over the sampled frames. Shows large
    # soft shadows, but outdoors the horizon, a tree line or a fence sit at the same height for the whole pan and
    # print through as bands.
    wide = np.median(np.stack(sel).astype(np.float32), axis=0); del sel
    cv2.imwrite(os.path.join(a.work, 'detect_map_wide.png'), np.clip(128 + wide * 1500, 0, 255).astype(np.uint8))
    # Fine map: 12 px surroundings, and for every pixel only the frames where the picture around it was calm (sky,
    # ground, a wall, a jacket). A spot is the same in every frame; scene texture is what is being voted out.
    fine = np.stack(fine); tex = np.stack(tex); med = np.empty((H, W), np.float32); keep = max(8, int(0.35 * len(fine)))
    for y0 in range(0, H, 90):
        f = fine[:, y0:y0 + 90].astype(np.float32); t = tex[:, y0:y0 + 90].astype(np.float32)
        order = np.argsort(t, axis=0)[:keep]; med[y0:y0 + 90] = np.median(np.take_along_axis(f, order, axis=0), axis=0)
    del fine, tex
    np.save(os.path.join(a.work, 'detect_map.npy'), med)
    png = os.path.join(a.work, 'detect_map.png'); cv2.imwrite(png, np.clip(128 + med * 2500, 0, 255).astype(np.uint8))
    cands = rank_candidates(med, W, H)
    cands.sort(key=lambda c: -c['score']); res['candidates'] = cands[:20]; res['map'] = png
    res['map_wide'] = os.path.join(a.work, 'detect_map_wide.png')
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- pair collection (parallel)
G = {}


def _pairs_init(prefix, refprefix, maskfile, gmaskfile, cumfile, jobsfile):
    cv2.setNumThreads(1)
    G['win'] = Win(prefix); G['refs'] = RefStore(refprefix); G['S'] = np.load(maskfile).astype(np.uint8)
    G['cum'] = np.load(cumfile); G['jobs'] = np.load(jobsfile)
    S = G['S']; G['Sd'] = cv2.dilate(S, np.ones((9, 9), np.uint8)); win = G['win']
    # every known spot, in frame coordinates: a reference must not sit under any of them, this one included
    G['GM'] = cv2.dilate(np.load(gmaskfile).astype(np.uint8), np.ones((9, 9), np.uint8))
    G['Sall'] = np.maximum(G['Sd'], G['GM'][win.y0:win.y1, win.x0:win.x1])
    ys, xs = np.nonzero(S); h, w = S.shape
    bx0 = max(0, xs.min() - MARGIN); bx0 -= bx0 % 2; bx1 = min(w, xs.max() + 1 + MARGIN); bx1 -= bx1 % 2
    G['box'] = (bx0, bx1, max(0, ys.min() - MARGIN), min(h, ys.max() + 1 + MARGIN))
    G['ring'] = cv2.dilate(S, np.ones((61, 61), np.uint8)).astype(bool) & ~G['Sall'].astype(bool)
    G['hann'] = cv2.createHanningWindow((w, h), cv2.CV_32F)


def _ncc(a, b, m):
    a = a[m]; b = b[m]; a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _pair_job(j):
    t, r, ox, oy = (int(v) for v in G['jobs'][j]); win = G['win']; Sall = G['Sall']; cum = G['cum']; wh, ww = Sall.shape
    bx0, bx1, by0, by1 = G['box']; sl = np.s_[by0:by1, bx0:bx1]; E = REF_EXT
    d = cum[r] - cum[t]
    T, Tu, Tv = win.yuv(t); R, Ru, Rv = G['refs'].yuv(j)
    inR = (R > 0).astype(np.uint8)
    SR = crop_pad(G['GM'], win.x0 - E + ox, win.x1 + E + ox, win.y0 - E + oy, win.y1 + E + oy)   # spots as they sit in the reference patch
    nn = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP

    def tmask(Wm):
        sref = cv2.warpAffine(SR, Wm, (ww, wh), flags=nn); inb = cv2.warpAffine(inR, Wm, (ww, wh), flags=nn)
        return (Sall == 0) & (sref == 0) & (inb > 0)
    # Two starting points: the global camera motion, and a phase correlation of the two patches themselves. The content
    # under the spot is often not what dominates the frame (a person in front of a far background), so the global
    # motion can be tens of pixels off there.
    inits = [np.array([[1, 0, E + d[0] - ox], [0, 1, E + d[1] - oy]], np.float32)]
    (sx, sy), _ = cv2.phaseCorrelate(T, np.ascontiguousarray(R[E:E + wh, E:E + ww]), G['hann'])
    if abs(sx) < E - 6 and abs(sy) < E - 6 and np.hypot(sx - (d[0] - ox), sy - (d[1] - oy)) > 1.5:
        inits.append(np.array([[1, 0, E + sx], [0, 1, E + sy]], np.float32))
    best = None
    for Wi in inits:
        m = tmask(Wi)
        if m.sum() < 0.25 * m.size: continue
        sc = _ncc(T, cv2.warpAffine(R, Wi, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), m)
        if best is None or sc > best[0]: best = (sc, Wi, m)
    if best is None: return None
    _, Wi, m = best
    # ECC wants both images the same size when a mask is given: cut the reference at the integer part of the start
    # offset, refine the rest, then put the offset back so Wm maps window coordinates to reference-patch coordinates.
    ix = int(np.clip(round(float(Wi[0, 2])), 0, 2 * E)); iy = int(np.clip(round(float(Wi[1, 2])), 0, 2 * E))
    Wm = np.array([[1, 0, Wi[0, 2] - ix], [0, 1, Wi[1, 2] - iy]], np.float32)
    try:
        cc, Wm = cv2.findTransformECC(T, np.ascontiguousarray(R[iy:iy + wh, ix:ix + ww]), Wm, cv2.MOTION_AFFINE,
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), m.astype(np.uint8) * 255, 5)
    except cv2.error:
        return None
    # A pan changes scale and shear by well under a percent across such a window. On content with one dominant edge
    # direction the affine fit runs away instead (27 % stretch seen on a railing); that is a failed alignment.
    if np.abs(Wm[:, :2] - np.eye(2)).max() > 0.03: return None
    Wm[0, 2] += ix; Wm[1, 2] += iy
    fl = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    Rw = cv2.warpAffine(R, Wm, (ww, wh), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    inb = cv2.erode(cv2.warpAffine(inR, Wm, (ww, wh), flags=nn), np.ones((7, 7), np.uint8))
    Sref2 = cv2.warpAffine(SR, Wm, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    Uw = cv2.warpAffine(Ru, Wm, (ww, wh), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    Vw = cv2.warpAffine(Rv, Wm, (ww, wh), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    valid = (inb > 0) & (Sref2 == 0); ring = G['ring'] & valid
    if ring.sum() < 800: return None
    a = T[ring] - 64; b = Rw[ring] - 64; ok = (b > 20) & (a > 20) & (a < 850) & (b < 850)
    gain = float(np.median(a[ok] / b[ok])) if ok.sum() > 300 else 1.0
    res = float(np.median(np.abs(a - b * gain)))
    C = (np.clip(np.stack([Rw[sl], Uw[sl], Vw[sl]]), 0, 2040) * 32).astype(np.uint16)
    O = (np.stack([T[sl], Tu[sl], Tv[sl]]) * 32).astype(np.uint16)
    return C, O, valid[sl], (t, r, cc, gain, res, d[0], d[1], int(ok.sum()))


def plan_pairs(cum, mw, mh, rect, W, H, nref, nonoverlap, max_pairs):
    """Which (frame, reference frame, integer offset) pairs to try. A reference is the same scene content seen where
    no spot covers it, so the content must have travelled: by more than the spot itself when nonoverlap is set (every
    pixel of the spot then has a clean reference), by at least 28 px otherwise (part of the spot has). The offset can
    be anywhere in the frame: a long horizontal fibre under a horizontal pan only clears itself after its full length."""
    N = len(cum); x0, x1, y0, y1 = rect; ww, wh = x1 - x0, y1 - y0; jobs = []
    step = max(20.0, 0.3 * max(mw, mh))
    for t in range(N):
        for rs in (np.arange(t + 1, min(N, t + MAX_LAG)), np.arange(t - 1, max(-1, t - MAX_LAG), -1)):
            if not len(rs): continue
            D = cum[rs] - cum[t]; out = (np.abs(D) > MAX_DISP).any(1)
            if out.any(): D = D[:int(np.argmax(out))]
            far = ((np.abs(D[:, 0]) >= mw + 16) | (np.abs(D[:, 1]) >= mh + 16)) if nonoverlap else np.hypot(D[:, 0], D[:, 1]) >= 28
            last = None; got = 0
            for i in np.nonzero(far)[0]:
                d = D[i]
                if last is not None and np.hypot(*(d - last)) < step: continue
                ox = 2 * int(round(d[0] / 2)); oy = int(round(d[1]))
                if min(x1 + ox, W) - max(x0 + ox, 0) < 0.6 * ww or min(y1 + oy, H) - max(y0 + oy, 0) < 0.6 * wh: continue
                jobs.append((t, int(rs[i]), ox, oy)); last = d; got += 1
                if got >= nref: break
    if len(jobs) > max_pairs:
        jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, max_pairs).astype(int)]
    return jobs


def collect_pairs(src, info, prefix, rect, mask, gmask, cum, work, tag, max_pairs, nref, nonoverlap, procs, clip):
    """Motion-compensated reference pairs for one spot. mask: bool in window coords; gmask: every spot, frame coords;
    clip: luma clip (code-64).

    Two rounds. On handheld footage most of the clip gives no usable reference at all (parallax, people walking
    through, motion blur that differs between the two frames), and the usable stretches are short: a few dozen frames
    of clean pan across a far background. A uniform sample of the planned pairs mostly lands outside them. So the first
    round spends a third of the budget uniformly to find where alignment works, the second spends the rest on the
    frames next to the ones that did."""
    ys, xs = np.nonzero(mask); mh, mw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    allj = plan_pairs(cum, mw, mh, rect, info['width'], info['height'], nref, nonoverlap, 10 ** 9)
    if not allj: return None
    mf, gf, cf = (os.path.join(work, f'{tag}_{n}.npy') for n in ('mask', 'gmask', 'cum'))
    np.save(mf, mask); np.save(gf, gmask); np.save(cf, cum)

    def run(jobs, rnd):
        rp = os.path.join(work, f'{tag}_ref'); jf = os.path.join(work, f'{tag}_jobs.npy')
        extract_refs(src, info, jobs, rect, rp); np.save(jf, np.array(jobs, np.int64))
        args = (prefix, rp, mf, gf, cf, jf)
        with get_context('spawn').Pool(procs, initializer=_pairs_init, initargs=args) as pool:
            out = [o for o in pool.imap(_pair_job, range(len(jobs)), chunksize=8) if o is not None]
        for ext in ('_Y.npy', '_U.npy', '_V.npy'):
            if os.path.exists(rp + ext): os.remove(rp + ext)
        return out, args
    n1 = len(allj) if len(allj) <= max_pairs else max(max_pairs // 3, min(200, max_pairs))
    first = sorted(set(np.linspace(0, len(allj) - 1, n1).astype(int).tolist()))
    out, args = run([allj[i] for i in first], 1)
    ok1 = sorted({int(o[3][0]) for o in out if o[3][2] > 0.97 and o[3][4] < 14})
    if len(allj) > len(first) and ok1 and len(first) < max_pairs:
        near = np.zeros(len(cum), bool)
        for t in ok1: near[max(0, t - 15):t + 16] = True
        tried = set(first); rest = [i for i, j in enumerate(allj) if i not in tried and near[j[0]]]
        if len(rest) > max_pairs - len(first):
            rest = [rest[i] for i in np.linspace(0, len(rest) - 1, max_pairs - len(first)).astype(int)]
        if rest:
            out2, args = run([allj[i] for i in rest], 2); out += out2; first = first + rest
    ngood = sum(1 for o in out if o[3][2] > 0.97 and o[3][4] < 14)
    log(f'{tag}: {len(allj)} pairs planned, {len(first)} tried, {len(out)} aligned, {ngood} good; '
        f'frames with a good reference: {len({int(o[3][0]) for o in out if o[3][2] > 0.97 and o[3][4] < 14})}/{len(cum)}')
    S = mask.astype(np.uint8); Sd = cv2.dilate(S, np.ones((9, 9), np.uint8)); h, w = S.shape
    GM = cv2.dilate(gmask.astype(np.uint8), np.ones((9, 9), np.uint8))
    Sall = np.maximum(Sd, GM[rect[2]:rect[3], rect[0]:rect[1]])
    bx0 = max(0, xs.min() - MARGIN); bx0 -= bx0 % 2; bx1 = min(w, xs.max() + 1 + MARGIN); bx1 -= bx1 % 2
    by0, by1 = max(0, ys.min() - MARGIN), min(h, ys.max() + 1 + MARGIN)
    ring = (cv2.dilate(S, np.ones((61, 61), np.uint8)).astype(bool) & ~Sall.astype(bool))[by0:by1, bx0:bx1].copy()
    if not out: return None
    return dict(C=np.array([o[0] for o in out]), O=np.array([o[1] for o in out]), valid=np.array([o[2] for o in out]),
                meta=np.array([o[3] for o in out], np.float64), box=np.array((bx0, bx1, by0, by1)),
                ring=ring, clip=np.float64(clip), tried=np.int64(len(first)))


def pair_phi(P, i, lut):
    """Pair i as (reference rgb as stored, observed rgb, phi(reference) brought to the observed frame's exposure, phi(observed)).

    Two frames of a clip differ slightly in exposure (vignetting, flicker, auto-exposure). That difference is an
    offset in phi, measured here on the ring of unshadowed pixels around the spot. It must not be applied as a gain
    on code values: in the highlights the knee compresses a 1 % exposure change into far less than 1 % of code value,
    and a code-domain gain then reads as a residual of several codes on pixels that were never corrected."""
    C = P['C'][i].astype(np.float32) / 32; O = P['O'][i].astype(np.float32) / 32
    cr = yuv2rgb(C[0], C[1], C[2]); orr = yuv2rgb(O[0], O[1], O[2])
    pc = np.interp(cr, LV, lut); po = np.interp(orr, LV, lut); top = float(P['clip']) - 6
    ok = P['valid'][i] & P['ring'] & (cr.min(0) > 40) & (orr.min(0) > 40) & (cr.max(0) < top) & (orr.max(0) < top)
    off = float(np.median((po - pc).mean(0)[ok])) if ok.sum() >= 300 else math.log(max(float(P['meta'][i, 3]), 1e-3))
    return cr, orr, pc + off, po


def pair_rgb(P, i, lut):
    """clean reference rgb (exposure-matched to the observed frame, see pair_phi) and observed rgb, code-64 units."""
    cr, orr, pc, po = pair_phi(P, i, lut)
    return np.interp(pc, lut, LV).astype(np.float32), orr


def good_pairs(P, res_max=10.0):
    m = P['meta']; return np.nonzero((m[:, 2] > 0.97) & (m[:, 4] < res_max))[0]


def dphi_maps(P, idx, lut, lo, hi):
    out = np.empty((len(idx),) + P['valid'].shape[1:], np.float32)
    for n, i in enumerate(idx):
        cr, orr, pc, po = pair_phi(P, i, lut)
        ok = P['valid'][i] & (cr.max(0) < hi) & (cr.min(0) > lo) & (orr.min(0) > 0.4 * lo)
        out[n] = np.where(ok, (po - pc).mean(0), np.nan)
    return out


def template_median(D, tt, S, relmask=None, mincnt=12):
    acc = []
    for n in range(len(D)):
        if relmask is not None and not relmask[tt[n]]: continue
        acc.append(shift_nan(D[n], -S[tt[n], 0], -S[tt[n], 1]) if S[tt[n]].any() else D[n])
    if len(acc) < mincnt: return None, None
    acc = np.array(acc); cnt = (~np.isnan(acc)).sum(0)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); T = np.nanmedian(acc, axis=0)
    T[cnt < mincnt] = np.nan
    return T, cnt


def clean_template(Traw, seed_mask=None):
    """Smooth slightly, keep the connected shadow, feather to zero, remove the background offset."""
    T = cv2.GaussianBlur(np.nan_to_num(Traw).astype(np.float32), (0, 0), 0.7)
    sm = cv2.GaussianBlur(T, (0, 0), 1.5); thr = max(0.004, 0.02 * abs(float(sm.min())))
    n, lab, st, cen = cv2.connectedComponentsWithStats((sm < -thr).astype(np.uint8))
    if n < 2: return None, None
    if seed_mask is not None and (lab[seed_mask] > 0).any():
        ov = np.bincount(lab[seed_mask], minlength=n)[1:]; big = 1 + int(np.argmax(ov))
    else:
        big = 1 + int(np.argmax(st[1:, 4]))
    core = (lab == big).astype(np.uint8)
    reg = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    dist = cv2.distanceTransform(reg, cv2.DIST_L2, 5); w = np.clip(dist / 6.0, 0, 1); w = w * w * (3 - 2 * w)
    ring = cv2.dilate(reg, np.ones((21, 21), np.uint8)).astype(bool) & ~reg.astype(bool)
    off = float(np.median(T[ring])) if ring.any() else 0.0
    return np.minimum((T - off) * w, 0.0).astype(np.float32), reg.astype(bool)


def pair_track(D, tt, T, reg, N, S0):
    """Per-frame shift of the shadow from pair data: robust LSQ of the frame's dphi map against the template."""
    regd = cv2.dilate(reg.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool); need = 0.25 * regd.sum()
    rows = []
    import warnings
    for f in np.unique(tt):
        sel = np.nonzero(tt == f)[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            L = np.nanmedian(np.where(regd[None], D[sel], np.nan), axis=0) if len(sel) > 1 else np.where(regd, D[sel[0]], np.nan)
        w = ~np.isnan(L)
        if w.sum() < need: continue
        dx, dy = S0[f]; al = 1.0; b = L[w]; sg = np.nan; edge = False
        for it in range(10):
            Ts = shift(T, dx, dy); gy, gx = np.gradient(Ts)
            A = np.stack([Ts[w], -al * gx[w], -al * gy[w], np.ones(w.sum())], 1); wt = np.ones(len(b))
            for k in range(3):
                sol = np.linalg.lstsq(A * wt[:, None], b * wt, rcond=None)[0]; rr = b - A @ sol
                sg = 1.4826 * np.median(np.abs(rr)) + 1e-6; wt = np.sqrt(np.minimum(1, 2 * sg / np.maximum(np.abs(rr), 1e-9)))
            al = float(sol[0]); dx = float(np.clip(dx + sol[1], -5, 5)); dy = float(np.clip(dy + sol[2], -5, 5))
            if abs(sol[1]) < 0.01 and abs(sol[2]) < 0.01: break
        edge = abs(dx) >= 4.99 or abs(dy) >= 4.99
        rel = (len(sel) >= 2) and abs(al - 1) < 0.2 and not edge and sg < 0.04
        rows.append((f, dx, dy, al, sg, w.sum(), len(sel), rel))
    return np.array(rows, np.float64)


def dense_track(tr, N):
    """Reliable pair-track rows -> dense (N,2) trajectory (held at the ends) and a per-frame 'measured' mask."""
    S = np.zeros((N, 2)); rel = np.zeros(N, bool)
    if tr is None or len(tr) == 0: return S, rel
    r = tr[tr[:, 7] > 0]
    if len(r) < 8: return S, rel
    full = np.arange(N)
    for c, k in ((1, 9), (2, 5)):
        S[:, c - 1] = gaussian_filter1d(np.interp(full, r[:, 0], median_filter(r[:, c], k, mode='nearest')), 2.5, mode='nearest')
    rel[r[:, 0].astype(int)] = True
    rel = gaussian_filter1d(rel.astype(float), 3, mode='constant') > 0.25
    return S, rel


# ----------------------------------------------------------------------------- response curve
def fit_phi(a, c, o, clip, prior=None, l1=None, l2=1.0):
    """Fit phi (piecewise linear in code value) from samples: phi(o) - phi(c) = a. Returns lut, coverage, diagnostics.

    With a prior curve (same camera and picture settings, measured on another clip) the unknown is the correction to
    it: smooth, and with no slope of its own where this clip has no samples. A clip whose usable reference frames all
    show mid-grey foliage then corrects the levels it saw and keeps the prior everywhere else, instead of bending the
    whole curve to fit a narrow range."""
    top = clip - np.array([89, 69, 54, 41, 31, 23, 17, 12, 8, 5, 2], np.float32)
    base = np.array([-40, -10, 10, 30, 50, 75, 100, 130, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680,
                     720, 760, 790, 820, 845], np.float32)
    kn = np.r_[base[base < top[0] - 20], top, clip + 1, clip + 41].astype(np.float32); K = len(kn)

    def basis(v):
        v = np.clip(v, kn[0], kn[-1]); j = np.clip(np.searchsorted(kn, v) - 1, 0, K - 2); return j, (v - kn[j]) / (kn[j + 1] - kn[j])
    keep = (c < clip - 3) & (c > -15); a, c, o = a[keep], c[keep], o[keep]
    aed = np.r_[-2, -0.70, -0.60, -0.52, -0.45, -0.39, -0.34, -0.30, -0.26, -0.22, -0.19, -0.16, -0.13, -0.10, -0.08, -0.06, -0.045, -0.03]
    lev = np.r_[np.arange(-20, clip - 59, 15), np.arange(clip - 59, clip - 1.9, 3)]
    key = np.digitize(a, aed) * 1000 + np.digitize(c, lev)
    order = np.argsort(key, kind='stable'); ks, st, cn = np.unique(key[order], return_index=True, return_counts=True)
    # Deep pixels on dark scenery are what reaches the toe of the curve, and there are never many of them. With a prior
    # the fit is a regularised correction, so it can afford smaller cells; without one the cells stay large.
    nmin, nfull = (200, 6000) if prior is not None else (600, 30000)
    pts = [(np.median(c[order[s:s + n]]), np.median(o[order[s:s + n]]), np.median(a[order[s:s + n]]), n) for s, n in zip(st, cn) if n >= nmin]
    if len(pts) < 60: return None, None, dict(error=f'too few aggregated points ({len(pts)})')
    pts = np.array(pts)
    A = np.zeros((len(pts), K))
    for i, (c_, o_, ac, n) in enumerate(pts):
        j, w = basis(np.float32(o_)); A[i, j] += 1 - w; A[i, j + 1] += w
        j, w = basis(np.float32(c_)); A[i, j] -= 1 - w; A[i, j + 1] -= w
    D = np.zeros((K - 2, K)); lamv = np.zeros(K - 2)
    for i in range(K - 2):
        h1 = kn[i + 1] - kn[i]; h2 = kn[i + 2] - kn[i + 1]; D[i, i] = 1 / h1; D[i, i + 1] = -1 / h1 - 1 / h2; D[i, i + 2] = 1 / h2
        lamv[i] = 60 if kn[i + 1] < clip - 60 else 8
    wt = np.sqrt(np.minimum(pts[:, 3], nfull) / nfull)
    lo = float(max(130.0, np.percentile(pts[:, 1], 2))); hi = float(pts[:, 0].max())
    if prior is not None:
        th0 = np.interp(kn, LV, prior); D1 = np.zeros((K - 1, K)); pin = np.zeros((1, K)); pin[0, int(np.argmin(np.abs(kn - 360)))] = 100.0
        for i in range(K - 1): D1[i, i] = -1 / (kn[i + 1] - kn[i]); D1[i, i + 1] = 1 / (kn[i + 1] - kn[i])
        for boost in (1, 4, 16):
            hw = np.ones(len(pts))
            for irls in range(5):
                M = np.vstack([A * (wt * hw)[:, None], D * (lamv * l2 * boost)[:, None], D1 * ((PRIOR_L1 if l1 is None else l1) * boost), pin])
                b = np.r_[(pts[:, 2] - A @ th0) * wt * hw, np.zeros(K - 2 + K - 1 + 1)]
                dl = np.linalg.lstsq(M, b, rcond=None)[0]; res = A @ (th0 + dl) - pts[:, 2]
                sg = 1.4826 * np.median(np.abs(res)); hw = np.sqrt(np.minimum(1, 2 * sg / np.maximum(np.abs(res), 1e-9)))
            lut = prior + np.interp(LV, kn, dl)
            if (np.diff(lut[(LV > -40) & (LV < clip + 40)]) > 0).all(): break
        else:
            return None, None, dict(error='fitted curve is not monotonic')
        lut = np.maximum.accumulate(lut + 1e-7 * np.arange(len(LV)))
        return lut, (lo, hi), dict(points=len(pts), robust_sigma=float(sg), max_change_vs_prior=float(np.abs(dl - np.interp(360, kn, dl)).max()))
    for boost in (1, 4, 16):
        hw = np.ones(len(pts))
        for irls in range(5):
            M = np.vstack([A * (wt * hw)[:, None], D * (lamv * boost)[:, None]]); b = np.r_[pts[:, 2] * wt * hw, np.zeros(K - 2)]
            th = np.linalg.lstsq(M, b, rcond=None)[0]; res = A @ th - pts[:, 2]
            sg = 1.4826 * np.median(np.abs(res)); hw = np.sqrt(np.minimum(1, 2 * sg / np.maximum(np.abs(res), 1e-9)))
        if (np.diff(th) > 0).all(): break
    else:
        return None, None, dict(error='fitted curve is not monotonic')
    # gauge: same mean slope as the initial guess over the anchor range
    k = math.log((ANCHOR[1] + OFF) / (ANCHOR[0] + OFF)) / (np.interp(ANCHOR[1], kn, th) - np.interp(ANCHOR[0], kn, th))
    th = th * k; th = th - np.interp(360, kn, th) + math.log(360 + OFF)
    lut = np.interp(LV, kn, th)
    p0 = np.interp(lo, kn, th); s0 = (np.interp(lo + 1, kn, th) - np.interp(lo - 1, kn, th)) / 2
    d = LV < lo; lut[d] = p0 + s0 * (lo + OFF) * np.log(np.maximum(LV[d] + OFF, 0.5) / (lo + OFF))      # dark toe: not measured, assumed
    t = LV > clip - 1; sl = (np.interp(clip - 1, kn, th) - np.interp(clip - 5, kn, th)) / 4
    lut[t] = np.interp(clip - 1, kn, th) + sl * (LV[t] - (clip - 1))
    lut = np.maximum.accumulate(lut + 1e-7 * np.arange(len(LV)))
    return lut, (lo, hi), dict(points=len(pts), robust_sigma=float(sg), gauge_scale=float(k))


def phi_samples(P, idx, tt, T, S, anchored, lut, thr=-0.03):
    A_, C_, O_ = [], [], []
    for n, i in enumerate(idx):
        Ts = shift(T, *S[tt[n]]) if S[tt[n]].any() else T
        v = P['valid'][i] & (Ts < thr) & anchored
        if not v.any(): continue
        cr, orr = pair_rgb(P, i, lut)
        A_.append(np.repeat(Ts[v][None], 3, 0).ravel()); C_.append(cr[:, v].ravel()); O_.append(orr[:, v].ravel())
    if not A_: return None
    return np.concatenate(A_), np.concatenate(C_), np.concatenate(O_)


# ----------------------------------------------------------------------------- flat-field samples for the ends of the curve
class Harmonic:
    """Fill a fixed hole from its rim by solving Laplace's equation: across a thin shadow this is the straight
    interpolation between the two sides. The system is factorised once, then every frame is one back-substitution."""
    def __init__(self, hole):
        h, w = hole.shape; idx = -np.ones((h, w), np.int64); ys, xs = np.nonzero(hole); idx[ys, xs] = np.arange(len(ys))
        self.ys, self.xs = ys, xs; n = len(ys); rows, cols, vals = [], [], []; diag = np.zeros(n); self.rim = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = ys + dy, xs + dx; ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            j = np.where(ok, idx[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], -2); diag += ok
            ins = j >= 0; rows.append(np.nonzero(ins)[0]); cols.append(j[ins]); vals.append(-np.ones(int(ins.sum())))
            b = j == -1; self.rim.append((np.nonzero(b)[0], yy[b], xx[b]))
        A = sparse.csc_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
        self.solve = factorized(A)

    def fill(self, img):
        rhs = np.zeros(len(self.ys))
        for i, yy, xx in self.rim: np.add.at(rhs, i, img[yy, xx])
        out = img.copy(); out[self.ys, self.xs] = self.solve(rhs); return out


def flat_samples(prefix, box, T, track, clip, N, step=2):
    """(a, clean, observed) samples from frames where the picture around the shadow is flat: a dark jacket, hair, a
    white hood, open sky. There the clean value under the shadow is simply what surrounds it, no reference frame
    needed. Such surfaces are exactly the levels the reference pairs of an outdoor clip never reach (they come from
    textured mid-grey backgrounds), and they are where a wrong curve shows: C2558 corrected with the assumed toe came
    out 13 codes too bright on dark hair at code 140, a 39 % overshoot of the correction.
    Not a substitute for pairs in general: on anything but a flat surface the interpolation is biased (see outdoor.md)."""
    win = Win(prefix); x0, x1, y0, y1 = box; h, w = T.shape
    hole = cv2.dilate((T < -0.004).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if hole.all() or not hole.any(): return None
    H = Harmonic(hole); wt = (~hole).astype(np.float32); den12 = np.maximum(cv2.GaussianBlur(wt, (0, 0), 12), 1e-6); den2 = np.maximum(cv2.GaussianBlur(wt, (0, 0), 1.5), 1e-6)
    A, C, O, F = [], [], [], []
    for t in range(0, N, step):
        rgb = yuv2rgb(*win.yuv(t, (x0, x1, y0, y1))); lum = (rgb * WLUM).sum(0)
        rim = np.where(hole, lum, cv2.GaussianBlur(lum * wt, (0, 0), 1.5) / den2); bg = H.fill(rim)
        hp = (lum - cv2.GaussianBlur(np.where(hole, bg, lum), (0, 0), 6)) ** 2
        tex = np.sqrt(cv2.GaussianBlur(hp * wt, (0, 0), 12) / den12); gy, gx = np.gradient(bg)
        q = np.sqrt(tex ** 2 + (np.hypot(gx, gy) * 15) ** 2)                       # codes: unrest around the hole plus the ramp across it
        am = shift(T, *track[t]); ok = (am < -0.12) & (q < np.maximum(5.0, 0.03 * (bg + OFF))) & (bg < clip - 8)
        if ok.sum() < 200: continue
        for ch in range(3):
            c = rgb[ch]; b = H.fill(np.where(hole, c, cv2.GaussianBlur(c * wt, (0, 0), 1.5) / den2))
            A.append(am[ok]); C.append(b[ok].astype(np.float32)); O.append(c[ok]); F.append(np.full(int(ok.sum()), t, np.int32))
    if not A: return None
    return np.concatenate(A), np.concatenate(C), np.concatenate(O), np.concatenate(F)


def scene_ids(frames, gap=30):
    """Samples that lie more than `gap` frames apart in time come from different scenes."""
    fr = np.unique(frames); sid = np.cumsum(np.r_[0, np.diff(fr) > gap]); return sid[np.searchsorted(fr, frames)]


GAMMA = 0.45              # phi is 0.45 ln(linear light) + const in the mid tones (that is what ln(v + 87) is for BT.709)


def lut_linear(lut, v):
    """Linear light for code value v (code-64), 1.0 at nominal white, as far as the curve's gauge says."""
    return np.exp((np.interp(v, LV, lut) - np.interp(876.0, LV, lut)) / GAMMA)


def stray_light(fs, lut, cov, nmin=300):
    """Light that reaches the pixels without passing the spot, as a fraction of white, from flat dark backgrounds.

    On dark surfaces the shadow is shallower than the template and curve predict: C2558 corrected without this came
    out 10-20 codes too bright on dark hair and jackets (a visible bright bar), in three separate scenes. A tone curve
    cannot be the cause, since the reference pairs pin it down just above those levels. What fits is a little light
    the spot does not block (scatter inside the sensor stack arrives from all directions; a fibre only shades the
    lens cone):  observed = k (true - S) + S.  Solved per sample, S comes out the same across brightness bands within
    a scene, around 0.2 % of white. One number for the clip, and only if two separate scenes agree it is there: a
    single scene can be anything (out-of-focus foreground read ten times higher on C2558).
    Returns (S or None, per-scene list)."""
    A, C, O, F = fs; dark = C < cov[0]
    if dark.sum() < 2 * nmin: return None, []
    k = np.exp(A[dark] / GAMMA); S = (lut_linear(lut, O[dark]) - k * lut_linear(lut, C[dark])) / (1 - k)
    sid = scene_ids(F[dark]); scenes = []
    for g in np.unique(sid):
        m = sid == g
        if m.sum() >= nmin: scenes.append(dict(frames=[int(F[dark][m].min()), int(F[dark][m].max())], samples=int(m.sum()), stray_pct_of_white=round(100 * float(np.median(S[m])), 3)))
    if len(scenes) < 2: return None, scenes
    return float(np.clip(np.median([sc['stray_pct_of_white'] for sc in scenes]) / 100, 0.0, 0.01)), scenes


def lut_with_stray(lut, S):
    """The same curve for the light that did pass the spot: phi of (linear - S). Below twice S it continues as a
    straight line, so values at black stay ordered and finite."""
    if not S or S <= 0: return lut
    L = lut_linear(lut, LV); out = np.interp(876.0, LV, lut) + GAMMA * np.log(np.maximum(L - S, 1e-9))
    i0 = int(np.searchsorted(L, 2 * S)); i0 = min(max(i0, 2), len(LV) - 3)
    slope = (out[i0 + 2] - out[i0]) / (LV[i0 + 2] - LV[i0]); out[:i0] = out[i0] + slope * (LV[:i0] - LV[i0])
    return np.maximum.accumulate(out + 1e-7 * np.arange(len(LV)))


# ----------------------------------------------------------------------------- faint spots, each located on its own
def spot_filters(T):
    """Matched filters for a faint spot's template at every whole-pixel offset within SPOT_R. The scene inside the small
    window is taken as a cubic surface plus anything that is constant along rows or along columns, and that is
    projected out of both picture and template. What the filter then answers to is a dark blob of this spot's shape
    and size. The row and column terms are there for the stripes of a mown pitch, a horizon, a wall edge: with the
    cubic alone a 6 % spot sitting in plain view on a pale stripe between two dark ones went unfound (C2558, last 5 s)."""
    ys, xs = np.nonzero(T < 0.15 * T.min()); pad = SPOT_R + 10
    y0, y1 = max(0, ys.min() - pad), min(T.shape[0], ys.max() + 1 + pad); x0, x1 = max(0, xs.min() - pad), min(T.shape[1], xs.max() + 1 + pad)
    h, w = y1 - y0, x1 - x0; yy, xx = np.mgrid[0:h, 0:w].astype(np.float64); yy = yy / h * 2 - 1; xx = xx / w * 2 - 1
    B = np.stack([xx * yy, xx * xx * yy, xx * yy * yy]).reshape(3, -1).T      # the other cubic terms are functions of x or of y alone
    rows = np.zeros((h * w, h)); rows[np.arange(h * w), np.repeat(np.arange(h), w)] = 1
    cols = np.zeros((h * w, w)); cols[np.arange(h * w), np.tile(np.arange(w), h)] = 1
    Q, R = np.linalg.qr(np.hstack([rows, cols[:, 1:], B])); Q = Q[:, np.abs(np.diag(R)) > 1e-8].astype(np.float32); offs = [(dx, dy) for dy in range(-SPOT_R, SPOT_R + 1) for dx in range(-SPOT_R, SPOT_R + 1)]
    M = np.empty((len(offs), h * w), np.float32); nrm = np.empty(len(offs), np.float32)
    for i, (dx, dy) in enumerate(offs):
        p = shift(T, dx, dy)[y0:y1, x0:x1].ravel(); p = p - Q @ (Q.T @ p); nrm[i] = np.linalg.norm(p); M[i] = p / max(nrm[i], 1e-9)
    return (y0, y1, x0, x1), Q, M, nrm


def spot_sightings(win, T, box, lut, clip, N):
    """Where a faint spot sits in each frame and how strongly it shows, found in the picture alone.
    Returns offsets (N,2), strength (N,) relative to the template, seen (N,), detail (dict).

    The spots do not move together: on C2558 a 6 % spot in a corner sat 8-10 px off for a second while the fibre moved
    2-3 px the other way, and no rotation, scaling or affine map tied the readings of five spots to each other. So
    nothing is borrowed from the deepest spot.

    One frame is not enough for a 3 % spot on grass: its matched-filter response is there but buried in the response to
    the grass. The spot stays put while the scenery travels, so the responses of neighbouring frames are added up
    (Gaussian in time, SPOT_T frames wide), each frame weighted by how quiet its window is: a frame of sky counts for
    a hundred frames of foliage. What cannot be found this way - a spot over foliage for seconds on end - cannot be
    seen by a viewer either."""
    (y0, y1, x0, x1), Q, M, nrm = spot_filters(T); S = 2 * SPOT_R + 1; h, w = y1 - y0, x1 - x0
    ay, ax = box[2] - win.y0 + y0, box[0] - win.x0 + x0
    sc = np.empty((N, S * S), np.float32); clipped = np.zeros(N, np.float32); noise = np.ones(N, np.float32)
    for a0 in range(0, N, 64):
        Yb = win.Y[a0:a0 + 64, ay:ay + h, ax:ax + w].astype(np.float32) - 64
        clipped[a0:a0 + 64] = (Yb >= clip - 4).reshape(len(Yb), -1).mean(1)
        ph = np.interp(Yb, LV, lut).astype(np.float32).reshape(len(Yb), -1); r = ph - (ph @ Q) @ Q.T
        # scene detail that is not the spot (a line on the pitch, a twig) is held to 3 sigma around a first fit
        s0 = r @ M.T; j = s0.argmax(1); fit = np.maximum(s0[np.arange(len(r)), j], 0)[:, None] * M[j]; res = r - fit
        sg = 1.4826 * np.median(np.abs(res - np.median(res, 1, keepdims=True)), 1, keepdims=True) + 1e-6
        sc[a0:a0 + 64] = (fit + np.clip(res, -3 * sg, 3 * sg)) @ M.T; noise[a0:a0 + 64] = sg[:, 0]
    from scipy.ndimage import gaussian_filter1d
    wq = 1.0 / np.maximum(noise, 0.25 * float(np.median(noise))) ** 2 * (clipped < 0.25)      # no single frame gets more than 16x the typical say
    den = gaussian_filter1d(wq.astype(np.float64), SPOT_T, mode='nearest') + 1e-12
    G = (gaussian_filter1d(sc.astype(np.float64) * wq[:, None], SPOT_T, axis=0, mode='nearest') / den[:, None]).reshape(N, S, S)
    oy, ox = np.mgrid[-SPOT_R:SPOT_R + 1, -SPOT_R:SPOT_R + 1]
    pos = np.zeros((N, 2)); strength = np.zeros(N); z = np.zeros(N); seen = np.zeros(N, bool); weak = np.zeros(N, bool)
    for t in range(N):
        g = G[t]; jy, jx = np.unravel_index(int(g.argmax()), g.shape); dx, dy = float(jx - SPOT_R), float(jy - SPOT_R)
        far = np.hypot(ox - dx, oy - dy) >= 12; bg = g[far]; med = float(np.median(bg))
        z[t] = (g[jy, jx] - med) / (1.4826 * float(np.median(np.abs(bg - med))) + 1e-9)
        edge = jx in (0, S - 1) or jy in (0, S - 1)
        if not edge:
            cx = g[jy, jx - 1] - 2 * g[jy, jx] + g[jy, jx + 1]; cy = g[jy - 1, jx] - 2 * g[jy, jx] + g[jy + 1, jx]
            if cx < 0: dx += float(np.clip(0.5 * (g[jy, jx - 1] - g[jy, jx + 1]) / cx, -0.5, 0.5))
            if cy < 0: dy += float(np.clip(0.5 * (g[jy - 1, jx] - g[jy + 1, jx]) / cy, -0.5, 0.5))
        pos[t] = dx, dy; strength[t] = g[jy, jx] / nrm[jy * S + jx]
        seen[t] = (not edge) and z[t] > SPOT_Z and 0.25 < strength[t] < 2.5
        weak[t] = (not edge) and z[t] > SPOT_Z_LOW and 0.25 < strength[t] < 2.5
    # A sighting carries its neighbours: next to a frame where the spot stands 7 sigma clear, a weaker peak at the same
    # place is the same spot. Without this the path was interpolated straight across gaps in which the spot moved (C2556:
    # 5 px up and back within 60 frames, between two sightings 100 frames apart; the correction sat 3 px off).
    sure = int(seen.sum())
    for order in (range(N), range(N - 1, -1, -1)) * 2:
        last = None
        for t in order:
            if seen[t]: last = t
            elif last is not None and abs(t - last) <= 6 and weak[t] and math.hypot(pos[t, 0] - pos[last, 0], pos[t, 1] - pos[last, 1]) <= 1.0 + 0.3 * abs(t - last):
                seen[t] = True; last = t
    return pos, strength, seen, dict(z=z, clipped=clipped, noise=noise, sure=sure)


def template_agreement(A, B, r=6):
    """Best normalised correlation of two templates of the same box over shifts of +-r px."""
    A = np.minimum(A, 0).astype(np.float64); B = np.minimum(B, 0).astype(np.float64); na = math.sqrt(float((A * A).sum())); best = 0.0
    if na == 0 or not B.any(): return 0.0
    Bp = np.pad(B, r)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            b = Bp[dy:dy + A.shape[0], dx:dx + A.shape[1]]; nb = math.sqrt(float((b * b).sum()))
            if nb > 0: best = max(best, float((A * b).sum()) / (na * nb))
    return best


def relay(T, box_from, box_to):
    """A template laid into another box (both [x0, x1, y0, y1] in frame pixels)."""
    B = np.zeros((box_to[3] - box_to[2], box_to[1] - box_to[0]), np.float32)
    x0, x1, y0, y1 = max(box_to[0], box_from[0]), min(box_to[1], box_from[1]), max(box_to[2], box_from[2]), min(box_to[3], box_from[3])
    if x1 > x0 and y1 > y0: B[y0 - box_to[2]:y1 - box_to[2], x0 - box_to[0]:x1 - box_to[0]] = T[y0 - box_from[2]:y1 - box_from[2], x0 - box_from[0]:x1 - box_from[0]]
    return B


def prior_has_spot(pp, seed):
    return pp is not None and any(e[0] - 20 <= seed[0] <= e[1] + 20 and e[2] - 20 <= seed[1] <= e[3] + 20 for e in (ps['extent'] for ps in pp.get('spots', [])))


def prior_spot_template(pp, pdir, seed, ab, compact=True):
    """The template of a compact spot of the prior profile that sits where this seed does, laid into this spot's box.

    Dust stays where it is between the clips of one shoot. A short clip, or one with a person filling the frame, has too
    few references to measure a 3 % disc cleanly (C2555, 10 s of close-ups: of seven discs two came out as scenery and
    four ragged; the same dust on C2553, shot minutes earlier, gave seven clean discs). The shape can then be taken from
    the prior; where it sits and how strongly it shows is still measured in this clip, frame by frame."""
    for ps in pp.get('spots', []):
        e = ps['extent']
        if compact and (max(e[1] - e[0], e[3] - e[2]) > 70 or math.hypot((e[0] + e[1]) / 2 - seed[0], (e[2] + e[3]) / 2 - seed[1]) > 25): continue
        if not (e[0] - 20 <= seed[0] <= e[1] + 20 and e[2] - 20 <= seed[1] <= e[3] + 20): continue
        Tp = np.load(os.path.join(pdir, ps['template'])); pb = ps['box']; B = np.zeros((ab[3] - ab[2], ab[1] - ab[0]), np.float32)
        x0, x1, y0, y1 = max(ab[0], pb[0]), min(ab[1], pb[1]), max(ab[2], pb[2]), min(ab[3], pb[3])
        if x1 <= x0 or y1 <= y0: continue
        B[y0 - ab[2]:y1 - ab[2], x0 - ab[0]:x1 - ab[0]] = Tp[y0 - pb[2]:y1 - pb[2], x0 - pb[0]:x1 - pb[0]]
        if B.min() < -0.004: return B
    return None


def spot_path(pos, strength, seen, N):
    """Sightings -> per frame: offset x, y and the weight the template is applied with.

    A sighting that disagrees with those around it is dropped (a dark object of the spot's size passing through).
    Between sightings the offset and the strength are interpolated. The weight is the strength the spot actually shows
    (on sky near clipping a spot shows at a third of its mid-tone depth, and correcting it in full leaves a bright
    disc) times a fade: full for SPOT_FULL frames from the nearest sighting, gone by SPOT_GONE. Where the spot has not
    been seen for that long its position is a guess, and a misplaced correction is a second spot."""
    idx = np.nonzero(seen)[0]; good = np.zeros(N, bool)
    for i in idx:
        nb = idx[np.abs(idx - i) <= 12]
        if len(nb) >= 5 and np.hypot(*(pos[i] - np.median(pos[nb], 0))) <= 2.5: good[i] = True
    g = np.nonzero(good)[0]; out = np.zeros((N, 3))
    if not len(g): return out, good
    t = np.arange(N); blur = lambda v, sg: cv2.GaussianBlur(np.asarray(v, np.float64).reshape(1, -1), (0, 0), sg, borderType=cv2.BORDER_REPLICATE)[0]
    for ax in (0, 1): out[:, ax] = blur(np.interp(t, g, pos[g, ax]), 3)
    j = np.searchsorted(g, t); d = np.minimum(np.abs(t - g[np.clip(j - 1, 0, len(g) - 1)]), np.abs(t - g[np.clip(j, 0, len(g) - 1)]))
    fade = blur(np.clip((SPOT_GONE - d) / float(SPOT_GONE - SPOT_FULL), 0, 1), 4)
    # the strength is a slow thing (how the spot shows on this background): the median of the sightings around, and never
    # much above the template - held at 1.5 for a second it left a 6 % spot of C2556 8 codes too bright
    stm = np.array([np.median(strength[g][np.abs(g - i) <= 12]) for i in g])
    out[:, 2] = fade * np.clip(blur(np.interp(t, g, stm), 4), 0, SPOT_GAIN)
    return out, good


# ----------------------------------------------------------------------------- in-frame (TV) tracker, parallel
def _tv_init(prefix, tfile, regfile, lutfile, box, clip, inject=None):
    cv2.setNumThreads(1)
    T = np.load(tfile); reg = np.load(regfile); G['lut'] = np.load(lutfile); G['win'] = Win(prefix); G['clip'] = clip
    regd = cv2.dilate(reg.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
    ys, xs = np.nonzero(regd); wy0, wy1, wx0, wx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    wx0 -= wx0 % 2; wx1 += wx1 % 2
    G['sub'] = (box[0] + wx0, box[0] + wx1, box[2] + wy0, box[2] + wy1); G['inj'] = None
    if inject is not None:
        ox, oy, sfile = inject; x0, x1, y0, y1 = G['sub']; G['sub'] = (x0 + ox, x1 + ox, y0 + oy, y1 + oy)
        G['inj'] = (T, np.load(sfile), np.s_[wy0:wy1, wx0:wx1])
    rw = regd[wy0:wy1, wx0:wx1]; G['mx'] = rw[:, 1:] & rw[:, :-1]; G['my'] = rw[1:] & rw[:-1]
    G['AS'] = np.array([shift(T, dx, dy)[wy0:wy1, wx0:wx1] for dx in DXG for dy in DYG], np.float32)
    G['Amin'] = G['AS'].min(0)


def _tv_job(t):
    lut = G['lut']; rgb = yuv2rgb(*G['win'].yuv(t, G['sub']))
    if G['inj'] is not None:                     # self-test: cast the measured shadow onto clean picture at a known shift
        T, st, sl = G['inj']; rgb = np.interp(np.interp(rgb, LV, lut) + shift(T, *st[t])[sl][None], lut, LV).astype(np.float32)
    p = np.interp(rgb, LV, lut); out = np.empty(len(G['AS']), np.float32)
    # The corrected picture in phi is simply p - a, unless the clip clamp bites. It can only bite where even the
    # strongest correction on the grid lifts luma past the clip, so test that once per frame and skip the two table
    # lookups per trial shift otherwise (they were most of the calibration time).
    hot = (np.interp(p - G['Amin'][None], lut, LV) * WLUM).sum(0).max() > G['clip']
    pbar = p.mean(0)
    for i, a in enumerate(G['AS']):
        J = np.interp(clamp_luma(np.interp(p - a[None], lut, LV), rgb, G['clip']), LV, lut).mean(0) if hot else pbar - a
        gx = (J[:, 1:] - J[:, :-1])[G['mx']]; gy = (J[1:] - J[:-1])[G['my']]
        out[i] = np.sqrt(gx * gx + EPS * EPS).sum() + np.sqrt(gy * gy + EPS * EPS).sum()
    return out


def tv_costs(prefix, T, reg, lut, box, clip, work, N, procs, inject=None):
    """Roughness of the corrected picture for every frame and every trial shift: (N, len(DXG), len(DYG)).
    inject=(ox, oy, shifts): use the picture displaced by (ox, oy) with the shadow cast onto it at those shifts."""
    tf, rf, lf = (os.path.join(work, n) for n in ('tv_T.npy', 'tv_reg.npy', 'tv_lut.npy'))
    np.save(tf, T); np.save(rf, reg); np.save(lf, lut)
    if inject is not None:
        sf = os.path.join(work, 'tv_inject.npy'); np.save(sf, inject[2]); inject = (int(inject[0]), int(inject[1]), sf)
    with get_context('spawn').Pool(procs, initializer=_tv_init, initargs=(prefix, tf, rf, lf, tuple(int(b) for b in box), clip, inject)) as pool:
        return np.array(pool.map(_tv_job, range(N), chunksize=8)).reshape(N, len(DXG), len(DYG))


def tv_solve(Cs, T, sigma=TV_SIGMA):
    """Per-frame shift at the minimum of the costs, after smoothing them over time (sigma, frames).
    Returns (N,2) shifts, (N,2) 'measured' flags and the normalised cost rise at +-1 px."""
    N = len(Cs); Ca = gaussian_filter1d(Cs, sigma, axis=0, mode='nearest')
    gmx = float(np.abs(T[:, 1:] - T[:, :-1]).sum()); gmy = float(np.abs(T[1:] - T[:-1]).sum())
    tr = np.zeros((N, 2)); ok = np.zeros((N, 2), bool); spread = np.zeros((N, 2))
    sx, sy = int(round(1 / (DXG[1] - DXG[0]))), int(round(1 / (DYG[1] - DYG[0])))

    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp; return 0.0 if den <= 0 else float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5))
    for t in range(N):
        C = Ca[t]; i, j = np.unravel_index(np.argmin(C), C.shape)
        ex = i == 0 or i == C.shape[0] - 1; ey = j == 0 or j == C.shape[1] - 1
        tr[t, 0] = DXG[i] + (0 if ex else sub(C[i - 1, j], C[i, j], C[i + 1, j]) * (DXG[1] - DXG[0]))
        tr[t, 1] = DYG[j] + (0 if ey else sub(C[i, j - 1], C[i, j], C[i, j + 1]) * (DYG[1] - DYG[0]))
        spread[t, 0] = (min(C[max(i - sx, 0), j], C[min(i + sx, C.shape[0] - 1), j]) - C[i, j]) / max(gmx, 1e-6)
        spread[t, 1] = (min(C[i, max(j - sy, 0)], C[i, min(j + sy, C.shape[1] - 1)]) - C[i, j]) / max(gmy, 1e-6)
        ok[t, 0] = (not ex) and i - sx >= 0 and i + sx < C.shape[0] and spread[t, 0] >= TV_MIN_SPREAD
        ok[t, 1] = (not ey) and j - sy >= 0 and j + sy < C.shape[1] and spread[t, 1] >= TV_MIN_SPREAD
    return tr, ok, spread


def tv_track(prefix, T, reg, lut, box, clip, work, N, procs, sigma=TV_SIGMA):
    """Shift per frame minimising the roughness of the corrected image."""
    return tv_solve(tv_costs(prefix, T, reg, lut, box, clip, work, N, procs), T, sigma)


def track_selftest(prefix, T, reg, lut, box, clip, work, N, procs, rect, gmask, truth):
    """How well does the in-frame tracker follow this shadow on this footage, and with how much smoothing over time?

    Most frames of a handheld clip have no reference frame, so the drift there cannot be checked against anything
    measured. Instead the measured shadow is cast onto clean picture right next to the spot, at a known drift (truth:
    the estimated trajectory played backwards, so real dynamics but unrelated to what the scene does at that moment),
    and the tracker has to find it again. The smoothing that follows it best is the one the real track then uses:
    too little and scene texture pulls the minimum around, too much and the track lags a stabiliser that moves fast.
    Returns (statistics, chosen sigma)."""
    regd = cv2.dilate(reg.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool); ys, xs = np.nonzero(regd)
    x0, x1, y0, y1 = (int(v) for v in (box[0] + xs.min() - xs.min() % 2, box[0] + xs.max() + 2, box[2] + ys.min(), box[2] + ys.max() + 1))
    hh, ww = y1 - y0, x1 - x0; gm = cv2.dilate(gmask.astype(np.uint8), np.ones((21, 21), np.uint8))
    pick = None
    for ox, oy in ((0, hh + 12), (0, -hh - 12), (ww + 12 + (ww % 2), 0), (-ww - 12 - (ww % 2), 0)):
        if x0 + ox < rect[0] or x1 + ox > rect[1] or y0 + oy < rect[2] or y1 + oy > rect[3]: continue
        if gm[y0 + oy:y1 + oy, x0 + ox:x1 + ox].any(): continue
        pick = (int(ox), int(oy)); break
    if pick is None: return dict(done=False, reason='no clean area next to the spot inside its window'), TV_SIGMA
    Ci = tv_costs(prefix, T, reg, lut, box, clip, work, N, procs, inject=(pick[0], pick[1], truth))
    gx, gy = float(np.abs(np.diff(T, axis=1)).sum()), float(np.abs(np.diff(T, axis=0)).sum())     # which axis shows: along a fibre only its ends do
    best = None; by = {}
    for sg in TV_SIGMAS:
        tv, ok, _ = tv_solve(Ci, T, sg); est, measured = fuse_tracks(np.zeros((N, 2)), np.zeros(N, bool), tv, ok, N); err = est - truth
        rx, ry = float(np.sqrt((err[:, 0] ** 2).mean())), float(np.sqrt((err[:, 1] ** 2).mean()))
        by[str(sg)] = [round(rx, 2), round(ry, 2)]; score = float(np.hypot(gx * rx, gy * ry) / max(np.hypot(gx, gy), 1e-9))
        if best is None or score < best[0] - 1e-9: best = (score, sg, err, measured)
    _, sg, err, measured = best
    nseg = max(1, min(8, N // 60)); edges = np.linspace(0, N, nseg + 1).astype(int)
    segs = [dict(frames=[int(a), int(b)], rms_x=round(float(np.sqrt((err[a:b, 0] ** 2).mean())), 2), rms_y=round(float(np.sqrt((err[a:b, 1] ** 2).mean())), 2))
            for a, b in zip(edges[:-1], edges[1:])]
    return dict(done=True, offset=list(pick), sigma=sg, rms_xy_by_sigma=by, rms_x=by[str(sg)][0], rms_y=by[str(sg)][1],
                p95_x=round(float(np.percentile(np.abs(err[:, 0]), 95)), 2), p95_y=round(float(np.percentile(np.abs(err[:, 1]), 95)), 2),
                measured_x=int(measured[:, 0].sum()), measured_y=int(measured[:, 1].sum()), segments=segs), sg


def fuse_tracks(Sp, relp, tv, tvok, N):
    """Per axis: average the estimators that measured the shift on a frame; hold/interpolate where nothing did."""
    out = np.zeros((N, 2)); measured = np.zeros((N, 2), bool); full = np.arange(N)
    for ax in range(2):
        wp = gaussian_filter1d(relp.astype(float), 5, mode='nearest'); wt = gaussian_filter1d(tvok[:, ax].astype(float), 5, mode='nearest')
        tvv = median_filter(tv[:, ax], 9, mode='nearest')
        w = wp + wt; have = w > 0.3; measured[:, ax] = have
        if have.sum() < 5: continue                       # axis never measured: keep 0 (unknown)
        v = (wp * Sp[:, ax] + wt * tvv) / np.maximum(w, 1e-9)
        out[:, ax] = gaussian_filter1d(np.interp(full, full[have], v[have]), 3, mode='nearest')
    return out, measured


# ----------------------------------------------------------------------------- calibrate
def seed_mask(shape, x, y, r):
    m = np.zeros(shape, np.uint8); cv2.circle(m, (int(x), int(y)), int(r), 1, -1); return m.astype(bool)


def window_for(mask_abs, W, H):
    ys, xs = np.nonzero(mask_abs)
    return even_rect(xs.min() - PADW, xs.max() + 1 + PADW, ys.min() - PADW, ys.max() + 1 + PADW, W, H)


class SkipSpot(Exception):
    """This seed cannot be calibrated; the others can go on without it."""


def cmd_calibrate(a):
    t0 = time.time(); info = probe(a.video); problems = check_source(info, a.force)
    W, H = info['width'], info['height']; os.makedirs(a.work, exist_ok=True); os.makedirs(a.profile, exist_ok=True)
    seeds = [tuple(float(v) for v in s.split(',')) for s in a.spot]
    N = info['nb_frames'] or sum(1 for _ in frames(a.video, W, H))
    masks = [seed_mask((H, W), *s) for s in seeds]
    report = dict(source=os.path.basename(a.video), frames=N, untested_source_properties=problems, spots=[], dropped=[], curve=None, track=None, warnings=[])
    pp = json.load(open(os.path.join(a.prior, 'profile.json'))) if a.prior else None
    state = os.path.join(a.work, 'stageB.npz')
    if a.resume and os.path.exists(state):
        # reference pairs are the expensive part and do not depend on the response curve: reuse them
        st_ = np.load(state); masks = list(st_['masks']); rects = [tuple(int(v) for v in r) for r in st_['rects']]
        cum = st_['cum']; clip = float(st_['clip']); N = int(st_['N'])
        if 'seeds' in st_.files:
            seeds = [tuple(float(v) for v in r) for r in st_['seeds']]; report['dropped'] = json.loads(str(st_['dropped']))
        prefixes = [os.path.join(a.work, f'win{k}') for k in range(len(seeds))]
        PP = [dict(np.load(os.path.join(a.work, f'pairs{k}.npz'))) for k in range(len(seeds))]
        log(f'resumed: {[int(len(good_pairs(P))) for P in PP]} good pairs per spot from {a.work}')
        if not all(os.path.exists(p + '_Y.npy') for p in prefixes):
            log('the frame windows were cleaned up after the last run: decoding them again'); extract(a.video, info, rects, prefixes, N)
    else:
        # ---- stage A: find each shadow's true extent (it may be much larger than the seed, e.g. a fibre)
        cum = None; clip = None
        allmask = lambda: np.any([m for m in masks if m is not None], axis=0)
        def stage_a(k):
            nonlocal cum, clip, N
            # What each pass measures is kept: a later pass has a larger mask, so fewer references reach it, and what it
            # cannot see again is not thereby gone (C2555 lost its fibre on the second pass) nor shadow (C2556 turned
            # the whole 356x180 grown rectangle into "shadow").
            est = np.full((H, W), np.nan, np.float32); deep = False; prev = None
            for grow in range(5):
                rect = window_for(masks[k], W, H); prefix = os.path.join(a.work, f'win{k}')
                cum, ymax, n = extract(a.video, info, [rect], [prefix], N); N = n; clip = float(ymax - 64)
                mw = masks[k][rect[2]:rect[3], rect[0]:rect[1]]
                gmask = allmask()
                P = collect_pairs(a.video, info, prefix, rect, mw, gmask, cum, a.work, f's{k}c', 600, 1, True, a.procs, clip)
                if P is None or len(good_pairs(P, 14)) < 20:
                    P = collect_pairs(a.video, info, prefix, rect, mw, gmask, cum, a.work, f's{k}c', 600, 4, False, a.procs, clip)
                if (P is None or len(good_pairs(P, 14)) < 20) and prev is not None:
                    log(f'spot {k} pass {grow}: no references for the larger window; the extent of the pass before stands')
                    masks[k] = cv2.dilate(prev.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(bool); return
                if P is None or len(good_pairs(P, 14)) < 20:
                    raise SkipSpot('too few reference frames aligned well enough to measure the shadow '
                                   f'({0 if P is None else int(len(good_pairs(P, 14)))} good of {0 if P is None else int(P["tried"])} tried); see troubleshooting.md')
                idx = good_pairs(P, 14); D = dphi_maps(P, idx, lut_default(), 60, clip - 6)
                T0, cnt = template_median(D, P['meta'][idx, 0].astype(int), np.zeros((N, 2)), mincnt=6)
                sm = cv2.GaussianBlur(np.nan_to_num(T0).astype(np.float32), (0, 0), 2.0)
                bx0, bx1, by0, by1 = P['box']; seedb = mw[by0:by1, bx0:bx1]
                sl = (slice(rect[2] + by0, rect[2] + by1), slice(rect[0] + bx0, rect[0] + bx1))
                e_ = est[sl]; e_[cnt >= 6] = sm[cnt >= 6]; have = np.isfinite(e_); sm = np.where(have, e_, 0.0).astype(np.float32)
                seed0 = seed_mask((H, W), *seeds[k])[sl]
                thr = max(0.006, 0.05 * abs(float(sm[seedb].min())))
                # Where no reference has reached yet (the middle of a long shadow needs the scene to travel half its length),
                # the shadow is unknown, not absent: inside the circle the operator drew such pixels stay part of it, so
                # a measured end is never cut off from the rest. Outside that circle, unmeasured means not claimed.
                unknown = ~have & seed0
                deep = deep or float(sm[seedb & have].min(initial=0.0)) < GROW_DEPTH
                # A faint spot gets none of this: on a short clip its few references leave scene residue all around it,
                # and "unknown counts as shadow" plus "grow where it touches the box" walked two 5 % round spots of C2555
                # 60-100 px off their seeds onto dark scenery (a "shadow" of 29 %).
                if not deep: unknown[:] = False
                nlab, lab, st, cen = cv2.connectedComponentsWithStats(((sm < -thr) | unknown).astype(np.uint8))
                if float(sm[seedb & have].min(initial=0.0)) > -thr or nlab < 2 or not (lab[seedb] > 0).any():
                    raise SkipSpot(f'no attenuation found at the seed position (deepest reading {100 * (1 - math.exp(min(0.0, float(sm[seedb].min())))):.1f} %): not a spot, or too faint to measure')
                j = 1 + int(np.argmax(np.bincount(lab[seedb & (sm < -thr)], minlength=nlab)[1:])); shape = lab == j
                if not deep:
                    shape &= cv2.dilate(seed0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))).astype(bool)
                if (shape & seed0).sum() < 0.2 * min(int(seed0.sum()), int(shape.sum())) or not shape.any():
                    raise SkipSpot('the shadow found does not sit on the seed: scene structure, or the seed is off the spot')
                ys, xs = np.nonzero(shape); hb, wb = shape.shape
                touch = dict(left=xs.min() <= 5 and bx0 + rect[0] > 0, right=xs.max() >= wb - 6 and bx1 + rect[0] < W,
                             top=ys.min() <= 5 and by0 + rect[2] > 0, bottom=ys.max() >= hb - 6 and by1 + rect[2] < H)
                shape_abs = np.zeros((H, W), bool); shape_abs[rect[2] + by0:rect[2] + by1, rect[0] + bx0:rect[0] + bx1] = shape
                if unknown.any(): log(f'spot {k} pass {grow}: {int(unknown.sum())} px inside the seed circle have no reference yet')
                # a side can only keep growing while the pixels at that edge were actually measured this pass or before
                edge = dict(left=have[:, :6], right=have[:, -6:], top=have[:6], bottom=have[-6:])
                touch = {s_: bool(v and (edge[s_] & (shape[:, :6] if s_ == 'left' else shape[:, -6:] if s_ == 'right' else shape[:6] if s_ == 'top' else shape[-6:])).any()) for s_, v in touch.items()}
                log(f'spot {k} pass {grow}: extent x {rect[0]+bx0+xs.min()}-{rect[0]+bx0+xs.max()} y {rect[2]+by0+ys.min()}-{rect[2]+by0+ys.max()} '
                    f'first reading {100 * (1 - math.exp(float(sm[shape].min()))):.1f} % of the light blocked, touching={[s for s, v in touch.items() if v]}')
                if not deep or not any(touch.values()):
                    masks[k] = cv2.dilate(shape_abs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(bool); return
                prev = shape_abs
                ys, xs = np.nonzero(shape_abs | masks[k]); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                if touch['left']: x0 -= 120
                if touch['right']: x1 += 120
                if touch['top']: y0 -= 60
                if touch['bottom']: y1 += 60
                if x1 - x0 > 520 or y1 - y0 > 300:
                    raise SkipSpot('shadow keeps growing past the size limit: probably scene structure, inspect detect_map.png')
                g = np.zeros((H, W), bool); g[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True; masks[k] = g
            raise SkipSpot('extent did not converge')

        def drop(keep):
            # A seed that cannot be measured is left out and reported; it does not stop the others. Spots are numbered
            # by what remains, and that number names their files.
            nonlocal seeds, masks
            seeds = [seeds[k] for k in keep]; masks = [masks[k] for k in keep]
            if not seeds:
                sys.exit(json.dumps(dict(error='no spot could be calibrated', dropped=report['dropped']), ensure_ascii=False))
        for k in range(len(seeds)):
            given = seeds[k]
            while True:
                try: stage_a(k); break
                except SkipSpot as e:
                    x_, y_, r_ = seeds[k]
                    if 'too few reference frames' in str(e) and r_ > 24:
                        # A big circle makes a big window, and a big window rarely aligns onto another frame of a
                        # hand-held shot. The darkest part of the shadow is enough to start from: it grows from there.
                        # (C2557: the fibre seeded with r=100 found 0 good references of 200; with r=30 it calibrates.)
                        seeds[k] = (x_, y_, max(12.0, r_ / 2)); masks[k] = seed_mask((H, W), *seeds[k])
                        log(f'seed {given}: no reference frames with this circle, retrying with radius {seeds[k][2]:.0f}'); continue
                    masks[k] = None; report['dropped'].append(dict(spot=list(given), reason=str(e))); log(f'seed {given} dropped: {e}'); break
        drop([k for k in range(len(seeds)) if masks[k] is not None])
        # ---- stage B: final windows (one decode for all spots) and full pair sets
        rects = [window_for(m, W, H) for m in masks]; prefixes = [os.path.join(a.work, f'win{k}') for k in range(len(seeds))]
        cum, ymax, N = extract(a.video, info, rects, prefixes, N); clip = float(ymax - 64); np.save(os.path.join(a.work, 'cum.npy'), cum)
        PP = []
        for k in range(len(seeds)):
            mw = masks[k][rects[k][2]:rects[k][3], rects[k][0]:rects[k][1]]
            P = collect_pairs(a.video, info, prefixes[k], rects[k], mw, np.any(masks, axis=0), cum, a.work, f's{k}', a.max_pairs, 4, False, a.procs, clip)
            if P is None or len(good_pairs(P)) < (8 if prior_has_spot(pp, seeds[k]) else 40):
                report['dropped'].append(dict(spot=list(seeds[k]), reason=f'too few usable reference pairs ({0 if P is None else int(len(good_pairs(P)))})'))
                log(f'seed {seeds[k]} dropped: too few usable reference pairs'); PP.append(None); continue
            PP.append(P); log(f'spot {k}: {len(good_pairs(P))} good pairs of {int(P["tried"])} tried  ({time.time()-t0:.0f}s)')
        keep = [k for k in range(len(seeds)) if PP[k] is not None]
        for new, old in enumerate(keep):
            if new != old:
                for suf in ('.json', '_Y.npy', '_U.npy', '_V.npy'): os.replace(prefixes[old] + suf, os.path.join(a.work, f'win{new}') + suf)
        drop(keep); rects = [rects[k] for k in keep]; PP = [PP[k] for k in keep]; prefixes = [os.path.join(a.work, f'win{k}') for k in range(len(seeds))]
        for k, P in enumerate(PP): np.savez(os.path.join(a.work, f'pairs{k}.npz'), **P)
        drop_windows(a.work, len(seeds))    # the windows of seeds that were left out
        np.savez(state, masks=np.array(masks), rects=np.array(rects), cum=cum, clip=clip, N=N, seeds=np.array(seeds), dropped=json.dumps(report['dropped'], ensure_ascii=False))
    # ---- stage C: joint estimation on the deepest spot: template <-> drift <-> response curve
    def state(k):
        P = PP[k]; idx = good_pairs(P); return P, idx, P['meta'][idx, 0].astype(int)
    for d_ in report['dropped']:
        report['warnings'].append(f"seed at {d_['spot'][0]:.0f},{d_['spot'][1]:.0f} left out: {d_['reason']}")
    prior = None
    if a.prior:
        prior = np.load(os.path.join(a.prior, 'lut.npy'))
        if abs(pp['clip'] - clip) > 2:
            report['warnings'].append(f"prior profile clips at {pp['clip'] + 64:.0f}, this clip at {clip + 64:.0f}: the prior curve may not belong to this picture profile")
    lut = prior.copy() if prior is not None else lut_default(); S = np.zeros((N, 2)); rel = np.zeros(N, bool)
    depth0 = []
    for k in range(len(seeds)):
        P, idx, tt = state(k); T, _ = template_median(dphi_maps(P, idx, lut, *ANCHOR), tt, S, mincnt=8)
        depth0.append(float(np.nanmin(cv2.GaussianBlur(np.nan_to_num(T).astype(np.float32), (0, 0), 1.5))) if T is not None else 0.0)
    prim = int(np.argmin(depth0)); P, idx, tt = state(prim); bx0, bx1, by0, by1 = P['box']
    seedb = masks[prim][rects[prim][2]:rects[prim][3], rects[prim][0]:rects[prim][1]][by0:by1, bx0:bx1]
    curve = dict(fitted=False, coverage=None, reason=None, prior=os.path.abspath(a.prior) if a.prior else None)
    # How much this clip can decide depends on how many references it has. A free-form template has thousands of
    # unknowns and the curve a dozen more: with a few dozen pairs (10 s of close-ups) the result fits those pairs and
    # nothing else - C2556 (25 pairs) came out 275x150 px of scenery around the fibre, C2555 (84 pairs) with the curve
    # 0.23 off the prior. The shadow of the same dust keeps its shape through a shoot (C2553 and C2558, measured
    # independently: correlation 0.9995), but not its depth: close focus made it 10 % deeper on C2555. So below 150
    # pairs the shape and the curve are the prior's, and the one number the pairs are asked for is the depth.
    Bp = prior_spot_template(pp, a.prior, seeds[prim], [int(rects[prim][0] + bx0), int(rects[prim][0] + bx1), int(rects[prim][2] + by0), int(rects[prim][2] + by1)], compact=False) if pp is not None else None
    nref = len(set(tt.tolist())); prim_shape = None
    if Bp is not None and (len(idx) < 150 or nref < 60):
        D = dphi_maps(P, idx, lut, 60, clip - 4); g = 1.0; npx = 0; moved = None
        # The shadow does not sit at the same pixels in every clip (C2555: 2 px right and 3 px up of C2553, C2556 3 px
        # down - a tenth of the fibre's height). The prior's shape is first laid where this clip's references show it.
        T0, _ = template_median(D, tt, np.zeros((N, 2)), None, mincnt=3)
        if T0 is not None:
            fin = np.isfinite(T0); T0z = np.nan_to_num(T0); lvl = 0.1 * float(Bp.min()); best = (0.9, 0, 0)
            for dy_ in range(-8, 9):
                for dx_ in range(-8, 9):
                    Bs = shift(Bp, dx_, dy_); m_ = fin & ((Bs < lvl) | (T0z < lvl))
                    if m_.sum() < 200: continue
                    c_ = float((T0z[m_] * Bs[m_]).sum() / math.sqrt(float((T0z[m_] ** 2).sum()) * float((Bs[m_] ** 2).sum()) + 1e-12))
                    if c_ > best[0]: best = (c_, dx_, dy_)
            if best[0] > 0.9: moved = [best[1], best[2], round(best[0], 3)]; Bp = shift(Bp, best[1], best[2]).astype(np.float32)
        Tc = Bp; reg = cv2.dilate((Bp < 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        def depth_scale(S_, D_):
            Tm_, _c = template_median(D_, tt, S_, None, mincnt=4)
            if Tm_ is None: return 1.0, 0
            dm = (Bp < 0.3 * float(Bp.min())) & np.isfinite(Tm_)
            return (float(np.clip(float((Tm_[dm] * Bp[dm]).sum() / (Bp[dm] ** 2).sum()), 0.7, 1.4)), int(dm.sum())) if dm.sum() >= 150 else (1.0, int(dm.sum()))
        for it in range(2):
            S, rel = dense_track(pair_track(D, tt, Tc, reg, N, S), N)
            g, npx = depth_scale(S, D); Tc = (g * Bp).astype(np.float32)
        src = os.path.basename(os.path.normpath(a.prior)); prim_shape = dict(source=src, depth_scale=round(g, 3), pairs=int(len(idx)), frames_with_reference=nref, depth_fitted=npx >= 150, moved_px=moved[:2] if moved else None)
        if len(idx) < 60: curve['reason'] = f'only {len(idx)} reference pairs on {nref} frames: the prior curve is used as given'
        log(f'deepest spot: prior shape, moved {moved}, depth scale {g:.3f} from {npx} px, {len(idx)} pairs on {nref} frames')
    # with a prior shape and at least 60 pairs the curve is still fitted to this clip (the prior's left C2555 7 % short
    # at levels 200-400 and 3 % over at 600-800); the depth takes the place of the template in the alternation
    for rnd in range(3 if prim_shape is None or len(idx) >= 60 else 0):
        D = dphi_maps(P, idx, lut, *ANCHOR)
        for it in range(2):
            if prim_shape is None:
                Tm, cnt = template_median(D, tt, S, rel if rel.any() else None)
                if Tm is None: Tm, cnt = template_median(D, tt, np.zeros((N, 2)))
                Tc, reg = clean_template(Tm, seedb)
            else:
                g_, n_ = depth_scale(S, D)
                if n_ >= 150: g = g_; npx = n_
                Tc = (g * Bp).astype(np.float32); Tm = Tc.copy()
            S, rel = dense_track(pair_track(D, tt, Tc, reg, N, S), N)
        anchored = ~np.isnan(Tm)
        if depth0[prim] > -0.08:
            curve['reason'] = f'deepest spot only {depth0[prim]:.3f}: too shallow to measure the response curve; ' + ('prior curve used as given' if a.prior else 'BT.709-like default used'); break
        smp = phi_samples(P, idx, tt, np.nan_to_num(Tm).astype(np.float32) * (reg | True), S, anchored & reg, lut)
        if smp is None: curve['reason'] = 'no samples'; break
        new, cov, diag = fit_phi(*smp, clip, prior)
        if new is None: curve['reason'] = diag['error'] + ('; prior curve used as given' if a.prior else ''); break
        dl = float(np.abs(new - lut)[(LV > 130) & (LV < clip)].max()); lut = new
        curve = dict(fitted=True, coverage=[round(cov[0]), round(cov[1])], reason=None, **diag, last_change=round(dl, 4),
                     prior=os.path.abspath(a.prior) if a.prior else None)
        log(f'round {rnd}: template min {np.nanmin(Tm):.4f}, anchored px {int((anchored&reg).sum())}/{int(reg.sum())}, curve change {dl:.4f}')
    # ---- stage D: full-level templates for every spot, drift from pairs (primary), then in-frame tracker
    Dfull = dphi_maps(P, idx, lut, 60, clip - 4)
    for it in range(2):
        if prim_shape is None:
            Tm, cnt = template_median(Dfull, tt, S, rel if rel.any() else None)
            Tc, reg = clean_template(Tm, seedb)
        ptr = pair_track(Dfull, tt, Tc, reg, N, S); S, rel = dense_track(ptr, N)
    np.save(os.path.join(a.work, 'pair_track.npy'), ptr)
    box_abs = [int(rects[prim][0] + bx0), int(rects[prim][0] + bx1), int(rects[prim][2] + by0), int(rects[prim][2] + by1)]
    Cs = tv_costs(prefixes[prim], Tc, reg, lut, box_abs, clip, a.work, N, a.procs); sigma = TV_SIGMA; st = None
    if not a.no_selftest:
        tv0, ok0, _ = tv_solve(Cs, Tc, TV_SIGMAS[1])              # lightly smoothed: keeps the fast part of the real drift in the test trajectory
        truth = fuse_tracks(S, rel, tv0, ok0, N)[0][::-1].copy()
        st, sigma = track_selftest(prefixes[prim], Tc, reg, lut, box_abs, clip, a.work, N, a.procs, rects[prim], np.any(masks, axis=0), truth)
        log(f'drift self-test: {st}')
    tv, tvok, spread = tv_solve(Cs, Tc, sigma)
    np.savez(os.path.join(a.work, 'tv_track.npz'), tv=tv, ok=tvok, spread=spread)
    track, measured = fuse_tracks(S, rel, tv, tvok, N)
    if prim_shape is not None:
        # with the final drift the pairs register better than with the pair-only track: read the depth once more
        g2, npx2 = depth_scale(track, Dfull)
        if npx2 >= 150:
            Tc = (g2 * Bp).astype(np.float32); prim_shape.update(depth_scale=round(g2, 3), depth_fitted=True)
        log(f'deepest spot: depth scale with the final drift {g2:.3f} from {npx2} px')
        report['warnings'].append(f"deepest spot: only {len(idx)} reference pairs on this clip, so its shape is taken from the prior profile ({prim_shape['source']})"
                                  + ('' if curve['fitted'] else ' and so is the response curve')
                                  + ("; its depth is fitted here" if prim_shape['depth_fitted'] else "; its depth could not be fitted either and is the prior's: check the review sheets")
                                  + ('' if prim_shape['moved_px'] else '; it could not be registered to this clip from the references, the drift tracker has to find it'))
    both = rel & tvok[:, 1]
    report['track'] = dict(primary_spot=prim, frames_pair_measured=int(rel.sum()),
                           frames_measured_x=int(measured[:, 0].sum()), frames_measured_y=int(measured[:, 1].sum()),
                           range_x=[round(float(track[:, 0].min()), 2), round(float(track[:, 0].max()), 2)],
                           range_y=[round(float(track[:, 1].min()), 2), round(float(track[:, 1].max()), 2)],
                           pair_vs_inframe_y_std=round(float(np.std((S[:, 1] - tv[:, 1])[both])), 3) if both.sum() > 10 else None,
                           pair_vs_inframe_x_std=round(float(np.std((S[:, 0] - tv[:, 0])[rel & tvok[:, 0]])), 3) if (rel & tvok[:, 0]).sum() > 10 else None,
                           smoothing_frames=sigma, selftest=st)
    if st is not None and st['done']:
        gx_, gy_ = float(np.abs(np.diff(Tc, axis=1)).sum()), float(np.abs(np.diff(Tc, axis=0)).sum())
        for nm, g in (('x', gx_), ('y', gy_)):
            bad = [sg for sg in st['segments'] if sg['rms_' + nm] > 0.5]
            if g > 0.25 * max(gx_, gy_) and bad:
                report['warnings'].append(f"drift self-test: the tracker misses a synthetic shadow by more than 0.5 px along {nm} on frames "
                                          + ', '.join(f"{sg['frames'][0]}-{sg['frames'][1]} ({sg['rms_' + nm]} px)" for sg in bad) + ': check those frames at full speed')
    elif st is not None:
        report['warnings'].append('drift self-test not possible: ' + st['reason'])
    lim = float(min(DXG.max(), DYG.max()))
    if np.abs(track).max() >= lim - 0.5:
        report['warnings'].append(f'drift of the primary spot reaches {np.abs(track).max():.1f} px, the edge of the +-{lim:.0f} px search range: where it really went further the correction is misplaced; check those frames at full speed')
    for ax, nm in ((0, 'x'), (1, 'y')):
        if measured[:, ax].sum() < 0.6 * N:
            report['warnings'].append(f'drift along {nm} was measured on only {int(measured[:,ax].sum())}/{N} frames; held/interpolated elsewhere')
    curve['stray'] = None
    if not a.no_flat and depth0[prim] <= -0.08:
        fs = flat_samples(prefixes[prim], box_abs, Tc, track, clip, N)
        S0, scenes = stray_light(fs, lut, curve['coverage'] or [130, clip]) if fs is not None else (None, [])
        source = 'this clip' if S0 is not None else None
        if S0 is None:
            # no flat dark scenes to read it from: the reference pairs themselves say how dark surfaces come out
            # (C2555, jackets under the fibre for ten seconds: +6 codes at levels 60-100 with the prior's toe as given)
            sp = phi_samples(P, idx, tt, Tc, track, reg, lut, thr=0.3 * float(Tc.min()))
            if sp is not None:
                A_, C_, O_ = sp; dk = (C_ < (curve['coverage'] or [130, clip])[0]) & (C_ > 0) & (O_ > 0)
                if dk.sum() >= 3000:
                    k_ = np.exp(A_[dk] / GAMMA); Sv = (lut_linear(lut, O_[dk]) - k_ * lut_linear(lut, C_[dk])) / (1 - k_)
                    S0 = float(np.clip(np.median(Sv), 0.0, 0.01)); source = 'reference pairs of this clip'
                    scenes = [dict(samples=int(dk.sum()), stray_pct_of_white=round(100 * float(np.median(Sv)), 3))]
        if a.stray is not None: S0 = a.stray / 100; source = 'given on the command line'
        inherited = bool(a.prior and (pp['curve'].get('stray') or {}).get('pct_of_white'))
        curve['stray'] = dict(pct_of_white=round(100 * S0, 3) if S0 is not None else None, source=source, scenes=scenes,
                              note='on top of what the prior curve already carries' if inherited else None)
        if S0:
            # the toe takes the stray-light shape; where the reference pairs reach, they decide again (applied
            # everywhere it made the deepest mid-tone pixels of C2558 8-17 codes too dark)
            lut_s = lut_with_stray(lut, S0); new = fit_phi(*smp, clip, lut_s)[0] if curve['fitted'] else None
            lut = new if new is not None else lut_s
        elif not inherited: report['warnings'].append('light bypassing the spot could not be measured (needs dark flat background under the spot in two separate scenes): '
                                        'dark surfaces may come out too bright where the spot was; check them in the review sheets')
        log(f"stray light: {curve['stray']}")
    spots = []; paths = {}
    for k in range(len(seeds)):
        Pk, idxk, ttk = state(k); kb = Pk['box']
        sb = masks[k][rects[k][2]:rects[k][3], rects[k][0]:rects[k][1]][kb[2]:kb[3], kb[0]:kb[1]]
        ab = [int(rects[k][0] + kb[0]), int(rects[k][0] + kb[1]), int(rects[k][2] + kb[2]), int(rects[k][2] + kb[3])]
        Dk = dphi_maps(Pk, idxk, lut, 60, clip - 4); own = None
        if k == prim and prim_shape is not None:
            Tck, regk = Tc, reg
        elif k == prim:
            Tk, cntk = template_median(Dk, ttk, track); Tck, regk = clean_template(Tk, sb)
        else:
            # Its own path, found in the picture; its template is then re-measured along that path, on the frames where
            # the path is known, and the search repeated with the sharper template.
            trk = np.zeros((N, 2)); relk = None; path = None; ngood = 0; shape_from = None; best = None; Tck = regk = None
            for it in range(3):
                Tk, cntk = template_median(Dk, ttk, trk, relk)
                if Tk is None: Tk, cntk = template_median(Dk, ttk, trk, mincnt=8)
                if Tk is None: Tk, cntk = template_median(Dk, ttk, np.zeros((N, 2)), mincnt=6)
                if Tk is not None: Tk = np.where(cv2.dilate(sb.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, Tk, 0.0)   # scene residue next to a faint spot is not part of it
                Tc_, reg_ = clean_template(Tk, sb) if Tk is not None else (None, None)
                if Tc_ is None: break
                if best is None: Tck, regk = Tc_, reg_
                pos, stg, seen, det = spot_sightings(Win(prefixes[k]), Tc_, ab, lut, clip, N); path_, good = spot_path(pos, stg, seen, N)
                log(f"spot {k} search {it}: template min {float(Tc_.min()):.3f}, z median {float(np.median(det['z'])):.1f} / p90 {float(np.percentile(det['z'], 90)):.1f}, "
                    f"seen on {int(seen.sum())} frames ({det['sure']} above {SPOT_Z:.0f} sigma), {int(good.sum())} of them consistent; strength median {float(np.median(stg[seen])) if seen.any() else float('nan'):.2f}")
                # Re-measuring the template along the path usually sharpens it; when it finds the spot on fewer frames
                # than before it did not (C2555: 38 frames, then 16), and the earlier template and path stand.
                if good.sum() < SPOT_MIN or (best is not None and good.sum() <= best[3].sum()): break
                best = (Tc_, reg_, path_, good); Tck, regk, path, ngood = Tc_, reg_, path_, int(good.sum())
                trk = path[:, :2].copy(); relk = np.zeros(N, bool); relk[np.nonzero(good)[0]] = True; relk = cv2.dilate(relk.astype(np.uint8).reshape(1, -1), np.ones((1, 2 * SPOT_FULL + 1), np.uint8))[0].astype(bool)
            if best is not None: good = best[3]
            B = prior_spot_template(pp, a.prior, seeds[k], ab) if pp is not None else None
            if B is not None:
                # The prior's disc is tried when this clip's own measurement finds nothing, or disagrees with it and
                # finds less. A good own template is kept: it carries this clip's aperture.
                agree = template_agreement(Tck, B) if Tck is not None else 0.0
                posb, stgb, seenb, detb = spot_sightings(Win(prefixes[k]), B, ab, lut, clip, N); pathb, goodb = spot_path(posb, stgb, seenb, N)
                log(f"spot {k}: prior template agrees {agree:.2f} with this clip's; with the prior's shape it is seen on {int(seenb.sum())} frames, {int(goodb.sum())} consistent "
                    f"(own: {ngood}); strength median {float(np.median(stgb[seenb])) if seenb.any() else float('nan'):.2f}")
                if goodb.sum() >= SPOT_MIN and (Tck is None or path is None or (agree < 0.8 and goodb.sum() >= 1.3 * ngood)):
                    Tck = B; regk = cv2.dilate((B < 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); path, good = pathb, goodb
                    shape_from = os.path.basename(os.path.normpath(a.prior))
                    report['warnings'].append(f"spot {k}: its shape could not be measured cleanly on this clip and was taken from the prior profile ({shape_from}); position and strength are measured here")
                elif path is None and agree < 0.8:
                    # found with neither shape: nothing is corrected, but what goes into the profile should be the disc,
                    # not the scenery this clip's references left behind (C2555 measured "36 %" for a 2 % spot)
                    Tck = B; regk = cv2.dilate((B < 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); shape_from = os.path.basename(os.path.normpath(a.prior))
            if Tck is not None:
                if path is None:
                    path = np.zeros((N, 3))
                    report['warnings'].append(f'spot {k}: never found in the picture itself (too faint against this scenery): it is left uncorrected')
                paths[str(k)] = path; cov = float((path[:, 2] > 0.25).mean())
                own = dict(frames_located=int(good.sum()) if path[:, 2].any() else 0, corrected_frames_pct=round(100 * cov, 1),
                           range_x=[round(float(path[:, 0].min()), 1), round(float(path[:, 0].max()), 1)],
                           range_y=[round(float(path[:, 1].min()), 1), round(float(path[:, 1].max()), 1)], shape_from=shape_from or 'this clip',
                           strength_median=round(float(np.median(path[path[:, 2] > 0.25, 2])), 2) if (path[:, 2] > 0.25).any() else None)
                log(f'spot {k}: own path {own}')
        if Tck is None:
            report['warnings'].append(f'spot {k}: no shadow left after cleaning; skipped'); continue
        ys, xs = np.nonzero(Tck < 0)
        np.save(os.path.join(a.profile, f'spot{k}.npy'), Tck)
        spots.append(dict(id=k, box=ab, template=f'spot{k}.npy', depth=round(float(Tck.min()), 4), area_px=int((Tck < 0).sum()),
                          extent=[int(ab[0] + xs.min()), int(ab[0] + xs.max()), int(ab[2] + ys.min()), int(ab[2] + ys.max())],
                          attenuation_pct_midtone=round(100 * (1 - math.exp(float(Tck.min()))), 1), pairs=int(len(idxk)),
                          primary=k == prim, own_path=own, shape=prim_shape if k == prim else None))
    report['spots'] = spots; report['curve'] = curve
    if not curve['fitted'] and prior is None: report['warnings'].append('response curve not fitted: ' + str(curve['reason']))
    np.save(os.path.join(a.profile, 'lut.npy'), lut)
    os.makedirs(os.path.join(a.profile, 'tracks'), exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    np.save(os.path.join(a.profile, 'tracks', stem + '.npy'), track)
    if paths: np.savez(os.path.join(a.profile, 'tracks', stem + '.spots.npz'), **paths)
    json.dump(dict(version=1, created=time.strftime('%Y-%m-%d %H:%M:%S'), source=info | dict(file=os.path.basename(a.video)), clip=clip,
                   curve=curve, spots=spots, primary=prim, track_measured=dict(x=int(measured[:, 0].sum()), y=int(measured[:, 1].sum()), frames=N),
                   tv_sigma=sigma, track_selftest=st),
              open(os.path.join(a.profile, 'profile.json'), 'w'), indent=1, ensure_ascii=False)
    report['seconds'] = round(time.time() - t0)
    if not a.keep_windows: drop_windows(a.work)
    print(json.dumps(jclean(report), ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- apply
def load_profile(pdir):
    pr = json.load(open(os.path.join(pdir, 'profile.json')))
    pr['lut'] = np.load(os.path.join(pdir, 'lut.npy'))
    for s in pr['spots']: s['T'] = np.load(os.path.join(pdir, s['template']))
    return pr


def get_track(a, pr, info, N):
    stem = os.path.splitext(os.path.basename(a.video))[0]; tf = os.path.join(a.profile, 'tracks', stem + '.npy')
    if os.path.exists(tf) and not getattr(a, 'retrack', False):
        tr = np.load(tf)
        if len(tr) == N: return tr, 'calibration'
    # a clip the profile was not calibrated on: in-frame tracker only
    os.makedirs(a.work, exist_ok=True); prim = next(s for s in pr['spots'] if s['primary']); prefix = os.path.join(a.work, 'applywin')
    rect = even_rect(prim['box'][0], prim['box'][1], prim['box'][2], prim['box'][3], info['width'], info['height'])
    extract(a.video, info, [rect], [prefix], N)
    reg = cv2.dilate((prim['T'] < 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    tv, ok, spread = tv_track(prefix, prim['T'], reg, pr['lut'], prim['box'], pr['clip'], a.work, N, a.procs, pr.get('tv_sigma', TV_SIGMA))
    tr, measured = fuse_tracks(np.zeros((N, 2)), np.zeros(N, bool), tv, ok, N)
    log(f'in-frame tracking only: drift measured on x {int(measured[:,0].sum())}/{N} frames, y {int(measured[:,1].sum())}/{N} frames')
    if getattr(a, 'save_track', None): np.save(a.save_track, tr)
    else:
        os.makedirs(os.path.dirname(tf), exist_ok=True); np.save(tf if not os.path.exists(tf) else tf.replace('.npy', '.inframe.npy'), tr)
    return tr, 'in-frame'


def load_refinement(path, frames, width, height, lut):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    response = {'deep', 'codes', 'alpha', 'gain'}
    residual = {'frames', 'box', 'offsets'}
    keys = set(fields)
    if keys not in (response, residual, response | residual):
        raise ValueError('refinement requires a complete exposure or local-residual group')
    result = {}
    if response <= keys:
        deep, codes, alpha, gain = (fields[name] for name in ('deep', 'codes', 'alpha', 'gain'))
        if deep.shape != lut.shape or not np.isfinite(deep).all() or not (deep[1:] > deep[:-1]).all():
            raise ValueError('deep must be a finite, strictly increasing LUT on the profile grid')
        if (codes.ndim != 1 or len(codes) < 2 or not np.isfinite(codes).all()
                or not (codes[1:] > codes[:-1]).all() or codes[0] < 0 or codes[-1] > 1023):
            raise ValueError('codes must contain increasing 10-bit luma anchors')
        shape = (frames, len(codes))
        if (alpha.shape != shape or not np.isfinite(alpha).all()
                or not ((alpha >= 0) & (alpha <= 1)).all()):
            raise ValueError('alpha must be a frame-by-anchor table of values from 0 to 1')
        if gain.shape != shape or not np.isfinite(gain).all() or (gain < 0).any():
            raise ValueError('gain must be a finite, nonnegative frame-by-anchor table')
        result.update(deep=deep, codes=codes, alpha=alpha, gain=gain)
    if residual <= keys:
        indices, box, offsets = (fields[name] for name in ('frames', 'box', 'offsets'))
        if box.shape != (4,) or not np.issubdtype(box.dtype, np.integer):
            raise ValueError('box must contain four integer coordinates')
        x0, x1, y0, y1 = map(int, box)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError('residual box must be inside the source frame')
        if (indices.ndim != 1 or len(indices) == 0 or not np.issubdtype(indices.dtype, np.integer)
                or (indices < 0).any() or (indices >= frames).any() or not (indices[1:] > indices[:-1]).all()):
            raise ValueError('frames must contain sorted, unique source frame indices')
        if offsets.shape != (len(indices), y1-y0, x1-x0) or not np.isfinite(offsets).all():
            raise ValueError('offsets must be a finite array matching the frame count and residual box')
        result.update(box=(x0, x1, y0, y1), patches=dict(zip(map(int, indices), offsets)))
    return result


def frame_rgb(rgb, matte, pr, refinement, frame):
    normal = correct_rgb(rgb, matte, pr['lut'], pr['clip'])
    if not refinement or 'deep' not in refinement:
        return normal
    y = (rgb * WLUM).sum(0) + 64
    deep = correct_rgb(rgb, matte, refinement['deep'], pr['clip'])
    a = np.interp(y, refinement['codes'], refinement['alpha'][frame]).astype(np.float32)
    gain = np.interp(y, refinement['codes'], refinement['gain'][frame]).astype(np.float32)
    toe = np.clip((y - 63) / 19, 0, 1)
    a *= toe * toe * (3 - 2 * toe)
    delta = (deep + (normal - deep) * a[None] - rgb) * gain[None]
    return clamp_luma(rgb + delta, rgb, pr['clip'])


def apply_local_residual(luma, box, clip, refinement, frame, code_offset=0):
    if 'patches' not in refinement or frame not in refinement['patches']:
        return
    px0, px1, py0, py1 = refinement['box']
    x0, x1, y0, y1 = box
    left, right, top, bottom = max(x0, px0), min(x1, px1), max(y0, py0), min(y1, py1)
    if left >= right or top >= bottom:
        return
    patch = refinement['patches'][frame][top-py0:bottom-py0, left-px0:right-px0]
    area = luma[top-y0:bottom-y0, left-x0:right-x0]
    corrected = np.clip(area.astype(np.float32) + patch, -code_offset, 1023-code_offset)
    corrected = np.minimum(corrected, np.maximum(area, clip + 64 - code_offset))
    area[:] = np.rint(corrected) if np.issubdtype(area.dtype, np.integer) else corrected


def get_spot_paths(a, pr, info, N):
    """Per-frame offset and weight of every spot other than the primary: stored by calibrate for the clip it ran on,
    found here (in the picture, same search) for any other clip."""
    sec = [s for s in pr['spots'] if not s['primary']]
    if not sec: return {}
    stem = os.path.splitext(os.path.basename(a.video))[0]; pf = os.path.join(a.profile, 'tracks', stem + '.spots.npz')
    if os.path.exists(pf) and not getattr(a, 'retrack', False):
        z = np.load(pf); got = {int(k): z[k] for k in z.files}
        if all(s['id'] in got and len(got[s['id']]) == N for s in sec): return got
    os.makedirs(a.work, exist_ok=True); W, H = info['width'], info['height']; got = {}
    rects = [even_rect(s['box'][0], s['box'][1] + 1, s['box'][2], s['box'][3], W, H) for s in sec]
    prefixes = [os.path.join(a.work, f"spotwin{s['id']}") for s in sec]
    extract(a.video, info, rects, prefixes, N)
    for s, p in zip(sec, prefixes):
        pos, stg, seen, _ = spot_sightings(Win(p), s['T'], s['box'], pr['lut'], pr['clip'], N); got[s['id']], good = spot_path(pos, stg, seen, N)
        log(f"spot {s['id']}: located on {int(good.sum())}/{N} frames, corrected on {100 * float((got[s['id']][:, 2] > 0.25).mean()):.0f} % of the clip")
    os.makedirs(os.path.dirname(pf), exist_ok=True); np.savez(pf, **{str(k): v for k, v in got.items()})
    return got


def spot_shadow(s, dx, dy, paths, frame):
    """The spot's shadow for this frame: the primary follows the clip's drift track, every other spot its own path,
    scaled by how sure its position is (see spot_path). None when there is nothing to correct."""
    if paths and s['id'] in paths:
        px, py, pw = paths[s['id']][frame]
        return shift(s['T'], px, py) * np.float32(pw) if pw > 0.002 else None
    return shift(s['T'], dx, dy)


def correct_frame(Y, U, V, pr, dx, dy, refinement=None, frame=0, paths=None):
    """In-place correction of full-frame uint16 planes."""
    for s in pr['spots']:
        x0, x1, y0, y1 = s['box']; am = spot_shadow(s, dx, dy, paths, frame)
        if am is None: continue
        y = Y[y0:y1, x0:x1].astype(np.float32); u4 = up422(U[y0:y1, x0 // 2:x1 // 2].astype(np.float32)); v4 = up422(V[y0:y1, x0 // 2:x1 // 2].astype(np.float32))
        rgb = yuv2rgb(y, u4, v4); m = am < 0
        yc, uc, vc = rgb2yuv(frame_rgb(rgb, am, pr, refinement, frame))
        k = np.array([[0.25, 0.5, 0.25]], np.float32)
        du = cv2.filter2D(np.where(m, uc - u4, 0).astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0::2]
        dv = cv2.filter2D(np.where(m, vc - v4, 0).astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0::2]
        Y[y0:y1, x0:x1] = np.where(m, np.clip(np.rint(yc), 0, 1023), y).astype(np.uint16)
        U[y0:y1, x0 // 2:x1 // 2] = np.clip(np.rint(U[y0:y1, x0 // 2:x1 // 2] + du), 0, 1023).astype(np.uint16)
        V[y0:y1, x0 // 2:x1 // 2] = np.clip(np.rint(V[y0:y1, x0 // 2:x1 // 2] + dv), 0, 1023).astype(np.uint16)
    if refinement:
        apply_local_residual(Y, (0, Y.shape[1], 0, Y.shape[0]), pr['clip'], refinement, frame)


def cmd_apply(a):
    if os.path.abspath(a.output) == os.path.abspath(a.video): sys.exit('output must not overwrite the source')
    info = probe(a.video); check_source(info, a.force); pr = load_profile(a.profile); W, H = info['width'], info['height']
    if (pr['source']['width'], pr['source']['height']) != (W, H): sys.exit('profile was calibrated at a different resolution')
    N = info['nb_frames'] or sum(1 for _ in frames(a.video, W, H))
    refinement = load_refinement(a.refinement, N, W, H, pr['lut'])
    track, how = get_track(a, pr, info, N); paths = get_spot_paths(a, pr, info, N)
    # The colour tags go on the raw INPUT as well as the output. With output tags only, ffmpeg (seen on 8.1) treats the
    # untagged input as a different colourspace and converts: luma max 1023 -> 965, highlights ~24 codes off.
    tags = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    cmd = ['ffmpeg', '-v', 'error', '-y'] + tags + ['-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', f'{W}x{H}', '-r', info['fps'], '-i', '-', '-i', a.video,
           '-map', '0:v:0', '-map', '1:a?', '-c:v', 'libx264', '-profile:v', 'high422', '-pix_fmt', 'yuv422p10le', '-preset', a.preset, '-crf', str(a.crf),
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv', '-c:a', 'copy', '-map_metadata', '1']
    if info['timecode']: cmd += ['-timecode', info['timecode']]
    enc = subprocess.Popen(cmd + [a.output], stdin=subprocess.PIPE)
    n = 0
    for buf, Y, U, V in frames(a.video, W, H):
        if n >= N: break
        b = buf.copy(); Yf = b[:W * H].reshape(H, W); Uf = b[W * H:W * H + (W // 2) * H].reshape(H, W // 2); Vf = b[W * H + (W // 2) * H:].reshape(H, W // 2)
        correct_frame(Yf, Uf, Vf, pr, *track[n], refinement, n, paths); enc.stdin.write(b.tobytes()); n += 1
    enc.stdin.close(); rc = enc.wait()
    out = probe(a.output) if rc == 0 and os.path.exists(a.output) else None
    print(json.dumps(dict(output=a.output, encoder_exit=rc, frames_written=n, track_source=how,
                          spots_corrected_pct={str(k): round(100 * float((v[:, 2] > 0.25).mean()), 1) for k, v in paths.items()},
                          output_frames=out and out['nb_frames'], output_audio=out and out['audio'], source_audio=info['audio'],
                          metadata_track_dropped=True), ensure_ascii=False, indent=1))
    if rc != 0: sys.exit(1)


# ----------------------------------------------------------------------------- verify
def cmd_verify(a):
    info = probe(a.video); pr = load_profile(a.profile); W, H = info['width'], info['height']; clip = pr['clip']; lut = pr['lut']
    stem = os.path.splitext(os.path.basename(a.video))[0]
    track = np.load(a.track) if a.track else np.load(os.path.join(a.profile, 'tracks', stem + '.npy'))
    N = len(track); rep = dict(spots=[], levels=None, encode=None, flags=[], sheets=[], unverified=[], uncorrected=[], drift_selftest=pr.get('track_selftest'))
    pf = os.path.join(a.profile, 'tracks', stem + '.spots.npz'); paths = {}
    if os.path.exists(pf): z = np.load(pf); paths = {int(k): z[k] for k in z.files}
    elif any(not s['primary'] for s in pr['spots']):
        rep['unverified'].append('no stored paths for the secondary spots on this clip (run apply first): they are checked as if they followed the primary')
    refinement = load_refinement(a.refinement, N, W, H, lut)
    if 'patches' in refinement:
        rep['local_residual_frames'] = list(refinement['patches'])
        px0, px1, py0, py1 = refinement['box']
        covered = np.zeros((py1-py0, px1-px0), dtype=bool)
        for spot in pr['spots']:
            x0, x1, y0, y1 = spot['box']
            left, right, top, bottom = max(x0, px0), min(x1, px1), max(y0, py0), min(y1, py1)
            if left < right and top < bottom:
                covered[top-py0:bottom-py0, left-px0:right-px0] = True
        if any(np.any(patch[~covered]) for patch in refinement['patches'].values()):
            rep['unverified'].append('local residual outside calibrated spots has no paired-reference metric; inspect its review frames')
    lev_c, lev_corr, lev_o = [], [], []
    # The reference pairs in the work dir belong to a calibration of this clip. The profile may be another clip's (the
    # same dust, measured where there were more references): each of its spots is then checked against the pairs
    # collected at the same place.
    stB = os.path.join(a.work, 'stageB.npz'); cal = np.load(stB) if os.path.exists(stB) else None
    if cal is not None and 'seeds' not in cal.files: cal = None
    for s in pr['spots']:
        k = s['id']; T = s['T']; kp = k
        entry = dict(id=k, segments=[], pairs=None)
        if cal is not None:
            e = s['extent']; inside = [j for j, sd in enumerate(cal['seeds']) if e[0] - 20 <= sd[0] <= e[1] + 20 and e[2] - 20 <= sd[1] <= e[3] + 20]
            kp = min(inside, key=lambda j: math.hypot(cal['seeds'][j][0] - (e[0] + e[1]) / 2, cal['seeds'][j][1] - (e[2] + e[3]) / 2)) if inside else None
        if k in paths:
            # a spot that could not be located is left as it was in the source, on purpose: say where, and judge the
            # correction only on the frames where it was applied
            wk = paths[k][:, 2]; off = wk < 0.25; entry['corrected_frames_pct'] = round(100 * float((~off).mean()), 1)
            if off.any():
                d = np.diff(np.r_[0, off.astype(np.int8), 0]); runs = [f'{a0}-{b0}' for a0, b0 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]) if b0 - a0 >= 25]
                if runs: rep['uncorrected'].append(f"spot {k}: not located in the picture on frames {', '.join(runs)} ({100 * float(off.mean()):.0f} % of the clip): left as in the source there")
        pf = os.path.join(a.work, f'pairs{kp}.npz')
        if kp is None or not os.path.exists(pf):
            rep['unverified'].append(f'spot {k}: no reference pairs in the work dir (clip not calibrated here) - objective check not possible')
            rep['spots'].append(entry); continue
        P = dict(np.load(pf)); idx = good_pairs(P, 8); tt = P['meta'][idx, 0].astype(int); entry['pairs'] = int(len(idx))
        if cal is not None:
            r_ = cal['rects'][kp]; b_ = P['box']; pb = [int(r_[0] + b_[0]), int(r_[0] + b_[1]), int(r_[2] + b_[2]), int(r_[2] + b_[3])]
            if pb != [int(v) for v in s['box']]: s = dict(s, T=relay(T, s['box'], pb), box=pb); T = s['T']
        inreg = cv2.dilate((T < -0.01).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        core = T < 0.3 * T.min()
        outreg = ~cv2.dilate((T < 0).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        nseg = max(1, min(8, N // 60)); edges = np.linspace(0, N, nseg + 1).astype(int)
        import warnings
        for lo, hi in zip(edges[:-1], edges[1:]):
            # judged where the spot is corrected in full; on the frames where it fades in or out a part of it is
            # left on purpose (C2555: -20 -> -14 on a fade read as a failure)
            sel = np.nonzero((tt >= lo) & (tt < hi) & (paths[k][tt, 2] > 0.75 if k in paths else True))[0]
            seg = dict(frames=[int(lo), int(hi)], pairs=int(len(sel)), after_core=None, before_core=None, after_p95=None, noise_floor=None, flag=None)
            if len(sel) < 8:
                rep['unverified'].append(f'spot {k}: frames {lo}-{hi} have {len(sel)} reference pairs - not objectively verified, check the sheet')
                entry['segments'].append(seg); continue
            R, R0 = [], []
            for n in sel[::max(1, len(sel) // 150)]:
                cr, orr = pair_rgb(P, idx[n], lut); f = int(tt[n]); am = spot_shadow(s, *track[f], paths, f)
                corr = frame_rgb(orr, am, pr, refinement, f); ok = P['valid'][idx[n]] & (cr.max(0) < clip - 4)
                w = np.array([0.2126, 0.7152, 0.0722], np.float32)[:, None, None]
                yc, y0_, yr = (corr * w).sum(0), (orr * w).sum(0), (cr * w).sum(0)
                apply_local_residual(yc, s['box'], clip, refinement, f, code_offset=64)
                R.append(np.where(ok, yc - yr, np.nan)); R0.append(np.where(ok, y0_ - yr, np.nan))
                # The level table checks the response curve, so it uses flat pixels only. On an edge the residual is
                # sub-pixel alignment error times the edge contrast (tens of codes either way), and a level bin that
                # holds mostly edge pixels (920-935 on the first clip: 92 % text edges) reads several codes off for
                # that reason alone.
                gy_, gx_ = np.gradient(yr)
                deep = ok & (np.hypot(gx_, gy_) < FLAT_GRAD) & (am < min(-0.03, 0.35 * T.min()))
                if deep.any() and s['primary']:        # the other spots are scaled frame by frame and say nothing about the curve
                    lev_c.append(yr[deep]); lev_corr.append(yc[deep]); lev_o.append(y0_[deep])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); M = np.nanmedian(np.array(R), 0); M0 = np.nanmedian(np.array(R0), 0)
                floor = float(np.nanmedian(np.abs(M[outreg]))); ac = float(np.nanmedian(M[core])); bc = float(np.nanmedian(M0[core]))
                p95 = float(np.nanpercentile(np.abs(M[inreg]), 95)) if np.isfinite(M[inreg]).any() else float('nan')
            if not (math.isfinite(ac) and math.isfinite(floor) and math.isfinite(p95)):
                # pairs exist but none of them covers the core (clipped or masked there): that is "not checked", not "no residual"
                rep['unverified'].append(f'spot {k}: frames {lo}-{hi}: the {len(sel)} reference pairs do not cover the core of the spot - not objectively verified, check the sheet')
                entry['segments'].append(seg); continue
            # The primary is held to 2 codes either way. Any other spot is placed from its own sightings, to about half a
            # pixel, and fades in and out between them: what counts against it is a residual brighter than one 8-bit step
            # (it would show as a light disc), or a shadow still mostly there on frames counted as corrected. A shadow
            # three-quarters removed on a fade is the design, not a fault (C2554: -21 -> -5).
            thr = max(2.0 if s['primary'] else 4.0, 3 * floor)
            seg.update(after_core=round(ac, 2), before_core=round(bc, 2), after_p95=round(p95, 2), noise_floor=round(floor, 2),
                       flag=bool(abs(ac) > thr if s['primary'] else (ac > thr or (ac < -thr and ac < 0.6 * bc))))
            if seg['flag']: rep['flags'].append(f'spot {k} frames {lo}-{hi}: residual {ac:+.1f} codes in the core vs noise floor {floor:.1f}')
            entry['segments'].append(seg)
        rep['spots'].append(entry)
    if lev_c:
        c = np.concatenate(lev_c); corr = np.concatenate(lev_corr); o = np.concatenate(lev_o); rows = []
        edges = [0, 60, 100, 200, 400, 600, 800, clip - 59, clip - 39, clip - 24, clip - 11, clip - 3]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (c >= lo) & (c < hi)
            if m.sum() < 2000: rows.append(dict(level=[round(lo), round(hi)], n=int(m.sum()), resid=None, over_frac=None)); continue
            r = float(np.median((corr - c)[m])); d = float(np.median((corr - o)[m]))
            rows.append(dict(level=[round(lo), round(hi)], n=int(m.sum()), resid=round(r, 2), over_frac=round(r / max(d, 1e-3), 3)))
            if abs(r) > 2.5 and abs(r / max(d, 1e-3)) > 0.05:
                rep['flags'].append(f'level {round(lo)}-{round(hi)}: corrected is {r:+.1f} codes off ({100*r/max(d,1e-3):+.0f}% of the correction)')
        rep['levels'] = rows
        cov = pr['curve'].get('coverage')
        if cov: rep['curve_coverage'] = cov
    # ---- contact sheets: original | corrected, natural and stretched, straight from the source and the track
    pick = np.linspace(0, N - 1, a.sheet_frames).astype(int); want = set(int(p) for p in pick)
    if any(not 0 <= i < N for i in a.review_frame):
        raise ValueError('review frames must be inside the source clip')
    want.update(a.review_frame)
    if 'patches' in refinement:
        indices = list(refinement['patches'])
        want.update((indices[0], indices[-1], max(indices, key=lambda n: float(np.abs(refinement['patches'][n]).max()))))
    outf = iter(frames(a.output, W, H)) if a.output and os.path.exists(a.output) else None
    tiles = {s['id']: [] for s in pr['spots']}; enc = []
    for n, (buf, Y, U, V) in enumerate(frames(a.video, W, H)):
        if n >= N: break
        o = next(outf, None) if outf else None
        if n not in want: continue
        b = buf.copy(); Yf = b[:W * H].reshape(H, W); Uf = b[W * H:W * H + (W // 2) * H].reshape(H, W // 2); Vf = b[W * H + (W // 2) * H:].reshape(H, W // 2)
        correct_frame(Yf, Uf, Vf, pr, *track[n], refinement, n, paths)
        regions = pr['spots']
        if 'patches' in refinement and n in refinement['patches']:
            x0, x1, y0, y1 = refinement['box']
            regions = [*regions, dict(id='-refinement', extent=(x0, x1, y0, y1))]
            tiles.setdefault('-refinement', [])
        for s in regions:
            x0, x1, y0, y1 = s['extent']; pad = 36
            cx0, cx1, cy0, cy1 = even_rect(x0 - pad, x1 + pad, y0 - pad, y1 + pad, W, H)
            def crop(Yp, Up, Vp):
                return yuv2rgb(Yp[cy0:cy1, cx0:cx1].astype(np.float32), up422(Up[cy0:cy1, cx0 // 2:cx1 // 2].astype(np.float32)),
                               up422(Vp[cy0:cy1, cx0 // 2:cx1 // 2].astype(np.float32)))
            ro = crop(Y, U, V); rc_ = crop(Yf, Uf, Vf)
            lum = 0.7152 * ro[1] + 0.2126 * ro[0] + 0.0722 * ro[2]; lo_, hi_ = np.percentile(lum, [3, 97]); hi_ = max(hi_, lo_ + 60)
            def im(r, a_, b_): return np.clip((r[::-1].transpose(1, 2, 0) - a_) / (b_ - a_) * 255, 0, 255).astype(np.uint8)
            row = np.hstack([im(ro, 0, 876), im(rc_, 0, 876), im(ro, lo_ - 20, hi_ + 20), im(rc_, lo_ - 20, hi_ + 20)])
            z = max(1, int(round(1500 / row.shape[1]))); row = cv2.resize(row, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
            cv2.putText(row, f'frame {n}', (6, 22), 0, 0.7, (0, 255, 0), 2); tiles[s['id']].append(row)
        if o is not None:
            # whole frame, not just the spot: a colour conversion slipped into the encode shifts every pixel, and shows
            # as a signed bias that grows with level; compression alone leaves the bias near zero.
            e = o[1].astype(np.float32) - Yf; b = [float(e[m].mean()) if m.any() else 0.0 for m in (Yf < 264, (Yf >= 264) & (Yf < 864), Yf >= 864)]
            enc.append((float(np.abs(e).mean()), b[0], b[1], b[2], int(o[1].max()), int(Yf.max())))
    for k, rows in tiles.items():
        if not rows: continue
        p = os.path.join(a.work, f'verify_spot{k}.png'); cv2.imwrite(p, np.vstack(rows)); rep['sheets'].append(p)
    if a.output and os.path.exists(a.output):
        oi = probe(a.output)
        E = np.array(enc) if enc else None
        rep['encode'] = dict(frames=oi['nb_frames'], source_frames=info['nb_frames'], audio=oi['audio'], source_audio=info['audio'],
                             mean_abs_luma_diff_vs_intended=round(float(E[:, 0].mean()), 3) if enc else None,
                             bias_dark_mid_high=[round(float(v), 2) for v in E[:, 1:4].mean(0)] if enc else None,
                             max_luma=int(E[:, 4].max()) if enc else None, intended_max_luma=int(E[:, 5].max()) if enc else None)
        if oi['nb_frames'] != info['nb_frames']: rep['flags'].append('output frame count differs from the source')
        if oi['audio'] != info['audio']: rep['flags'].append('output audio stream differs from the source')
        if enc:
            bias = E[:, 1:4].mean(0)
            if np.abs(bias).max() > 1.5 or E[:, 5].max() - E[:, 4].max() > 8:
                rep['flags'].append(f'encoded output is shifted against the intended picture (bias dark/mid/high {bias.round(1).tolist()} codes, '
                                    f'max luma {int(E[:, 4].max())} vs {int(E[:, 5].max())}): a colour conversion happened in the encode')
            elif E[:, 0].mean() > 4.0:
                rep['flags'].append(f'encoded output deviates from the intended correction by {E[:, 0].mean():.1f} codes on average (compression too strong?)')
    else:
        rep['unverified'].append('no output file given: container and encoding not checked')
    rep['verdict'] = 'FLAGGED' if rep['flags'] else ('PASS_WITH_UNVERIFIED_PARTS' if rep['unverified'] else 'PASS')
    rep = jclean(rep)
    json.dump(rep, open(os.path.join(a.work, 'verify_report.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    def common(p, profile=True):
        p.add_argument('video'); p.add_argument('--work', required=True, help='scratch directory (large intermediate files)')
        if profile: p.add_argument('--profile', required=True, help='calibration profile directory (small, keep it)')
        p.add_argument('--force', action='store_true', help='run on a source format this tool was not tested on')
        p.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p = sub.add_parser('detect', help='map of fixed dark spots + ranked candidates'); common(p, False); p.set_defaults(f=cmd_detect)
    p = sub.add_parser('calibrate', help='measure templates, response curve and drift'); common(p)
    p.add_argument('--spot', action='append', required=True, metavar='X,Y,R', help='seed circle on a spot (repeatable)')
    p.add_argument('--max-pairs', type=int, default=1600)
    p.add_argument('--no-selftest', action='store_true', help='skip the synthetic-shadow test of the drift tracker (saves about a third of the run time)')
    p.add_argument('--no-flat', action='store_true', help='do not measure the light that bypasses the spot from flat dark backgrounds')
    p.add_argument('--stray', type=float, metavar='PCT', help='light that bypasses the spot, in percent of white, instead of the measured value')
    p.add_argument('--keep-windows', action='store_true', help='keep the per-frame windows in --work after calibration (several GB); only useful to make a later --resume a minute faster')
    p.add_argument('--resume', action='store_true', help='reuse the reference pairs already collected in --work (same video, same --spot list)')
    p.add_argument('--prior', metavar='PROFILE', help='profile of the same camera and picture settings: its response curve is corrected where this clip has samples and kept elsewhere')
    p.set_defaults(f=cmd_calibrate)
    p = sub.add_parser('apply', help='render the corrected video'); common(p)
    p.add_argument('-o', '--output', required=True); p.add_argument('--crf', type=int, default=10); p.add_argument('--preset', default='slow')
    p.add_argument('--retrack', action='store_true', help='ignore a stored track and use the in-frame tracker'); p.add_argument('--save-track')
    p.add_argument('--refinement', help='optional measured exposure and/or local-residual NPZ for this clip')
    p.set_defaults(f=cmd_apply)
    p = sub.add_parser('verify', help='objective residual report + before/after sheets'); common(p)
    p.add_argument('--output', help='rendered file to check'); p.add_argument('--track'); p.add_argument('--sheet-frames', type=int, default=8)
    p.add_argument('--refinement', help='same measured refinement NPZ used for apply')
    p.add_argument('--review-frame', type=int, action='append', default=[], help='include a zero-based source frame in the comparison sheets (repeatable)')
    p.set_defaults(f=cmd_verify)
    a = ap.parse_args(); a.f(a)


if __name__ == '__main__':
    main()
