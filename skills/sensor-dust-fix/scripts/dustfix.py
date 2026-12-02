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
import argparse, json, math, os, subprocess, sys, time
from multiprocessing import get_context
import numpy as np, cv2
from scipy.ndimage import median_filter, gaussian_filter1d

K709 = 876 / 896          # BT.709 limited range: chroma excursion relative to luma excursion
OFF = 87.0                # log(v+87) ~ BT.709 OETF in mid tones (v = 10-bit code - 64); initial guess / dark toe
LV = np.arange(-60, 1100.01, 0.5).astype(np.float32)
PADW = 190                # window padding around a spot box: limits usable reference displacement
MARGIN = 40               # sample box = mask bbox + MARGIN
ANCHOR = (100.0, 520.0)   # mid-tone range where the initial guess is trusted; fixes the gauge of phi
DXG = np.arange(-4, 4.01, 0.5)
DYG = np.arange(-4, 4.01, 0.5)
EPS = 0.006
TV_MIN_SPREAD = 0.004     # min normalised cost rise at +-1px for a TV-tracked axis to count as measured
FLAT_GRAD = 6.0           # codes/px: the per-level check uses only reference pixels flatter than this (see cmd_verify)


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
    while True:
        b = p.stdout.read(fs)
        if len(b) < fs: break
        a = np.frombuffer(b, np.uint16)
        yield a, a[:W * H].reshape(H, W), a[W * H:W * H + (W // 2) * H].reshape(H, W // 2), a[W * H + (W // 2) * H:].reshape(H, W // 2)
    p.stdout.close(); p.wait()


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


# ----------------------------------------------------------------------------- detect
def cmd_detect(a):
    info = probe(a.video); check_source(info, a.force); os.makedirs(a.work, exist_ok=True)
    W, H = info['width'], info['height']
    prev = None; cum = np.zeros(2); last = None; sel = []; allcum = []; ymax = 0
    for _, Y, U, V in frames(a.video, W, H):
        s = cv2.resize(Y.astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, s); cum = cum + (dx * W / 480, dy * H / 270)
        prev = s; allcum.append(cum.copy()); ymax = max(ymax, int(Y.max()))
        if last is None or np.hypot(*(cum - last)) >= 12:
            l = np.log(np.clip(Y.astype(np.float32) - 64, 4, None))
            sel.append((l - cv2.GaussianBlur(l, (0, 0), 40)).astype(np.float16)); last = cum.copy()
            if len(sel) > 160: sel = sel[::2]
    allcum = np.array(allcum); span = allcum.max(0) - allcum.min(0)
    np.savez(os.path.join(a.work, 'scan.npz'), cum=allcum, ymax=ymax)
    res = dict(frames=len(allcum), motion_span_px=[round(float(span[0]), 1), round(float(span[1]), 1)], frames_used=len(sel),
               max_luma_code=ymax, candidates=None, map=None)
    if len(sel) < 12:
        res['error'] = 'insufficient camera motion: a fixed spot cannot be separated from the scene in this clip'
        print(json.dumps(res, ensure_ascii=False)); return
    med = np.median(np.stack(sel).astype(np.float32), axis=0)
    np.save(os.path.join(a.work, 'detect_map.npy'), med)
    png = os.path.join(a.work, 'detect_map.png'); cv2.imwrite(png, np.clip(128 + med * 1500, 0, 255).astype(np.uint8))
    sm = cv2.GaussianBlur(med, (0, 0), 3)
    n, lab, st, cen = cv2.connectedComponentsWithStats((sm < -0.012).astype(np.uint8))
    cands = []
    for j in range(1, n):
        x, y, w, h, area = st[j]
        if area < 60 or area > 20000 or max(w, h) > 400: continue
        x0, x1, y0, y1 = max(0, x - 60), min(W, x + w + 60), max(0, y - 60), min(H, y + h + 60)
        ring = np.ones((y1 - y0, x1 - x0), bool); ring[max(0, y - 20 - y0):y + h + 20 - y0, max(0, x - 20 - x0):x + w + 20 - x0] = False
        depth = float(sm[lab == j].min()); bg = float(np.median(np.abs(sm[y0:y1, x0:x1][ring]))) + 0.004
        cands.append(dict(x=int(cen[j][0]), y=int(cen[j][1]), r=int(max(w, h) / 2 + 12), w=int(w), h=int(h), depth=round(depth, 4),
                          score=round(-depth / bg, 2)))
    cands.sort(key=lambda c: -c['score']); res['candidates'] = cands[:15]; res['map'] = png
    print(json.dumps(res, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- pair collection (parallel)
G = {}


def _pairs_init(prefix, maskfile, cumfile):
    cv2.setNumThreads(1)
    G['win'] = Win(prefix); G['S'] = np.load(maskfile).astype(np.uint8); G['cum'] = np.load(cumfile)
    S = G['S']; G['Sd'] = cv2.dilate(S, np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero(S); h, w = S.shape
    bx0 = max(0, xs.min() - MARGIN); bx0 -= bx0 % 2; bx1 = min(w, xs.max() + 1 + MARGIN); bx1 -= bx1 % 2
    G['box'] = (bx0, bx1, max(0, ys.min() - MARGIN), min(h, ys.max() + 1 + MARGIN))
    G['ring'] = cv2.dilate(S, np.ones((61, 61), np.uint8)).astype(bool) & ~G['Sd'].astype(bool)


def _pair_job(tr):
    t, r = tr; win = G['win']; Sd = G['Sd']; cum = G['cum']; wh, ww = Sd.shape
    bx0, bx1, by0, by1 = G['box']; sl = np.s_[by0:by1, bx0:bx1]
    d = cum[r] - cum[t]
    T, Tu, Tv = win.yuv(t); R, Ru, Rv = win.yuv(r)
    Wm = np.array([[1, 0, d[0]], [0, 1, d[1]]], np.float32)
    Sref = cv2.warpAffine(Sd, np.array([[1, 0, -d[0]], [0, 1, -d[1]]], np.float32), (ww, wh), flags=cv2.INTER_NEAREST)
    mask = ((Sd == 0) & (Sref == 0)).astype(np.uint8) * 255
    try:
        cc, Wm = cv2.findTransformECC(T, R, Wm, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), mask, 5)
    except cv2.error:
        return None
    fl = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    Rw = cv2.warpAffine(R, Wm, (ww, wh), flags=fl, borderMode=cv2.BORDER_REPLICATE)
    inb = cv2.warpAffine(np.ones((wh, ww), np.uint8), Wm, (ww, wh), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    Sref2 = cv2.warpAffine(Sd, Wm, (ww, wh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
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


def collect_pairs(prefix, mask, cum, work, tag, max_pairs, nref, nonoverlap, procs, clip):
    """Motion-compensated reference pairs for one spot. mask: bool in window coords. clip: luma clip (code-64)."""
    N = len(cum); ys, xs = np.nonzero(mask); mh, mw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    lim = PADW - MARGIN; jobs = []
    for t in range(N):
        for sgn in (1, -1):
            last = None; got = 0
            for k in range(1, 300):
                r = t + sgn * k
                if r < 0 or r >= N: break
                d = cum[r] - cum[t]
                if abs(d[0]) > lim or abs(d[1]) > lim: break
                far = (abs(d[0]) >= mw + 16 or abs(d[1]) >= mh + 16) if nonoverlap else np.hypot(*d) >= 28
                if far and (last is None or np.hypot(*(d - last)) >= 20):
                    jobs.append((t, r)); last = d; got += 1
                    if got >= nref: break
    if len(jobs) > max_pairs:
        jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, max_pairs).astype(int)]
    if not jobs: return None
    mf = os.path.join(work, f'{tag}_mask.npy'); cf = os.path.join(work, 'cum.npy'); np.save(mf, mask); np.save(cf, cum)
    with get_context('spawn').Pool(procs, initializer=_pairs_init, initargs=(prefix, mf, cf)) as pool:
        out = [o for o in pool.imap(_pair_job, jobs, chunksize=8) if o is not None]
    if not out: return None
    _pairs_init(prefix, mf, cf); bx0, bx1, by0, by1 = G['box']
    return dict(C=np.array([o[0] for o in out]), O=np.array([o[1] for o in out]), valid=np.array([o[2] for o in out]),
                meta=np.array([o[3] for o in out], np.float64), box=np.array(G['box']),
                ring=G['ring'][by0:by1, bx0:bx1].copy(), clip=np.float64(clip))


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
def fit_phi(a, c, o, clip):
    """Fit phi (piecewise linear in code value) from samples: phi(o) - phi(c) = a. Returns lut, coverage, diagnostics."""
    top = clip - np.array([89, 69, 54, 41, 31, 23, 17, 12, 8, 5, 2], np.float32)
    base = np.array([-40, -10, 10, 30, 50, 75, 100, 130, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680,
                     720, 760, 790, 820, 845], np.float32)
    kn = np.r_[base[base < top[0] - 20], top, clip + 1, clip + 41].astype(np.float32); K = len(kn)

    def basis(v):
        v = np.clip(v, kn[0], kn[-1]); j = np.clip(np.searchsorted(kn, v) - 1, 0, K - 2); return j, (v - kn[j]) / (kn[j + 1] - kn[j])
    keep = (c < clip - 3) & (c > -15); a, c, o = a[keep], c[keep], o[keep]
    aed = np.r_[-1, -0.30, -0.26, -0.22, -0.19, -0.16, -0.13, -0.10, -0.08, -0.06, -0.045, -0.03]
    lev = np.r_[np.arange(-20, clip - 59, 15), np.arange(clip - 59, clip - 1.9, 3)]
    key = np.digitize(a, aed) * 1000 + np.digitize(c, lev)
    order = np.argsort(key, kind='stable'); ks, st, cn = np.unique(key[order], return_index=True, return_counts=True)
    pts = [(np.median(c[order[s:s + n]]), np.median(o[order[s:s + n]]), np.median(a[order[s:s + n]]), n) for s, n in zip(st, cn) if n >= 600]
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
    wt = np.sqrt(np.minimum(pts[:, 3], 30000) / 30000)
    for boost in (1, 4, 16):
        hw = np.ones(len(pts))
        for irls in range(5):
            M = np.vstack([A * (wt * hw)[:, None], D * (lamv * boost)[:, None]]); b = np.r_[pts[:, 2] * wt * hw, np.zeros(K - 2)]
            th = np.linalg.lstsq(M, b, rcond=None)[0]; res = A @ th - pts[:, 2]
            sg = 1.4826 * np.median(np.abs(res)); hw = np.sqrt(np.minimum(1, 2 * sg / np.maximum(np.abs(res), 1e-9)))
        if (np.diff(th) > 0).all(): break
    else:
        return None, None, dict(error='fitted curve is not monotonic')
    lo = float(max(130.0, np.percentile(pts[:, 1], 2))); hi = float(pts[:, 0].max())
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


# ----------------------------------------------------------------------------- in-frame (TV) tracker, parallel
def _tv_init(prefix, tfile, regfile, lutfile, box, clip):
    cv2.setNumThreads(1)
    T = np.load(tfile); reg = np.load(regfile); G['lut'] = np.load(lutfile); G['win'] = Win(prefix); G['clip'] = clip
    regd = cv2.dilate(reg.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
    ys, xs = np.nonzero(regd); wy0, wy1, wx0, wx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    wx0 -= wx0 % 2; wx1 += wx1 % 2
    G['sub'] = (box[0] + wx0, box[0] + wx1, box[2] + wy0, box[2] + wy1)
    rw = regd[wy0:wy1, wx0:wx1]; G['mx'] = rw[:, 1:] & rw[:, :-1]; G['my'] = rw[1:] & rw[:-1]
    G['AS'] = np.array([shift(T, dx, dy)[wy0:wy1, wx0:wx1] for dx in DXG for dy in DYG], np.float32)


def _tv_job(t):
    lut = G['lut']; rgb = yuv2rgb(*G['win'].yuv(t, G['sub']))
    p = np.interp(rgb, LV, lut); out = np.empty(len(G['AS']), np.float32)
    for i, a in enumerate(G['AS']):
        J = np.interp(clamp_luma(np.interp(p - a[None], lut, LV), rgb, G['clip']), LV, lut).mean(0)
        gx = (J[:, 1:] - J[:, :-1])[G['mx']]; gy = (J[1:] - J[:-1])[G['my']]
        out[i] = np.sqrt(gx * gx + EPS * EPS).sum() + np.sqrt(gy * gy + EPS * EPS).sum()
    return out


def tv_track(prefix, T, reg, lut, box, clip, work, N, procs):
    """Shift per frame minimising the roughness of the corrected image. Returns (N,2) shifts and (N,2) 'measured' flags."""
    tf, rf, lf = (os.path.join(work, n) for n in ('tv_T.npy', 'tv_reg.npy', 'tv_lut.npy'))
    np.save(tf, T); np.save(rf, reg); np.save(lf, lut)
    with get_context('spawn').Pool(procs, initializer=_tv_init, initargs=(prefix, tf, rf, lf, tuple(int(b) for b in box), clip)) as pool:
        Cs = np.array(pool.map(_tv_job, range(N), chunksize=8)).reshape(N, len(DXG), len(DYG))
    Ca = gaussian_filter1d(Cs, 8, axis=0, mode='nearest')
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


def cmd_calibrate(a):
    t0 = time.time(); info = probe(a.video); problems = check_source(info, a.force)
    W, H = info['width'], info['height']; os.makedirs(a.work, exist_ok=True); os.makedirs(a.profile, exist_ok=True)
    seeds = [tuple(float(v) for v in s.split(',')) for s in a.spot]
    N = info['nb_frames'] or sum(1 for _ in frames(a.video, W, H))
    masks = [seed_mask((H, W), *s) for s in seeds]
    report = dict(source=os.path.basename(a.video), frames=N, untested_source_properties=problems, spots=[], curve=None, track=None, warnings=[])
    # ---- stage A: find each shadow's true extent (it may be much larger than the seed, e.g. a fibre)
    cum = None; clip = None
    for k in range(len(seeds)):
        for grow in range(5):
            rect = window_for(masks[k], W, H); prefix = os.path.join(a.work, f'win{k}')
            cum, ymax, n = extract(a.video, info, [rect], [prefix], N); N = n; clip = float(ymax - 64)
            mw = masks[k][rect[2]:rect[3], rect[0]:rect[1]]
            P = collect_pairs(prefix, mw, cum, a.work, f's{k}c', 260, 1, True, a.procs, clip)
            if P is None or len(good_pairs(P, 14)) < 20:
                P = collect_pairs(prefix, mw, cum, a.work, f's{k}c', 260, 1, False, a.procs, clip)
            if P is None or len(good_pairs(P, 14)) < 20:
                sys.exit(json.dumps(dict(error=f'spot {k}: not enough camera motion to find clean reference frames', spot=seeds[k])))
            idx = good_pairs(P, 14); D = dphi_maps(P, idx, lut_default(), 60, clip - 6)
            T0, cnt = template_median(D, P['meta'][idx, 0].astype(int), np.zeros((N, 2)), mincnt=6)
            sm = cv2.GaussianBlur(np.nan_to_num(T0).astype(np.float32), (0, 0), 2.0)
            bx0, bx1, by0, by1 = P['box']; seedb = mw[by0:by1, bx0:bx1]
            thr = max(0.006, 0.05 * abs(float(sm[seedb].min())))
            nlab, lab, st, cen = cv2.connectedComponentsWithStats((sm < -thr).astype(np.uint8))
            if nlab < 2 or not (lab[seedb] > 0).any():
                sys.exit(json.dumps(dict(error=f'spot {k}: no attenuation found at the seed position', spot=seeds[k], min=float(sm[seedb].min()))))
            j = 1 + int(np.argmax(np.bincount(lab[seedb], minlength=nlab)[1:])); shape = lab == j
            ys, xs = np.nonzero(shape); hb, wb = shape.shape
            touch = dict(left=xs.min() <= 5 and bx0 + rect[0] > 0, right=xs.max() >= wb - 6 and bx1 + rect[0] < W,
                         top=ys.min() <= 5 and by0 + rect[2] > 0, bottom=ys.max() >= hb - 6 and by1 + rect[2] < H)
            shape_abs = np.zeros((H, W), bool); shape_abs[rect[2] + by0:rect[2] + by1, rect[0] + bx0:rect[0] + bx1] = shape
            log(f'spot {k} pass {grow}: extent x {rect[0]+bx0+xs.min()}-{rect[0]+bx0+xs.max()} y {rect[2]+by0+ys.min()}-{rect[2]+by0+ys.max()} '
                f'depth~{sm[shape].min():.3f} touching={[s for s, v in touch.items() if v]}')
            if not any(touch.values()):
                masks[k] = cv2.dilate(shape_abs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(bool); break
            ys, xs = np.nonzero(shape_abs | masks[k]); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            if touch['left']: x0 -= 120
            if touch['right']: x1 += 120
            if touch['top']: y0 -= 60
            if touch['bottom']: y1 += 60
            if x1 - x0 > 520 or y1 - y0 > 300:
                sys.exit(json.dumps(dict(error=f'spot {k}: shadow keeps growing past the size limit; inspect detect_map.png and the scene', spot=seeds[k])))
            g = np.zeros((H, W), bool); g[max(0, y0):min(H, y1 + 1), max(0, x0):min(W, x1 + 1)] = True; masks[k] = g
        else:
            sys.exit(json.dumps(dict(error=f'spot {k}: extent did not converge', spot=seeds[k])))
    # ---- stage B: final windows (one decode for all spots) and full pair sets
    rects = [window_for(m, W, H) for m in masks]; prefixes = [os.path.join(a.work, f'win{k}') for k in range(len(seeds))]
    cum, ymax, N = extract(a.video, info, rects, prefixes, N); clip = float(ymax - 64); np.save(os.path.join(a.work, 'cum.npy'), cum)
    PP = []
    for k in range(len(seeds)):
        mw = masks[k][rects[k][2]:rects[k][3], rects[k][0]:rects[k][1]]
        P = collect_pairs(prefixes[k], mw, cum, a.work, f's{k}', a.max_pairs, 4, False, a.procs, clip)
        if P is None or len(good_pairs(P)) < 40:
            sys.exit(json.dumps(dict(error=f'spot {k}: too few usable reference pairs', pairs=0 if P is None else int(len(good_pairs(P))))))
        np.savez(os.path.join(a.work, f'pairs{k}.npz'), **P); PP.append(P)
        log(f'spot {k}: {len(good_pairs(P))} good pairs of {len(P["meta"])}  ({time.time()-t0:.0f}s)')
    # ---- stage C: joint estimation on the deepest spot: template <-> drift <-> response curve
    def state(k):
        P = PP[k]; idx = good_pairs(P); return P, idx, P['meta'][idx, 0].astype(int)
    lut = lut_default(); S = np.zeros((N, 2)); rel = np.zeros(N, bool)
    depth0 = []
    for k in range(len(seeds)):
        P, idx, tt = state(k); T, _ = template_median(dphi_maps(P, idx, lut, *ANCHOR), tt, S, mincnt=8)
        depth0.append(float(np.nanmin(cv2.GaussianBlur(np.nan_to_num(T).astype(np.float32), (0, 0), 1.5))) if T is not None else 0.0)
    prim = int(np.argmin(depth0)); P, idx, tt = state(prim); bx0, bx1, by0, by1 = P['box']
    seedb = masks[prim][rects[prim][2]:rects[prim][3], rects[prim][0]:rects[prim][1]][by0:by1, bx0:bx1]
    curve = dict(fitted=False, coverage=None, reason=None)
    for rnd in range(3):
        D = dphi_maps(P, idx, lut, *ANCHOR)
        for it in range(2):
            Tm, cnt = template_median(D, tt, S, rel if rel.any() else None)
            if Tm is None: Tm, cnt = template_median(D, tt, np.zeros((N, 2)))
            Tc, reg = clean_template(Tm, seedb)
            S, rel = dense_track(pair_track(D, tt, Tc, reg, N, S), N)
        anchored = ~np.isnan(Tm)
        if depth0[prim] > -0.08:
            curve['reason'] = f'deepest spot only {depth0[prim]:.3f}: too shallow to measure the response curve; BT.709-like default used'; break
        smp = phi_samples(P, idx, tt, np.nan_to_num(Tm).astype(np.float32) * (reg | True), S, anchored & reg, lut)
        if smp is None: curve['reason'] = 'no samples'; break
        new, cov, diag = fit_phi(*smp, clip)
        if new is None: curve['reason'] = diag['error']; break
        dl = float(np.abs(new - lut)[(LV > 130) & (LV < clip)].max()); lut = new
        curve = dict(fitted=True, coverage=[round(cov[0]), round(cov[1])], reason=None, **diag, last_change=round(dl, 4))
        log(f'round {rnd}: template min {np.nanmin(Tm):.4f}, anchored px {int((anchored&reg).sum())}/{int(reg.sum())}, curve change {dl:.4f}')
    # ---- stage D: full-level templates for every spot, drift from pairs (primary), then in-frame tracker
    Dfull = dphi_maps(P, idx, lut, 60, clip - 4)
    for it in range(2):
        Tm, cnt = template_median(Dfull, tt, S, rel if rel.any() else None)
        Tc, reg = clean_template(Tm, seedb)
        ptr = pair_track(Dfull, tt, Tc, reg, N, S); S, rel = dense_track(ptr, N)
    np.save(os.path.join(a.work, 'pair_track.npy'), ptr)
    box_abs = [int(rects[prim][0] + bx0), int(rects[prim][0] + bx1), int(rects[prim][2] + by0), int(rects[prim][2] + by1)]
    tv, tvok, spread = tv_track(prefixes[prim], Tc, reg, lut, box_abs, clip, a.work, N, a.procs)
    np.savez(os.path.join(a.work, 'tv_track.npz'), tv=tv, ok=tvok, spread=spread)
    track, measured = fuse_tracks(S, rel, tv, tvok, N)
    both = rel & tvok[:, 1]
    report['track'] = dict(primary_spot=prim, frames_pair_measured=int(rel.sum()),
                           frames_measured_x=int(measured[:, 0].sum()), frames_measured_y=int(measured[:, 1].sum()),
                           range_x=[round(float(track[:, 0].min()), 2), round(float(track[:, 0].max()), 2)],
                           range_y=[round(float(track[:, 1].min()), 2), round(float(track[:, 1].max()), 2)],
                           pair_vs_inframe_y_std=round(float(np.std((S[:, 1] - tv[:, 1])[both])), 3) if both.sum() > 10 else None,
                           pair_vs_inframe_x_std=round(float(np.std((S[:, 0] - tv[:, 0])[rel & tvok[:, 0]])), 3) if (rel & tvok[:, 0]).sum() > 10 else None)
    lim = float(min(DXG.max(), DYG.max()))
    if np.abs(track).max() >= lim - 0.5:
        report['warnings'].append(f'drift reaches {np.abs(track).max():.1f} px, at the edge of the +-{lim:.0f} px search range: larger drift would go unmeasured (widen DXG/DYG)')
    for ax, nm in ((0, 'x'), (1, 'y')):
        if measured[:, ax].sum() < 0.6 * N:
            report['warnings'].append(f'drift along {nm} was measured on only {int(measured[:,ax].sum())}/{N} frames; held/interpolated elsewhere')
    spots = []
    for k in range(len(seeds)):
        Pk, idxk, ttk = state(k); kb = Pk['box']
        sb = masks[k][rects[k][2]:rects[k][3], rects[k][0]:rects[k][1]][kb[2]:kb[3], kb[0]:kb[1]]
        Tk, cntk = template_median(dphi_maps(Pk, idxk, lut, 60, clip - 4), ttk, track)
        Tck, regk = clean_template(Tk, sb)
        if Tck is None:
            report['warnings'].append(f'spot {k}: no shadow left after cleaning; skipped'); continue
        ys, xs = np.nonzero(Tck < 0)
        ab = [int(rects[k][0] + kb[0]), int(rects[k][0] + kb[1]), int(rects[k][2] + kb[2]), int(rects[k][2] + kb[3])]
        np.save(os.path.join(a.profile, f'spot{k}.npy'), Tck)
        spots.append(dict(id=k, box=ab, template=f'spot{k}.npy', depth=round(float(Tck.min()), 4), area_px=int((Tck < 0).sum()),
                          extent=[int(ab[0] + xs.min()), int(ab[0] + xs.max()), int(ab[2] + ys.min()), int(ab[2] + ys.max())],
                          attenuation_pct_midtone=round(100 * (1 - math.exp(float(Tck.min()))), 1), pairs=int(len(idxk)),
                          primary=k == prim))
    report['spots'] = spots; report['curve'] = curve
    if not curve['fitted']: report['warnings'].append('response curve not fitted: ' + str(curve['reason']))
    np.save(os.path.join(a.profile, 'lut.npy'), lut)
    os.makedirs(os.path.join(a.profile, 'tracks'), exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    np.save(os.path.join(a.profile, 'tracks', stem + '.npy'), track)
    json.dump(dict(version=1, created=time.strftime('%Y-%m-%d %H:%M:%S'), source=info | dict(file=os.path.basename(a.video)), clip=clip,
                   curve=curve, spots=spots, primary=prim, track_measured=dict(x=int(measured[:, 0].sum()), y=int(measured[:, 1].sum()), frames=N)),
              open(os.path.join(a.profile, 'profile.json'), 'w'), indent=1, ensure_ascii=False)
    report['seconds'] = round(time.time() - t0)
    print(json.dumps(report, ensure_ascii=False, indent=1))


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
    tv, ok, spread = tv_track(prefix, prim['T'], reg, pr['lut'], prim['box'], pr['clip'], a.work, N, a.procs)
    tr, measured = fuse_tracks(np.zeros((N, 2)), np.zeros(N, bool), tv, ok, N)
    log(f'in-frame tracking only: drift measured on x {int(measured[:,0].sum())}/{N} frames, y {int(measured[:,1].sum())}/{N} frames')
    if getattr(a, 'save_track', None): np.save(a.save_track, tr)
    else:
        os.makedirs(os.path.dirname(tf), exist_ok=True); np.save(tf if not os.path.exists(tf) else tf.replace('.npy', '.inframe.npy'), tr)
    return tr, 'in-frame'


def correct_frame(Y, U, V, pr, dx, dy):
    """In-place correction of full-frame uint16 planes."""
    for s in pr['spots']:
        x0, x1, y0, y1 = s['box']
        y = Y[y0:y1, x0:x1].astype(np.float32); u4 = up422(U[y0:y1, x0 // 2:x1 // 2].astype(np.float32)); v4 = up422(V[y0:y1, x0 // 2:x1 // 2].astype(np.float32))
        rgb = yuv2rgb(y, u4, v4); am = shift(s['T'], dx, dy); m = am < 0
        yc, uc, vc = rgb2yuv(correct_rgb(rgb, am, pr['lut'], pr['clip']))
        k = np.array([[0.25, 0.5, 0.25]], np.float32)
        du = cv2.filter2D(np.where(m, uc - u4, 0).astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0::2]
        dv = cv2.filter2D(np.where(m, vc - v4, 0).astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)[:, 0::2]
        Y[y0:y1, x0:x1] = np.where(m, np.clip(np.rint(yc), 0, 1023), y).astype(np.uint16)
        U[y0:y1, x0 // 2:x1 // 2] = np.clip(np.rint(U[y0:y1, x0 // 2:x1 // 2] + du), 0, 1023).astype(np.uint16)
        V[y0:y1, x0 // 2:x1 // 2] = np.clip(np.rint(V[y0:y1, x0 // 2:x1 // 2] + dv), 0, 1023).astype(np.uint16)


def cmd_apply(a):
    if os.path.abspath(a.output) == os.path.abspath(a.video): sys.exit('output must not overwrite the source')
    info = probe(a.video); check_source(info, a.force); pr = load_profile(a.profile); W, H = info['width'], info['height']
    if (pr['source']['width'], pr['source']['height']) != (W, H): sys.exit('profile was calibrated at a different resolution')
    N = info['nb_frames'] or sum(1 for _ in frames(a.video, W, H))
    track, how = get_track(a, pr, info, N)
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
        correct_frame(Yf, Uf, Vf, pr, *track[n]); enc.stdin.write(b.tobytes()); n += 1
    enc.stdin.close(); rc = enc.wait()
    out = probe(a.output) if rc == 0 and os.path.exists(a.output) else None
    print(json.dumps(dict(output=a.output, encoder_exit=rc, frames_written=n, track_source=how,
                          output_frames=out and out['nb_frames'], output_audio=out and out['audio'], source_audio=info['audio'],
                          metadata_track_dropped=True), ensure_ascii=False, indent=1))
    if rc != 0: sys.exit(1)


# ----------------------------------------------------------------------------- verify
def cmd_verify(a):
    info = probe(a.video); pr = load_profile(a.profile); W, H = info['width'], info['height']; clip = pr['clip']; lut = pr['lut']
    stem = os.path.splitext(os.path.basename(a.video))[0]
    track = np.load(a.track) if a.track else np.load(os.path.join(a.profile, 'tracks', stem + '.npy'))
    N = len(track); rep = dict(spots=[], levels=None, encode=None, flags=[], sheets=[], unverified=[])
    lev_c, lev_corr, lev_o = [], [], []
    for s in pr['spots']:
        k = s['id']; pf = os.path.join(a.work, f'pairs{k}.npz'); T = s['T']
        entry = dict(id=k, segments=[], pairs=None)
        if not os.path.exists(pf):
            rep['unverified'].append(f'spot {k}: no reference pairs in the work dir (clip not calibrated here) - objective check not possible')
            rep['spots'].append(entry); continue
        P = dict(np.load(pf)); idx = good_pairs(P, 8); tt = P['meta'][idx, 0].astype(int); entry['pairs'] = int(len(idx))
        inreg = cv2.dilate((T < -0.01).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        core = T < 0.3 * T.min()
        outreg = ~cv2.dilate((T < 0).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        nseg = max(1, min(8, N // 60)); edges = np.linspace(0, N, nseg + 1).astype(int)
        import warnings
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = np.nonzero((tt >= lo) & (tt < hi))[0]
            seg = dict(frames=[int(lo), int(hi)], pairs=int(len(sel)), after_core=None, before_core=None, after_p95=None, noise_floor=None, flag=None)
            if len(sel) < 8:
                rep['unverified'].append(f'spot {k}: frames {lo}-{hi} have {len(sel)} reference pairs - not objectively verified, check the sheet')
                entry['segments'].append(seg); continue
            R, R0 = [], []
            for n in sel[::max(1, len(sel) // 150)]:
                cr, orr = pair_rgb(P, idx[n], lut); am = shift(T, *track[tt[n]])
                corr = correct_rgb(orr, am, lut, clip); ok = P['valid'][idx[n]] & (cr.max(0) < clip - 4)
                w = np.array([0.2126, 0.7152, 0.0722], np.float32)[:, None, None]
                yc, y0_, yr = (corr * w).sum(0), (orr * w).sum(0), (cr * w).sum(0)
                R.append(np.where(ok, yc - yr, np.nan)); R0.append(np.where(ok, y0_ - yr, np.nan))
                # The level table checks the response curve, so it uses flat pixels only. On an edge the residual is
                # sub-pixel alignment error times the edge contrast (tens of codes either way), and a level bin that
                # holds mostly edge pixels (920-935 on the first clip: 92 % text edges) reads several codes off for
                # that reason alone.
                gy_, gx_ = np.gradient(yr)
                deep = ok & (np.hypot(gx_, gy_) < FLAT_GRAD) & (am < min(-0.03, 0.35 * T.min()))
                if deep.any():
                    lev_c.append(yr[deep]); lev_corr.append(yc[deep]); lev_o.append(y0_[deep])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); M = np.nanmedian(np.array(R), 0); M0 = np.nanmedian(np.array(R0), 0)
            floor = float(np.nanmedian(np.abs(M[outreg]))); ac = float(np.nanmedian(M[core])); bc = float(np.nanmedian(M0[core]))
            seg.update(after_core=round(ac, 2), before_core=round(bc, 2), after_p95=round(float(np.nanpercentile(np.abs(M[inreg]), 95)), 2),
                       noise_floor=round(floor, 2), flag=bool(abs(ac) > max(2.0, 3 * floor)))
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
    outf = iter(frames(a.output, W, H)) if a.output and os.path.exists(a.output) else None
    tiles = {s['id']: [] for s in pr['spots']}; enc = []
    for n, (buf, Y, U, V) in enumerate(frames(a.video, W, H)):
        if n >= N: break
        o = next(outf, None) if outf else None
        if n not in want: continue
        b = buf.copy(); Yf = b[:W * H].reshape(H, W); Uf = b[W * H:W * H + (W // 2) * H].reshape(H, W // 2); Vf = b[W * H + (W // 2) * H:].reshape(H, W // 2)
        correct_frame(Yf, Uf, Vf, pr, *track[n])
        for s in pr['spots']:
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
    p.add_argument('--max-pairs', type=int, default=1600); p.set_defaults(f=cmd_calibrate)
    p = sub.add_parser('apply', help='render the corrected video'); common(p)
    p.add_argument('-o', '--output', required=True); p.add_argument('--crf', type=int, default=10); p.add_argument('--preset', default='slow')
    p.add_argument('--retrack', action='store_true', help='ignore a stored track and use the in-frame tracker'); p.add_argument('--save-track')
    p.set_defaults(f=cmd_apply)
    p = sub.add_parser('verify', help='objective residual report + before/after sheets'); common(p)
    p.add_argument('--output', help='rendered file to check'); p.add_argument('--track'); p.add_argument('--sheet-frames', type=int, default=8)
    p.set_defaults(f=cmd_verify)
    a = ap.parse_args(); a.f(a)


if __name__ == '__main__':
    main()
