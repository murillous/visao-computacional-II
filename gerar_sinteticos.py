#!/usr/bin/env python
"""Gera cabecas de parafuso SINTETICAS em vista de topo (Fenda / Phillips / Allen).

Renderizador procedural (NumPy + OpenCV): campo de altura da cabeca + recesso,
normais por gradiente, iluminacao com sombra projetada, textura metalica,
fundo variado e efeitos de camera. Saida: 224x224 JPEG em
dataset_v2_bruto/<Classe>/sintetico/<classe>_sint_<n>_<luz>_<dist>.jpg

Uso:
    python gerar_sinteticos.py                  # 600 por classe, seed 0
    python gerar_sinteticos.py --n 50 --seed 3  # teste rapido
    python gerar_sinteticos.py --sheets-only    # so refaz folhas de contato/figura
"""
import argparse
import glob
import math
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

W = 448      # resolucao interna (supersampling 2x)
OUT = 224    # resolucao final (entrada do Teachable Machine)
ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "dataset_v2_bruto"
BG_DIR = ROOT / "dataset_bruto" / "Background"
CLASSES = ["Fenda", "Phillips", "Allen"]
LUZES = ["escuro", "normal", "claro"]

YY, XX = np.mgrid[0:W, 0:W].astype(np.float32)


# ----------------------------------------------------------------- utilidades
def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def snoise(rng, cells, size=W):
    a = rng.random((cells, cells)).astype(np.float32)
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_CUBIC)


def fbm(rng, size=W, octs=(3, 6, 12, 24, 48), decay=0.55):
    out = np.zeros((size, size), np.float32)
    amp, tot = 1.0, 0.0
    for s in octs:
        out += amp * snoise(rng, s, size)
        tot += amp
        amp *= decay
    return out / tot


def line_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    c = length // 2
    dx, dy = math.cos(angle) * c, math.sin(angle) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k / max(k.sum(), 1e-6)


def shift(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------- fundos
_BGFILES = None


def bg_files():
    global _BGFILES
    if _BGFILES is None:
        fs = []
        for ext in ("jpg", "jpeg", "png", "webp"):
            fs += glob.glob(str(BG_DIR / "**" / f"*.{ext}"), recursive=True)
        _BGFILES = sorted(fs)
    return _BGFILES


def load_bg_crop(rng):
    fs = bg_files()
    for _ in range(5):
        p = fs[rng.integers(len(fs))]
        try:
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            im = None
        if im is None or min(im.shape[:2]) < 64:
            continue
        h, w = im.shape[:2]
        s = int(min(h, w) * rng.uniform(0.25, 1.0))
        y0 = rng.integers(0, h - s + 1)
        x0 = rng.integers(0, w - s + 1)
        c = im[y0:y0 + s, x0:x0 + s]
        c = cv2.resize(c, (W, W), interpolation=cv2.INTER_AREA if s > W else cv2.INTER_CUBIC)
        if rng.random() < 0.5:
            c = cv2.flip(c, 1)
        c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        if rng.random() < 0.6:
            c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1, 5))
        return c
    return None


def rand_color(rng):
    if rng.random() < 0.45:
        g = rng.uniform(0.05, 0.95)
        return np.array([g, g, g], np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(30, 160), rng.integers(40, 230)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32) / 255


def make_bg(rng):
    kinds = ["plain", "grad", "wood", "noise", "table", "mat", "file"]
    p = np.array([.12, .12, .16, .12, .10, .06, .32 if bg_files() else 0.0])
    kind = rng.choice(kinds, p=p / p.sum())
    if kind == "plain":
        bg = np.ones((W, W, 3), np.float32) * rand_color(rng)
        bg *= (1 + (fbm(rng) - .5) * rng.uniform(0.02, 0.2))[..., None]
    elif kind == "grad":
        a = rng.uniform(0, 2 * math.pi)
        t = ((XX - W / 2) * math.cos(a) + (YY - W / 2) * math.sin(a)) / W + 0.5
        g0, g1 = rng.uniform(0.05, 0.95, 2)
        bg = (g0 + (g1 - g0) * t)[..., None] * np.ones(3, np.float32)
        bg *= (1 + (fbm(rng) - .5) * 0.08)[..., None]
    elif kind == "wood":
        a = rng.uniform(0, math.pi)
        yr = -(XX - W / 2) * math.sin(a) + (YY - W / 2) * math.cos(a)
        warp = fbm(rng, octs=(2, 4, 8, 16)) * rng.uniform(2, 6)
        grain = 0.5 + 0.5 * np.sin(2 * math.pi * (yr / rng.uniform(12, 50) + warp))
        grain = grain * 0.6 + fbm(rng, octs=(6, 24, 96)) * 0.4
        tone = rng.uniform(0.35, 1.0)
        c1 = np.array([0.80, 0.58, 0.36]) * tone * rng.uniform(.85, 1.1, 3)
        c2 = np.array([0.50, 0.32, 0.17]) * tone * rng.uniform(.85, 1.1, 3)
        if rng.random() < 0.2:  # madeira clara/acinzentada
            c1 = np.array([0.82, 0.78, 0.70]) * tone
            c2 = np.array([0.62, 0.57, 0.50]) * tone
        bg = (c1 + (c2 - c1) * grain[..., None]).astype(np.float32)
    elif kind == "noise":
        c0, c1 = rand_color(rng), rand_color(rng)
        n = fbm(rng, octs=(2, 4, 8, 16))
        n = np.clip((n - n.mean()) * rng.uniform(1.5, 4) + 0.5, 0, 1)
        bg = c0 + (c1 - c0) * n[..., None]
    elif kind == "table":
        base = rand_color(rng) * 0.6 + 0.3
        n = fbm(rng, octs=(8, 32, 96, 200), decay=0.8)
        bg = base * (0.75 + 0.5 * n)[..., None]
        bg = bg.astype(np.float32)
    elif kind == "mat":
        base = np.array([[0.1, 0.4, 0.25], [0.15, 0.3, 0.5], [0.12, 0.12, 0.13]][rng.integers(3)], np.float32)
        step = int(rng.integers(30, 70))
        gr = ((XX.astype(int) % step < 2) | (YY.astype(int) % step < 2)).astype(np.float32)
        bg = base * (1 + 0.4 * gr[..., None]) * (0.9 + 0.2 * fbm(rng))[..., None]
    else:
        bg = load_bg_crop(rng)
        if bg is None:
            bg = np.ones((W, W, 3), np.float32) * 0.5
    bg = bg.astype(np.float32)
    if rng.random() < 0.35:  # fundo fora de foco
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(2, 7))
    return np.clip(bg, 0, 1)


# ------------------------------------------------------------------- materiais
MATERIALS = {
    "zinco": ((0.74, 0.76, 0.78), 0.8, 1.0),
    "aco": ((0.52, 0.54, 0.57), 0.9, 1.0),
    "inox": ((0.78, 0.79, 0.80), 0.7, 1.1),
    "oxido_preto": ((0.15, 0.15, 0.16), 1.5, 1.6),
    "latao": ((0.80, 0.62, 0.27), 0.8, 1.0),
    "zinco_amarelo": ((0.80, 0.68, 0.30), 0.8, 1.0),
    "bronze_escuro": ((0.34, 0.24, 0.14), 1.0, 1.2),
}
MAT_P = np.array([.22, .18, .12, .18, .12, .10, .08])


# ------------------------------------------------------------------- recessos
def recess_depth(rng, cls, p):
    """Retorna (D, extra) com D = profundidade (unidades de R) no referencial local."""
    R_px = p["R"]
    q, pp = p["q"], p["p"]
    e = 1.4  # largura da parede em px
    if cls == "Fenda":
        hw = rng.uniform(0.10, 0.20)
        L = rng.uniform(1.08, 1.25) if rng.random() < 0.6 else rng.uniform(0.82, 0.95)
        dep = rng.uniform(0.12, 0.25)
        dq = np.clip((hw - np.abs(q)) * R_px / e, 0, 1)
        dp = np.clip((L - np.abs(pp)) * R_px / e, 0, 1)
        floor = 1 - 0.3 * (q / hw) ** 2
        D = dep * dq * dp * np.clip(floor, 0.5, 1)
        p["info"] = f"hw={hw:.2f} L={L:.2f}"
    elif cls == "Phillips":
        we = rng.uniform(0.12, 0.19)
        wc = we * rng.uniform(0.72, 0.92)
        L = rng.uniform(0.45, 0.70)
        dep = rng.uniform(0.16, 0.30)

        def arm(a, b):
            t = np.abs(a)
            wt = wc + (we - wc) * np.clip(t / L, 0, 1)
            m = np.clip((wt - np.abs(b)) * R_px / e, 0, 1) * np.clip((L - t) * R_px / e, 0, 1)
            return m * dep * (1 - 0.55 * np.clip(t / L, 0, 1))
        D = np.maximum(arm(pp, q), arm(q, pp))
        rho = np.sqrt(pp ** 2 + q ** 2)
        D = D + 0.45 * dep * np.clip(1 - rho / (1.25 * wc), 0, 1) * (D > 0)
        p["info"] = f"we={we:.2f} wc={wc:.2f} L={L:.2f}"
    else:  # Allen
        a = rng.uniform(0.30, 0.55)
        dep = rng.uniform(0.22, 0.40)
        hexn = np.zeros_like(q)
        for k in range(3):
            ang = k * math.pi / 3
            hexn = np.maximum(hexn, np.abs(pp * math.cos(ang) + q * math.sin(ang)))
        hexn = hexn / a
        edge = np.clip((1 - hexn) * a * R_px / e, 0, 1)
        D = dep * (0.8 + 0.2 * (1 - np.clip(hexn, 0, 1))) * edge
        p["info"] = f"a={a:.2f}"
        p["dep"] = dep
    p["dep"] = dep
    return D.astype(np.float32)


# --------------------------------------------------------------------- cabeca
def render_head(rng, cls, bg, f):
    asp = rng.uniform(0.85, 1.0)
    R = f * W / 2
    maxoff = (1 - f) / 2 * W + 0.015 * W
    cx = W / 2 + rng.uniform(-1, 1) * maxoff
    cy = W / 2 + rng.uniform(-1, 1) * maxoff
    phi = rng.uniform(0, math.pi)
    dx, dy = XX - cx, YY - cy
    c, s = math.cos(phi), math.sin(phi)
    u = (c * dx + s * dy) / R
    v = (-s * dx + c * dy) / (R * asp)
    r = np.sqrt(u * u + v * v)
    mask = np.clip((1 - r) * R * asp / 1.5 + 0.5, 0, 1).astype(np.float32)

    # recesso (rotacao aleatoria 0-360)
    th = rng.uniform(0, 2 * math.pi)
    ct, st = math.cos(th), math.sin(th)
    P = {"R": R * asp, "p": ct * u + st * v, "q": -st * u + ct * v}
    D = recess_depth(rng, cls, P)
    dep = P["dep"]
    D = cv2.GaussianBlur(D, (0, 0), 1.3)

    # perfil da cabeca
    rc = np.minimum(r, 1.0)
    kind = rng.choice(["flat", "pan", "dome"], p=[.35, .4, .25])
    dome = {"flat": rng.uniform(0.03, 0.08), "pan": rng.uniform(0.10, 0.20),
            "dome": rng.uniform(0.25, 0.40)}[kind]
    rb = rng.uniform(0.80, 0.92)
    bev = rng.uniform(0.08, 0.28)
    z = dome * (1 - rc ** 2) - bev * sm(rc, rb, 1.0) ** 1.5
    z = z + 0.012 * (fbm(rng, octs=(2, 4, 8)) - 0.5) * 6
    z = z - D
    # knurl no aro (parafuso de cabeca cilindrica)
    knurl = cls == "Allen" and rng.random() < 0.3
    if knurl:
        ang = np.arctan2(v, u)
        nt = int(rng.integers(36, 80))
        ring = sm(r, 0.90, 0.93) * (1 - sm(r, 0.975, 0.99))
        z = z + 0.012 * ring * (np.sin(nt * ang) > 0)

    # iluminacao
    az = rng.uniform(0, 2 * math.pi)
    el = math.radians(rng.uniform(35, 78))
    L = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], np.float32)
    gy, gx = np.gradient(z)
    sx, sy = gx * R * asp, gy * R * asp
    nz = 1 / np.sqrt(1 + sx * sx + sy * sy)
    nx, ny = -sx * nz, -sy * nz
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    Hh = L + np.array([0, 0, 1], np.float32)
    Hh = Hh / np.linalg.norm(Hh)
    spec1 = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1) ** rng.uniform(25, 140)
    az2 = rng.uniform(0, 2 * math.pi)
    L2 = np.array([math.cos(az2) * .6, math.sin(az2) * .6, .8], np.float32)
    H2 = L2 + np.array([0, 0, 1], np.float32)
    H2 = H2 / np.linalg.norm(H2)
    spec2 = np.clip(nx * H2[0] + ny * H2[1] + nz * H2[2], 0, 1) ** rng.uniform(10, 40)
    ea = rng.uniform(0, 2 * math.pi)
    env = 0.5 + 0.5 * np.clip(nx * math.cos(ea) + ny * math.sin(ea), -1, 1) * 1.6

    # sombra projetada no heightfield (principalmente dentro do recesso)
    tanel = math.tan(el)
    occ = np.zeros_like(z)
    lxy = (math.cos(az), math.sin(az))
    for d in (3, 6, 10, 15, 22, 30):
        dpx = d * R / 150
        zs = shift(z, -lxy[0] * dpx, -lxy[1] * dpx)
        occ = np.maximum(occ, zs - z - (dpx / R) * tanel)
    shadow = cv2.GaussianBlur(np.clip(occ * 40, 0, 1), (0, 0), 1.0)

    # material
    name = rng.choice(list(MATERIALS), p=MAT_P)
    base, ks, ke = MATERIALS[name]
    base = np.array(base, np.float32) * rng.uniform(0.92, 1.08, 3).astype(np.float32)
    base = np.clip(base, 0, 1)
    amb = rng.uniform(0.28, 0.42)
    kd = rng.uniform(0.6, 0.9)
    lit = amb + kd * diff * (1 - 0.85 * shadow)
    shade = lit * (0.7 + 0.5 * env * ke)

    # textura: aneis de usinagem / escovado / granulado
    tex = np.ones_like(z)
    if rng.random() < 0.6:
        per = rng.uniform(3, 9)
        tex += rng.uniform(0.02, 0.07) * np.sin(r * R / per * 2 * math.pi / 1.0 + rng.uniform(0, 6)) \
            * (0.5 + fbm(rng, octs=(4, 16)))
    if rng.random() < 0.5:
        n = rng.random((W, W)).astype(np.float32)
        n = cv2.filter2D(n, -1, line_kernel(int(rng.integers(9, 25)) | 1, rng.uniform(0, math.pi)))
        tex += (n - 0.5) * rng.uniform(0.2, 0.6)
    tex += (rng.random((W, W)).astype(np.float32) - 0.5) * rng.uniform(0.03, 0.1)
    # sujeira
    if rng.random() < 0.25:
        dirt = sm(fbm(rng, octs=(3, 8, 20)), rng.uniform(0.58, 0.68), 0.78)
        tex *= 1 - rng.uniform(0.1, 0.25) * dirt
    # riscos
    if rng.random() < 0.45:
        sc = np.zeros((W, W), np.float32)
        for _ in range(int(rng.integers(1, 6))):
            a = rng.uniform(0, 2 * math.pi)
            l0 = rng.uniform(0.2, 0.9) * R
            ox, oy = cx + rng.uniform(-.5, .5) * R, cy + rng.uniform(-.5, .5) * R
            cv2.line(sc, (int(ox), int(oy)), (int(ox + l0 * math.cos(a)), int(oy + l0 * math.sin(a))),
                     float(rng.choice([-1, 1])), 1)
        sc = cv2.GaussianBlur(sc, (0, 0), 0.7)
        tex += sc * rng.uniform(0.1, 0.3)

    col = base[None, None, :] * (shade * tex)[..., None]
    spec = (ks * rng.uniform(0.5, 1.0) * spec1 + rng.uniform(0.1, 0.4) * ks * spec2) * (1 - shadow)
    col = col + spec[..., None] * (0.55 + 0.45 * base)[None, None, :]
    Dn = D / max(dep, 1e-6)
    ao = 1 - rng.uniform(0.5, 0.75) * np.clip(Dn, 0, 1) ** 0.7
    col = col * ao[..., None]
    col = col * (1 - 0.35 * sm(r, 0.95, 1.0))[..., None]   # borda escura
    col = np.clip(col, 0, 1)

    # sombra projetada no fundo + folga em volta da cabeca
    shm = shift(mask, -lxy[0] * R * rng.uniform(0.03, 0.09), -lxy[1] * R * rng.uniform(0.03, 0.09))
    shm = cv2.GaussianBlur(shm, (0, 0), R * rng.uniform(0.03, 0.08))
    out_bg = bg * (1 - rng.uniform(0.25, 0.6) * shm * (1 - mask))[..., None]
    if rng.random() < 0.3:
        gap = sm(r, 1.0, 1.02) * (1 - sm(r, 1.03, 1.10))
        out_bg = out_bg * (1 - rng.uniform(0.2, 0.5) * gap)[..., None]
    img = out_bg * (1 - mask[..., None]) + col * mask[..., None]
    return img, dict(mat=name, kind=kind, info=P["info"], knurl=knurl)


# --------------------------------------------------------------------- camera
def camera(rng, img, luz):
    img = cv2.resize(img, (OUT, OUT), interpolation=cv2.INTER_AREA)
    t = rng.uniform(-0.12, 0.12)
    img = img * np.array([1 + t, 1, 1 - t], np.float32)
    if luz == "escuro":
        expo, gam = rng.uniform(0.3, 0.6), rng.uniform(1.1, 1.5)
    elif luz == "claro":
        expo, gam = rng.uniform(1.3, 1.9), rng.uniform(0.6, 0.9)
    else:
        expo, gam = rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1)
    ctr = rng.uniform(0.75, 1.25)
    img = np.clip((img - 0.5) * ctr + 0.5, 0, 1)
    img = np.clip(img, 0, 1) ** gam
    img = np.clip(img * expo, 0, 1)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.5))
    if rng.random() < 0.12:
        img = cv2.filter2D(img, -1, line_kernel(int(rng.integers(3, 9)) | 1, rng.uniform(0, math.pi)))
    phone = rng.random() < 0.08
    if phone:
        yy, xx = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
        sub = np.ones((OUT, OUT, 3), np.float32)
        amp = rng.uniform(0.06, 0.15)
        for ch in range(3):
            sub[:, :, ch] *= 1 + amp * (((np.arange(OUT) + ch) % 3 == 0)[None, :] * 2 - 1)
        a = rng.uniform(0, math.pi)
        fr = rng.uniform(0.04, 0.2)
        mo = 1 + rng.uniform(0.03, 0.08) * np.sin(2 * math.pi * fr * (xx * math.cos(a) + yy * math.sin(a)))
        img = img * sub * mo[..., None]
        a2 = rng.uniform(0, math.pi)
        d = ((xx - OUT / 2) * math.cos(a2) + (yy - OUT / 2) * math.sin(a2) - rng.uniform(-60, 60)) / rng.uniform(8, 30)
        img = img + rng.uniform(0.1, 0.3) * np.exp(-d * d)[..., None]
    sig = rng.uniform(0.005, 0.04)
    img = img + rng.normal(0, sig, (OUT, OUT, 1)).astype(np.float32) + \
        rng.normal(0, sig * 0.5, (OUT, OUT, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
    rr = ((xx - OUT / 2) ** 2 + (yy - OUT / 2) ** 2) / (OUT / 2) ** 2
    img = img * (1 - rng.uniform(0, 0.45) * rr / 2)[..., None]
    return np.clip(img, 0, 1), phone


# ------------------------------------------------------------------- geracao
def gen_one(args):
    cls, i, seed, outdir = args
    rng = np.random.default_rng([seed, CLASSES.index(cls), i])
    f = rng.uniform(0.55, 0.95)
    dist = "longe" if f < 0.68 else ("medio" if f < 0.82 else "perto")
    luz = LUZES[rng.integers(3)]
    bg = make_bg(rng)
    img, meta = render_head(rng, cls, bg, f)
    img, phone = camera(rng, img, luz)
    q = int(rng.integers(50, 96))
    bgr = cv2.cvtColor((img * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    name = f"{cls.lower()}_sint_{i:04d}_{luz}_{dist}.jpg"
    (Path(outdir) / name).write_bytes(buf.tobytes())
    return name


def contact_sheet(cls, nrow=6, tile=192, seed=0):
    d = OUT_ROOT / cls / "sintetico"
    fs = sorted(d.glob("*.jpg"))
    if not fs:
        return None
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(fs))[:nrow * nrow]
    sheet = np.zeros((nrow * tile, nrow * tile, 3), np.uint8)
    for k, j in enumerate(pick):
        im = cv2.imdecode(np.fromfile(str(fs[j]), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (tile, tile))
        ry, rx = divmod(k, nrow)
        sheet[ry * tile:(ry + 1) * tile, rx * tile:(rx + 1) * tile] = im
    od = OUT_ROOT / "_contact_sheets_sint"
    od.mkdir(parents=True, exist_ok=True)
    p = od / f"{cls}.jpg"
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(p))
    return p


def figure_report(seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed + 1)
    fig, axes = plt.subplots(3, 6, figsize=(13, 7))
    for ri, cls in enumerate(CLASSES):
        fs = sorted((OUT_ROOT / cls / "sintetico").glob("*.jpg"))
        pick = rng.permutation(len(fs))[:6]
        for ci in range(6):
            ax = axes[ri, ci]
            ax.axis("off")
            if ci < len(pick):
                im = cv2.imdecode(np.fromfile(str(fs[pick[ci]]), np.uint8), cv2.IMREAD_COLOR)
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{cls} (sintetico)", fontsize=9)
    fig.suptitle("Amostras do dataset sintetico (vista de topo)")
    fig.tight_layout()
    (ROOT / "resultados").mkdir(exist_ok=True)
    fig.savefig(ROOT / "resultados" / "amostras_sinteticas.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="imagens por classe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--sheets-only", action="store_true")
    a = ap.parse_args()
    if not a.sheets_only:
        tasks = []
        for cls in CLASSES:
            d = OUT_ROOT / cls / "sintetico"
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob(f"{cls.lower()}_sint_*.jpg"):
                old.unlink()
            tasks += [(cls, i, a.seed, str(d)) for i in range(a.n)]
        with Pool(a.jobs) as pool:
            for k, _ in enumerate(pool.imap_unordered(gen_one, tasks, chunksize=8)):
                if (k + 1) % 300 == 0:
                    print(f"{k + 1}/{len(tasks)}", flush=True)
    for cls in CLASSES:
        print(contact_sheet(cls, seed=a.seed))
    figure_report(a.seed)
    print("ok")


if __name__ == "__main__":
    main()
