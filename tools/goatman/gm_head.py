import numpy as np, math
from gm_core import *

PAL = {'bone': '#cfc4a9', 'boneHi': '#efe6cf', 'boneDk': '#9c8f76', 'skin': '#c9bda2', 'skinDk': '#8d8168', 'skinHi': '#e6dcc2',
       'hide': '#4a3a2a', 'hide2': '#6b5539', 'dark': '#080609', 'ember': '#ffd23f', 'blood': '#5c0a10', 'bloodDk': '#260305',
       'bloodWet': '#8d1219', 'gore': '#7c2a2e', 'gore2': '#47101a', 'gut': '#a0565c', 'claw': '#1d1813'}
BASE = {k: hexc(v) for k, v in PAL.items()}

def paint(part, rgb):
    """Set vertex colours so that material_base * vc == rgb (real target colour)."""
    rgb = np.asarray(rgb, float)
    if rgb.ndim == 1: rgb = np.tile(rgb, (len(part.v), 1))
    part.c = np.clip(rgb / BASE[part.mat], 0, 1.0)
    return part

# --------------------------------------------------------------- head frame
HSC = 1.12; HEAD_O = np.array([0, 1.79, .06]); PITCH = math.radians(12)
_c, _s = math.cos(PITCH), math.sin(PITCH)
RX = np.array([[1, 0, 0], [0, _c, -_s], [0, _s, _c]])
def L2W(p):
    return HEAD_O + (np.asarray(p, float) * HSC) @ RX.T

ZS_C = [-.13, -.115, -.09, -.06, -.02, .02, .06, .10, .14, .18, .22, .25, .275, .29]
W_C = [0, .045, .085, .108, .118, .108, .086, .064, .050, .043, .040, .036, .028, 0]
HU_C = [0, .05, .095, .12, .13, .122, .105, .09, .08, .07, .062, .052, .036, 0]
HD_C = [0, .04, .07, .09, .10, .10, .092, .08, .07, .06, .052, .04, .028, 0]
def prof(z, arr): return np.interp(z, ZS_C, arr)

def build_head():
    parts = []
    nz, K = 62, 72
    zs = np.linspace(-.13, .29, nz)
    th = np.linspace(0, 2 * np.pi, K, endpoint=False)
    S = np.zeros((nz, K, 3))
    e = 2.3
    for i, z in enumerate(zs):
        w, hu, hd = prof(z, W_C), prof(z, HU_C), prof(z, HD_C)
        c, s = np.cos(th), np.sin(th)
        S[i, :, 0] = w * np.sign(c) * np.abs(c) ** (2 / e)
        S[i, :, 1] = np.where(s > 0, hu, hd) * np.sign(s) * np.abs(s) ** (2 / e)
        S[i, :, 2] = z
    skull = loft(S, 'skinHi', cap0=True, cap1=True, bone='head')
    nv = nz * K
    P = skull.v[:nv].copy()
    Nn = vertex_normals(skull.v, skull.f)[:nv]
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    D = np.zeros(nv)           # displacement along normal
    dark = np.zeros(nv)        # cavity darkness
    rim = np.zeros(nv)         # red rim
    def g(cx, cy, cz, sig): return np.exp(-(((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * sig * sig)))
    for sx, depth in ((-1, .040), (1, .056)):
        gs = g(sx * .09, .05, .022, .036)
        D -= depth * gs; dark += smooth(.55, .95, gs) * (1 if sx > 0 else .35); rim += smooth(.12, .5, gs) * (1 - smooth(.5, .8, gs))
        D += .007 * g(sx * .086, .088, .03, .028)            # brow
        D += .006 * g(sx * .098, -.005, .075, .03)           # cheekbone
        D -= .010 * g(sx * .06, -.005, .11, .03)             # sunken cheek
        for nx in (sx * .02,):
            gn = g(nx, -.012, .283, .012); D -= .012 * gn; dark += smooth(.4, .9, gn)    # nostril
    top = (y > 0)
    D += top * .008 * np.exp(-(x / .024) ** 2) * smooth(.04, .12, z) * (1 - smooth(.24, .29, z))   # nasal ridge
    D += .006 * g(0, .12, -.03, .05)                         # forehead dome
    xc = .006 * np.sin(z * 85) + .004 * np.sin(z * 190 + 1)
    crack = top * np.exp(-((x - xc) / .0038) ** 2) * smooth(-.075, -.05, z) * (1 - smooth(.07, .105, z))
    D -= .0045 * crack; dark += crack * .9
    nse = fbm(P, 3, 40, 3)
    D += .0025 * (nse - .5)
    P = P + Nn * D[:, None]
    skull.v[:nv] = P
    # colours --------------------------------------------------------
    base = np.array([.93, .92, .87])
    grime = 1.35 * fbm(P, 11, 14, 3); stain = fbm(P * [1, 1.5, 1], 5, 7, 2)
    col = base * (1 - .30 * grime[:, None]) * (1 - .22 * stain[:, None] * np.array([0, .35, .85]) - 0)
    col = col * (1 - .18 * smooth(.4, 1, stain)[:, None] * np.array([.1, .45, .75]))
    # hollow cheeks / temples darker
    col *= (1 - .35 * smooth(.02, .1, -D)[:, None] * np.array([.5, .6, .7]))
    col = col * (1 - dark[:, None] * .95) + dark[:, None] * np.array([.03, .015, .015])
    rimc = np.array([.45, .09, .08])
    col = col * (1 - rim[:, None] * .75) + rim[:, None] * .75 * rimc
    # blood tracks from the empty socket and the amber eye
    for sx, strength in ((1, 1.0), (-1, .55)):
        for xs, ln, wd in ((.07, .14, .0045), (.088, .10, .004), (.103, .075, .0035), (.06, .06, .003)):
            cx = sx * xs
            f = np.exp(-((x - cx) / wd) ** 2) * (z > .01) * (1 - smooth(.025, .025 + ln, z)) * (y < .09)
            # along the face the drip runs forward (+z in head frame is down in world)
            col = col * (1 - f[:, None] * strength) + f[:, None] * strength * np.array([.42, .035, .04])
    # tear stains under left eye
    f = np.exp(-((x + .075) / .018) ** 2) * smooth(.0, .04, z) * (1 - smooth(.06, .13, z)) * (y < .04)
    col = col * (1 - f[:, None] * .35) + f[:, None] * .35 * np.array([.55, .45, .35])
    # nose + muzzle tip warmer, nostril slit dark
    tipf = smooth(.2, .29, z) * (y < .035)
    col = col * (1 - tipf[:, None] * .35) + tipf[:, None] * .35 * np.array([.62, .42, .36])
    # crack colour
    col = col * (1 - crack[:, None] * .8) + crack[:, None] * .8 * np.array([.12, .07, .05])
    cc = np.vstack([col, np.tile(col.mean(0), (len(skull.v) - nv, 1))])
    skull.c = np.clip(cc / BASE['skinHi'], 0, 1)
    skull.v = L2W(skull.v); parts.append(skull)

    # ---------------- eyes --------------------------------------------
    cE = L2W([-.071, .05, .02])
    def dispE(Pw): return np.zeros(len(Pw))
    eye = sphere(cE, .029, 20, 14, 'ember', bone='head')
    d = eye.v - cE; dl = norm(d)
    fwd = norm(L2W([0, 0, 1]) - L2W([0, 0, 0]))
    ang = dl @ fwd
    pup = smooth(.90, .95, ang)
    ir = np.array([1.0, .64, .12]); ir2 = np.array([.6, .28, .03])
    ec = ir * (1 - .45 * smooth(.45, .9, 1 - ang)[:, None]) + 0
    ec = ec * (1 - pup[:, None]) + pup[:, None] * np.array([.03, .01, .0])
    eye.c = np.clip(ec / BASE['ember'], 0, 1.4)
    parts.append(eye)
    # black void in the empty socket
    cV = L2W([.062, .05, .004])
    parts.append(sphere(cV, .036, 12, 8, 'dark', bone='head'))
    # ---------------- ears --------------------------------------------
    for sx in (-1, 1):
        pts = [[sx * .09, .045, -.045], [sx * .16, .055, -.07], [sx * .24, .04, -.085], [sx * .32, -.01, -.09], [sx * .385, -.065, -.08]]
        path = catmull(pts, 12)
        u = np.linspace(0, 1, len(path))
        wid = .050 * np.sin(np.pi * (u * .9 + .1)) ** 1.15 + .0025
        ear = tube(L2W(path), .0045, wid, sides=8, mat='skinHi', bone='head', cap0=True, cap1=True)
        T_, N_, B_, pth = ear.ring_axis
        ring = ear.v[:len(path) * 8].reshape(len(path), 8, 3) - pth[:, None, :]
        front = (ring * N_[:, None, :]).sum(-1)       # offset along thickness axis
        # which side faces forward in world (+z of head)
        fw = norm(L2W([0, 0, 1]) - L2W([0, 0, 0]))
        sgn = np.sign((N_ * fw).sum(-1))[:, None]
        inner = (front * sgn > 0)
        pink = np.array([.64, .47, .45]); pale = np.array([.86, .83, .78])
        vein = fbm(ear.v[:len(path) * 8] * 1.0, 21, 38, 2).reshape(len(path), 8)
        cl = np.where(inner[..., None], pink * (1 - .35 * vein[..., None] * np.array([0, .8, .8]) - .0), pale * (1 - .15 * vein[..., None]))
        cl = cl * (1 - .35 * smooth(.0, .22, 1 - u)[:, None, None] * 0)    # keep
        base_dark = (1 - .55 * (1 - smooth(0, .18, u)))[:, None, None]       # dark root
        cl = cl * base_dark
        # frayed / bloody notch near tip on the left ear
        if sx < 0: cl = cl * (1 - .55 * smooth(.88, .97, u)[:, None, None] * np.array([.1, .8, .8]))
        cc = np.vstack([cl.reshape(-1, 3), np.tile(pale, (len(ear.v) - len(path) * 8, 1))])
        ear.c = np.clip(cc / BASE['skinHi'], 0, 1)
        parts.append(ear)

    # ---------------- horns: thick keratin goat horns, ringed, sweeping back in a scimitar arc ----------
    for sx in (-1, 1):
        pts = [[sx * .068, .090, -.035], [sx * .082, .155, -.065], [sx * .100, .230, -.115], [sx * .122, .292, -.190], [sx * .146, .330, -.285],
               [sx * .168, .338, -.385], [sx * .192, .322, -.480], [sx * .214, .295, -.560]]
        pts = [[q[0], .09 + (q[1] - .09) * .60, q[2] * 1.08] for q in pts]          # keep the horns low enough for the game's camera frame
        path = catmull(pts, 14)
        n = len(path); u = np.linspace(0, 1, n)
        rad = np.interp(u, [0, .10, .45, .8, 1], [.056, .054, .040, .020, .0035])
        phase = lambda i: i * 1.05 + 1.5 * np.sin(i * .21)
        ridge = lambda i, t: 1 + .13 * np.maximum(np.sin(phase(i)), -.35) + .035 * np.sin(phase(i) * 2.3) + 0 * t
        horn = tube(L2W(path), rad, rad * 1.0, sides=16, mat='boneDk', bone='head', ridge=ridge)
        nr = n; sd = 16
        tt = np.linspace(0, 2 * np.pi, sd, endpoint=False)
        ii = np.arange(nr)[:, None]
        crest = np.clip(.5 + .5 * np.sin(phase(ii)) + 0 * tt[None, :], 0, 1)
        crest = crest * (.75 + .25 * np.cos(tt[None, :] - .6))                  # front edge a little lighter
        dk = np.array([.06, .042, .028]); lt = np.array([.34, .25, .15])
        cl = dk[None, None, :] * (1 - crest[..., None]) + lt[None, None, :] * crest[..., None]
        ng = fbm(horn.v[:nr * sd], 31, 40, 3).reshape(nr, sd)
        cl = cl * (.70 + .5 * ng[..., None])
        u2 = u[:, None, None]
        tipc = smooth(.62, .98, u2)
        cl = cl * (1 - .75 * tipc) + .75 * tipc * np.array([.58, .52, .38]) * (.8 + .3 * ng[..., None])   # keratin pales to a bone-coloured point
        # crusted dried blood at the base
        bb = (1 - smooth(0, .14, u2)) * smooth(.15, .6, ng[..., None])
        cl = cl * (1 - .8 * bb) + .8 * bb * np.array([.20, .02, .025])
        cc = np.vstack([cl.reshape(-1, 3), np.tile(lt * .5, (len(horn.v) - nr * sd, 1))])
        horn.c = np.clip(cc / BASE['boneDk'], 0, 1)
        parts.append(horn)
        # rough keratin burr where the horn leaves the skull
        base_c = L2W(path[1]); col_s = sphere(base_c, .070, 14, 9, 'skin', bone='head', squash=(1, .75, 1))
        nb = fbm(col_s.v, 4, 40, 3)
        paint(col_s, np.tile(np.array([.34, .26, .2]) * (.6 + .6 * nb)[:, None], (1, 1)) * (1 - .5 * smooth(.55, .8, nb)[:, None] * np.array([0, .9, .9])))
        parts.append(col_s)

    # ---------------- lower jaw -----------------------------------------
    jz = np.linspace(-.03, .27, 30); JK = 24
    jt = np.linspace(0, 2 * np.pi, JK, endpoint=False)
    JS = np.zeros((len(jz), JK, 3))
    jw = np.interp(jz, [-.03, .05, .15, .25, .275], [.050, .060, .045, .033, .0])
    jhu = np.interp(jz, [-.03, .1, .27], [.014, .014, .006]); jhd = np.interp(jz, [-.03, .1, .2, .27], [.028, .03, .03, .018])
    for i, z in enumerate(jz):
        yc = -prof(z, HD_C) - .018 - .012 * smooth(.14, .27, z)
        yc = yc + .03 * (1 - smooth(-.03, .06, z))                    # chin droops
        c, s = np.cos(jt), np.sin(jt)
        JS[i, :, 0] = jw[i] * np.sign(c) * np.abs(c) ** .9
        JS[i, :, 1] = yc + np.where(s > 0, jhu[i], jhd[i]) * np.sign(s) * np.abs(s) ** .9
        JS[i, :, 2] = z
    jaw = loft(JS, 'skinHi', bone='jaw')
    nvj = len(jz) * JK
    Jv = jaw.v[:nvj]
    bl = fbm(Jv, 8, 18, 3)
    jc = np.array([.9, .88, .82]) * (1 - .3 * bl[:, None])
    # blood running down the chin
    for xs, ln, wd in ((-.025, .1, .004), (.012, .13, .0045), (.034, .07, .003), (-.006, .17, .003)):
        f = np.exp(-((Jv[:, 0] - xs) / wd) ** 2) * smooth(.12, .16, Jv[:, 2]) * (Jv[:, 1] < -.05)
        jc = jc * (1 - f[:, None]) + f[:, None] * np.array([.4, .035, .04])
    jaw.c = np.clip(np.vstack([jc, np.tile(jc.mean(0), (len(jaw.v) - nvj, 1))]) / BASE['skinHi'], 0, 1)
    jaw.v = L2W(jaw.v); parts.append(jaw)

    # teeth + lips ---------------------------------------------------------
    rng = np.random.default_rng(9)
    def ydn(z): return -prof(z, HD_C)
    def jy(z): return -prof(z, HD_C) - .018 - .012 * smooth(.14, .27, z) + .03 * (1 - smooth(-.03, .06, z))
    def arch(s, rad, zf): return np.array([rad * s, 0, zf - .052 * s * s])
    for k, s in enumerate(np.linspace(-1, 1, 11)):
        a = arch(s, .05, .262); a[1] = ydn(a[2]) + .004
        big = 1.0 + .6 * (1 - abs(s)) * (1 if abs(s) < .2 else 0) + (.25 if abs(s) > .85 else 0)
        L = (.028 + .008 * big) * (.85 + .3 * rng.random())
        tip = a + np.array([rng.normal(0, .0015), -L, rng.normal(0, .002)])
        t = cone_tooth(L2W(a), L2W(tip), .0085 * (1 + .25 * big - .3 * abs(s)), .0064, 'bone', bone='head')
        paint(t, np.array([.88, .8, .6]) * (.75 + .3 * rng.random()) * np.ones((len(t.v), 1)))
        # blood on the root of a few teeth
        if rng.random() < .35: t.c[:4] = np.clip(np.array([.5, .08, .08]) / BASE['bone'], 0, 1)
        parts.append(t)
    for k, s in enumerate(np.linspace(-.92, .92, 10)):
        a = arch(s, .047, .256); yj = jy(a[2]) + .012
        a[1] = yj - .001
        L = .020 * (.8 + .5 * rng.random()) * (1.4 if abs(s) > .85 else 1)
        tip = a + np.array([rng.normal(0, .0015), L, rng.normal(0, .002)])
        t = cone_tooth(L2W(a), L2W(tip), .0072, .0055, 'bone', bone='jaw')
        paint(t, np.array([.84, .76, .55]) * (.7 + .3 * rng.random()) * np.ones((len(t.v), 1)))
        parts.append(t)
    # lips (dark bruised flesh)
    up = [L2W(arch(s, .056, .266) + [0, ydn(.266 - .052 * s * s) + .012, 0]) for s in np.linspace(-1.05, 1.05, 12)]
    lipu = tube(catmull(up, 3), .0065, .005, sides=6, mat='gore', bone='head', cap0=True, cap1=True)
    paint(lipu, np.tile(np.array([.36, .12, .12]), (len(lipu.v), 1))); parts.append(lipu)
    lw = [L2W(arch(s, .054, .26) + [0, jy(.26 - .052 * s * s) + .013, 0]) for s in np.linspace(-1.0, 1.0, 12)]
    lipl = tube(catmull(lw, 3), .0065, .0055, sides=6, mat='gore', bone='jaw', cap0=True, cap1=True)
    paint(lipl, np.tile(np.array([.33, .1, .1]), (len(lipl.v), 1))); parts.append(lipl)
    # tongue
    tg = [L2W([0, jy(z) + .012, z]) for z in np.linspace(-.0, .2, 8)]
    tong = tube(catmull(tg, 3), np.linspace(.024, .012, len(catmull(tg, 3))), .006, sides=6, mat='gut', bone='jaw')
    paint(tong, np.tile(np.array([.45, .16, .17]), (len(tong.v), 1))); parts.append(tong)
    # blood strings from jaw
    for sx, zz, L in ((.02, .25, .07), (-.035, .235, .035)):
        a = L2W([sx, jy(zz) - .018, zz]); sp = [a, a + [0, -.04, .002], a + [0, -L * .6, 0], a + [0, -L, 0]]
        d = tube(catmull(sp, 4), np.interp(np.linspace(0, 1, len(catmull(sp, 4))), [0, .8, 1], [.004, .0028, .0055]), sides=5, mat='bloodWet', bone='jaw')
        paint(d, np.tile(np.array([.33, .025, .03]), (len(d.v), 1))); parts.append(d)
    return parts
