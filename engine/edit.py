"""The photo editor: looks, light, color, face and crop. The preview and the saved photo use exactly the same steps.
Every amount runs from -1 to 1 (or 0 to 1), and all sizes are shares of the photo, so a small preview looks like the full photo."""
import io, json
import cv2, numpy as np
from PIL import Image

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
MOUTH = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
UNDER = [[226, 31, 228, 229, 230, 231, 232, 233, 244, 112, 26, 22, 23, 24, 110, 25], [446, 261, 448, 449, 450, 451, 452, 453, 464, 341, 256, 252, 253, 254, 339, 255]]
BROWS = [[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]]
FACE = ("smooth", "glow", "circles", "eyes", "teeth", "lips", "cheeks")
# a look is a set of amounts plus a tint for the dark and for the bright parts
LOOKS = {
    "none": {},
    "gold": dict(warmth=.32, light=.06, color=.1, golds=.35, contrast=.08, dark=(4, -1, -7), bright=(9, 4, -10)),
    "royal": dict(contrast=.24, color=.22, reds=.35, golds=.3, clarity=.22, shadows=-.12, dark=(3, -2, 2), bright=(5, 2, -4)),
    "dream": dict(light=.14, contrast=-.2, highlights=-.15, shadows=.25, fade=.28, color=-.08, clarity=-.3, dark=(6, 1, 5), bright=(6, 1, 0)),
    "film": dict(contrast=.12, fade=.34, color=-.12, warmth=.08, greens=-.3, dark=(-4, 2, 8), bright=(8, 4, -6), vignette=.18),
    "elegant": dict(warmth=-.16, contrast=.14, color=-.18, highlights=-.1, clarity=.14, dark=(-3, 0, 6), bright=(-1, 0, 3)),
    "moody": dict(light=-.1, contrast=.28, color=-.22, greens=-.35, warmth=.1, vignette=.42, clarity=.2, dark=(-5, 1, 6), bright=(8, 3, -8)),
    "vivid": dict(contrast=.16, color=.42, clarity=.18, blues=.15),
    "mono": dict(mono=1., contrast=.24, clarity=.24),
    "sepia": dict(mono=1., contrast=.1, fade=.2, dark=(12, 3, -8), bright=(12, 5, -14)),
}
ADD = ("light", "contrast", "highlights", "shadows", "warmth", "tint", "color", "reds", "golds", "greens", "blues", "clarity", "fade", "vignette")

def mixed(p):
    """The look, at the chosen strength, together with the person's own settings."""
    k = p.get("much", 1.); look = LOOKS.get(p.get("look", "none"), {}); q = {n: p.get(n, 0.) + k * look.get(n, 0.) for n in ADD}
    q["mono"] = k * look.get("mono", 0.); q["dark"], q["bright"] = (k * np.float32(look.get(n, (0, 0, 0))) for n in ("dark", "bright")); return q

def area(shape, points, soft):
    m = np.zeros(shape, np.float32)
    for q in points: cv2.fillPoly(m, [np.int32(np.round(q))], 1.)
    return cv2.GaussianBlur(m, (0, 0), max(soft, .6))

def blur(a, s):
    """A wide blur, done on a smaller copy when that makes no difference."""
    k = max(int(s / 3), 1)
    if k == 1: return cv2.GaussianBlur(a, (0, 0), max(s, .3))
    h, w = a.shape[:2]; b = cv2.GaussianBlur(cv2.resize(a, (max(w // k, 2), max(h // k, 2)), interpolation=cv2.INTER_AREA), (0, 0), s / k); return cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)

def retouch(img, faces, p):
    """Works on each face separately. `faces` are 478 points each, in this picture's pixels."""
    if not any(p.get(n) for n in FACE): return img
    out = img.copy(); H, W = img.shape[:2]
    for l in faces:
        size = np.linalg.norm(l[234] - l[454]); pad = size * .25; x0, y0 = np.maximum(l.min(0) - pad, 0).astype(int); x1, y1 = np.minimum(l.max(0) + pad + 1, (W, H)).astype(int)
        if x1 - x0 < 24 or y1 - y0 < 24: continue
        q = l - (x0, y0); part = out[y0:y1, x0:x1].astype(np.float32); shape = part.shape[:2]; hole = [q[LIPS]] + [q[b] for b in BROWS]; ring = [q[[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]], q[[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]]]
        lab = cv2.cvtColor(part / 255, cv2.COLOR_RGB2LAB); cheek = np.concatenate([lab[max(int(q[i][1] - size*.04), 0):int(q[i][1] + size*.04) + 1, max(int(q[i][0] - size*.04), 0):int(q[i][0] + size*.04) + 1].reshape(-1, 3) for i in (50, 280)]); tone = np.median(cheek, 0) if len(cheek) else np.float32([60, 14, 16])
        eyes = area(shape, ring, size * .004); shut = area(shape, ring, size * .014) + area(shape, hole, size * .012)
        # skin only: inside the face, not eyes, brows or lips, and not hair, beard, jewelry or cloth over it
        like = np.exp(-(np.hypot(lab[..., 1] - tone[1], lab[..., 2] - tone[2]) / 17) ** 4) * np.clip((lab[..., 0] - tone[0] * .42) / (tone[0] * .2), 0, 1); like = blur(np.float32(like), size * .006); skin = area(shape, [q[OVAL]], size * .03) * np.clip(1 - shut, 0, 1) * like
        if (a := p.get("smooth", 0)) > 0:       # uneven tone goes, the fine texture of real skin stays
            band = blur(part, size * .009) - blur(part, size * .05); band = 16 * np.tanh(band / 16); part -= band * (skin * a * .92)[..., None]
        if (a := p.get("circles", 0)) > 0:
            m = area(shape, [q[u] for u in UNDER], size * .02) * np.clip(1 - 1.2 * shut, 0, 1) * a; y = blur(cv2.cvtColor(np.clip(part, 0, 255) / 255, cv2.COLOR_RGB2LAB), size * .02); d = np.clip(tone - y, (0, -8, -8), (22, 8, 8)); now = cv2.cvtColor(np.clip(part, 0, 255) / 255, cv2.COLOR_RGB2LAB) + d * (m * .72)[..., None]; part = cv2.cvtColor(np.float32(now), cv2.COLOR_LAB2RGB) * 255
        if a := p.get("glow", 0): part *= (1 + .3 * a * area(shape, [q[OVAL]], size * .09))[..., None]
        if (a := p.get("eyes", 0)) > 0:
            y = part.mean(2); fine = part - blur(part, size * .012); part += (fine * .9 + part * .2 * np.clip((210 - y) / 120, 0, 1)[..., None]) * (eyes * a)[..., None]
        if any(p.get(n, 0) > 0 for n in ("teeth", "lips", "cheeks")):
            now = cv2.cvtColor(np.clip(part, 0, 255) / 255, cv2.COLOR_RGB2LAB)
            if (a := p.get("teeth", 0)) > 0 and np.linalg.norm(q[13] - q[14]) > size * .02:
                m = area(shape, [q[MOUTH]], size * .005) * np.clip((now[..., 0] - 42) / 14, 0, 1) * np.clip((24 - now[..., 1]) / 10, 0, 1) * a; now[..., 2] -= m * np.clip(now[..., 2] - 2, 0, 30) * .7; now[..., 0] += m * np.clip(94 - now[..., 0], 0, 30) * .28
            if (a := p.get("lips", 0)) > 0: m = np.clip(area(shape, [q[LIPS]], size * .008) - area(shape, [q[MOUTH]], size * .005), 0, 1) * a; now[..., 1] += 20 * m; now[..., 2] += 3 * m; now[..., 0] -= 4 * m
            if (a := p.get("cheeks", 0)) > 0:
                yy, xx = np.mgrid[:shape[0], :shape[1]]; m = np.zeros(shape, np.float32)
                for i in (50, 280): m = np.maximum(m, np.exp(-(((xx - q[i][0]) / (size * .13)) ** 2 + ((yy - q[i][1]) / (size * .1)) ** 2)).astype(np.float32))
                m *= skin * a; now[..., 1] += 11 * m; now[..., 2] += 2 * m
            part = cv2.cvtColor(np.float32(now), cv2.COLOR_LAB2RGB) * 255
        out[y0:y1, x0:x1] = np.uint8(np.clip(part + .5, 0, 255))
    return out

def crop_frame(size, p):
    """Where the finished picture comes from: a matrix (new to old) and the new size. Never enlarges, never leaves empty corners."""
    w, h = size; turn = int(p.get("turn", 0)) % 4; W, H = (h, w) if turn % 2 else (w, h); r = p.get("ratio", 0) or W / H; r = 1 / r if (r > 1) != (W > H) and abs(r - 1) > .01 and p.get("ratio") and p.get("ratio") > 0 else abs(r)
    a = np.radians(p.get("angle", 0.)); c, s = abs(np.cos(a)), abs(np.sin(a)); ch = min(W / (r * c + s), H / (r * s + c)); cw = ch * r; k = 1 + max(p.get("zoom", 0.), 0) * 2; cw, ch = cw / k, ch / k
    ex, ey = (cw * c + ch * s) / 2, (cw * s + ch * c) / 2; x = np.clip(p.get("cx", .5) * W, min(ex, W / 2), max(W - ex, W / 2)); y = np.clip(p.get("cy", .5) * H, min(ey, H / 2), max(H - ey, H / 2))
    nw, nh = max(int(round(cw)), 2), max(int(round(ch)), 2); R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]); m = np.array([[1, 0, x], [0, 1, y], [0, 0, 1.]]) @ R @ np.array([[1, 0, -(nw - 1) / 2], [0, 1, -(nh - 1) / 2], [0, 0, 1.]]); return turn, m[:2], (nw, nh)

def cropped(img, p):
    turn, m, size = crop_frame(img.shape[1::-1], p)
    if turn: img = cv2.rotate(img, [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE][turn])
    if size == img.shape[1::-1] and not p.get("angle"): return img
    if not p.get("angle"): x, y = (int(round(v)) for v in m[:, 2]); x, y = min(max(x, 0), img.shape[1] - size[0]), min(max(y, 0), img.shape[0] - size[1]); return img[y:y + size[1], x:x + size[0]]          # a plain crop copies the pixels exactly
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

def toned(img, p):
    """Light and color."""
    q = mixed(p)
    if not any(q[n] for n in ADD) and not q["mono"] and not np.any(q["dark"]) and not np.any(q["bright"]): return img
    h, w = img.shape[:2]; k = 480 / max(h, w); tiny = cv2.resize(img, (max(int(w * k), 2), max(int(h * k), 2)), interpolation=cv2.INTER_AREA) if k < 1 else img
    y = cv2.cvtColor(tiny, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; base = np.clip(cv2.ximgproc.guidedFilter(y, y, 12, .006), 0, 1)
    # shadows and highlights follow the area's light, so faces and cloth keep their depth
    lift = 1 + .85 * q["shadows"] * np.clip(1 - base / .62, 0, 1) ** 1.3 + .42 * q["highlights"] * np.clip((base - .45) / .55, 0, 1) ** 1.2
    if q["vignette"]: yy, xx = np.mgrid[-1:1:base.shape[0] * 1j, -1:1:base.shape[1] * 1j]; lift = lift * (1 - .62 * q["vignette"] * np.clip((np.hypot(xx, yy) - .55) / .86, 0, 1) ** 1.6)
    local = np.float32(np.dstack([lift, base * 255]))
    x = np.linspace(0, 1, 256); lin = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); gain = 2 ** (q["light"] * 1.5) * np.array([1 + .3 * q["warmth"] + .1 * q["tint"], 1 - .16 * q["tint"], 1 - .34 * q["warmth"] + .1 * q["tint"]]); gain /= (gain @ (.3, .59, .11)) / 2 ** (q["light"] * 1.5); lut = []
    for g in gain:
        v = lin * g; v = np.where(v > .7, .7 + .3 * np.tanh((v - .7) / .3), v) if g > 1.001 else v; v = np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)
        c = q["contrast"]; s = v + c * .9 * (v - .46) * v * (1 - v) * 4 if c else v; f = max(q["fade"], 0); lut.append(np.clip(s, 0, 1.02) * (1 - .16 * f) + .11 * f)
    lut = np.float32(np.dstack(lut) * 255); out = np.empty_like(img); own = (q["reds"], q["golds"], q["greens"], q["blues"]); ys = np.arange(h, dtype=np.float32)
    for a in range(0, h, 192):
        b = min(a + 192, h); f = cv2.LUT(img[a:b], lut); mx, my = np.meshgrid((np.arange(w, dtype=np.float32) + .5) * local.shape[1] / w - .5, (ys[a:b] + .5) * local.shape[0] / h - .5); near = cv2.remap(local, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); g = near[..., 0]
        if q["clarity"]: before = cv2.cvtColor(img[a:b], cv2.COLOR_RGB2GRAY).astype(np.float32); d = before - near[..., 1]; g = g * (1 + q["clarity"] * .75 * np.clip(d, -46, 46) / np.maximum(before, 30))
        f *= g[..., None]; l = cv2.transform(f, np.float32([[.299, .587, .114]]))
        l = l.reshape(f.shape[:2]); s = 1.
        if q["mono"] or q["color"] or any(own):
            top = f.max(2); low = f.min(2); sat = (top - low) / np.maximum(top, 1); c = q["color"]; s = 1 + (c * (1.25 - .75 * sat) if c > 0 else c)         # strong colors gain less, so nothing glows
            if any(own):
                r_, g_, b_ = f[..., 0], f[..., 1], f[..., 2]; t = np.maximum(top, 1)
                for amount, m in zip(own, (np.clip((r_ - np.maximum(g_, b_)) / t - .22, 0, 1) * 2.2, np.clip((np.minimum(r_, g_) - b_) / t, 0, 1) * np.clip(1 - np.abs(r_ - g_) / t * 3, 0, 1) * 1.6, np.clip((g_ - np.maximum(r_, b_)) / t, 0, 1) * 3, np.clip((b_ - np.maximum(r_, g_)) / t, 0, 1) * 3)):
                    if amount: s = s + amount * np.minimum(m, 1)
            s = np.maximum(s, 0) * (1 - min(q["mono"], 1)); f = l[..., None] + (f - l[..., None]) * (s[..., None] if np.ndim(s) else s)
        if np.any(q["dark"]) or np.any(q["bright"]): n = np.clip(l / 255, 0, 1)[..., None]; f += q["dark"] * (1 - n) ** 2 * np.minimum(n * 6, 1) + q["bright"] * n * n * np.minimum((1.02 - n) * 5, 1)
        out[a:b] = np.uint8(np.clip(f + .5, 0, 255))
    return out

class Desk:
    """One photo on the desk: a small copy to try things on, and the full photo for saving."""
    def __init__(self, pf, engine): self.pf, self.engine, self.full = pf, engine, None
    def open(self, path, side=1080):
        self.full = self.pf.load(path); self.small = self.pf.shrink(self.full.pixels, side)[0]; k = self.small.shape[1] / self.full.pixels.shape[1]
        self.points = [f.landmarks.astype(np.float32) for f in self.engine.find_faces(self.full)]; self.near = [l * k for l in self.points]; self.kept = {}; h, w = self.full.pixels.shape[:2]
        c = np.mean([l.mean(0) for l in self.points], 0) / (w, h) if self.points else (.5, .5); return json.dumps(dict(faces=len(self.points), width=w, height=h, cx=float(c[0]), cy=float(c[1])))
    def draw(self, p, img=None, faces=None):
        full = img is not None; img, faces = (img, faces) if full else (self.small, self.near); a = json.dumps([p.get(n, 0) for n in FACE]); b = a + json.dumps([p.get(n, 0) for n in ("turn", "ratio", "angle", "zoom", "cx", "cy")])
        if full: return toned(cropped(retouch(img, faces, p), p), p)
        if self.kept.get("a") != a: self.kept = {"a": a, "face": retouch(img, faces, p)}
        if self.kept.get("b") != b: self.kept.update(b=b, cut=np.ascontiguousarray(cropped(self.kept["face"], p)))
        return toned(self.kept["cut"], p)
    def show(self, p): return cv2.cvtColor(self.draw(p), cv2.COLOR_RGB2RGBA)
    def looks(self, side=150):
        s = self.pf.shrink(self.small, side)[0]; return [(n, self.jpeg(toned(s, {"look": n, "much": .7}), 85)) for n in LOOKS]
    def jpeg(self, img, quality, **more): b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=quality, **more); return b.getvalue()
    def finish(self, p):
        """The full photo, at its own size and quality."""
        out = np.ascontiguousarray(self.draw(p, self.full.pixels, self.points)); return self.jpeg(out, self.pf.JPEG_QUALITY, subsampling=0, dpi=(300, 300), exif=self.full.exif, icc_profile=self.pf.SRGB), self.jpeg(self.pf.shrink(out, 1600)[0], 86)
