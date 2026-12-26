"""Lets photofix.py run inside a phone's browser. Everything here replaces something a phone does not have; the corrections are the same."""
import sys, types, io, struct, gzip, os, time, json, shutil
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).parent

# ---- color profiles: iPhone photos are "Display P3"; they become normal sRGB
class PyCMSError(Exception): pass
class Profile:
    def __init__(self, src):
        self.raw = src if isinstance(src, bytes) else src.read(); n = struct.unpack(">I", self.raw[128:132])[0]
        self.tags = {self.raw[132 + 12*i:136 + 12*i]: struct.unpack(">II", self.raw[136 + 12*i:144 + 12*i]) for i in range(n)}
    def tag(self, k): a, n = self.tags[k]; return self.raw[a:a + n]
    def tobytes(self): return self.raw
    def matrix(self): return np.array([np.array(struct.unpack(">3i", self.tag(k)[8:20])) / 65536 for k in (b"rXYZ", b"gXYZ", b"bXYZ")]).T
    def curve(self, k):
        t = self.tag(k); x = np.linspace(0, 1, 256)
        if t[:4] == b"curv":
            n = struct.unpack(">I", t[8:12])[0]
            if n == 0: return x
            v = np.frombuffer(t[12:12 + 2*n], ">u2"); return x ** (v[0] / 256) if n == 1 else np.interp(x, np.linspace(0, 1, n), v / 65535)
        kind = struct.unpack(">H", t[8:10])[0]; p = np.array(struct.unpack(f">{(1, 3, 4, 5, 7)[kind]}i", t[12:12 + 4*(1, 3, 4, 5, 7)[kind]])) / 65536
        g, a, b, c, d, e, f = [*p, *[None] * (7 - len(p))]
        if kind == 0: return x ** g
        if kind == 1: return np.where(x >= -b / a, np.maximum(a*x + b, 0) ** g, 0)
        if kind == 2: return np.where(x >= -b / a, np.maximum(a*x + b, 0) ** g + c, c)
        return np.where(x >= d, np.maximum(a*x + b, 0) ** g + (e or 0), c*x + (f or 0))
def description(p):
    t = p.tag(b"desc")
    if t[:4] == b"mluc": n, at = struct.unpack(">II", t[20:28]); return t[at:at + n].decode("utf-16-be")
    return t[12:12 + struct.unpack(">I", t[8:12])[0]].decode("latin1").strip("\0")
def to_srgb(im, src, dst, outputMode="RGB"):
    from PIL import Image
    try: m = np.linalg.inv(Profile(ICC).matrix()) @ src.matrix(); lut = np.dstack([src.curve(k) for k in (b"rTRC", b"gTRC", b"bTRC")]).astype(np.float32)
    except (KeyError, struct.error, np.linalg.LinAlgError, IndexError) as e: raise PyCMSError(str(e))
    if im.mode != "RGB": raise PyCMSError("not RGB")
    x = np.linspace(0, 1, 4096); out = np.uint8(np.where(x <= .0031308, 12.92*x, 1.055*x ** (1/2.4) - .055) * 255 + .5); a = np.array(im); im = None
    for y in range(0, len(a), 128): a[y:y + 128] = out[np.uint16(np.clip(cv2.transform(cv2.LUT(a[y:y + 128], lut), m.astype(np.float32)), 0, 1) * 4095 + .5)]
    return Image.fromarray(a)
ICC = (HERE / "srgb.icc").read_bytes()
sys.modules["PIL.ImageCms"] = types.SimpleNamespace(ImageCmsProfile=Profile, createProfile=lambda *_: io.BytesIO(ICC), getProfileDescription=description, profileToProfile=to_srgb, PyCMSError=PyCMSError)
sys.modules["pillow_heif"] = types.SimpleNamespace(register_heif_opener=lambda **k: None)

# ---- the one OpenCV function that is not in the browser version
def guided(guide, src, r, eps):
    k = (2*r + 1,) * 2; box = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT); mean = box(guide); a = box(guide * guide); a -= mean * mean; a /= a + eps; b = mean * (1 - a); a = box(a); a *= guide; a += box(b); return a
if not hasattr(cv2, "ximgproc"): cv2.ximgproc = types.SimpleNamespace(guidedFilter=guided)

# ---- face points: measured by the browser part
last = {}
class Mesh:
    def __init__(self, ask): self.ask = ask
    def process(self, rgb):
        got = self.ask(cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)); last["p"] = None
        if got is None or type(got).__name__ in ("JsNull", "JsUndefined") or np.size(got) != 478 * 3: return types.SimpleNamespace(multi_face_landmarks=None)
        p = np.asarray(got, np.float32).reshape(-1, 3); last["p"] = p[:, :2] * rgb.shape[1::-1]
        return types.SimpleNamespace(multi_face_landmarks=[types.SimpleNamespace(landmark=[types.SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in p])])

class OneByOne:
    """A phone page works on one photo at a time."""
    def __init__(self, n): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def map(self, work, items):
        for x in items: yield x, (lambda x=x: work(x))

def prepare(ask):
    """ask(rgba) gives 478 face points or None."""
    import match, photofix as pf
    solutions = types.SimpleNamespace(face_mesh=types.SimpleNamespace(FaceMesh=lambda **k: Mesh(ask)), selfie_segmentation=types.SimpleNamespace(SelfieSegmentation=lambda **k: None))
    sys.modules["mediapipe"] = types.SimpleNamespace(solutions=solutions); m = match.Matcher(gzip.decompress((HERE / "match.onnx.gz").read_bytes()), np.fromfile(HERE / "middle.bin", np.float32))
    pf.Ahead, pf.workers = OneByOne, lambda *a: 1; pf.SAME_PERSON_AT, pf.SAME_IN_DOUBLES = .55, .42            # the phone's smaller matching model has its own scale
    small = pf.thumb; pf.thumb = lambda work, name, kind, pixels, side=720: small(work, name, kind, pixels, 1600 if side == 720 else side)      # large enough for the full screen
    link = lambda a, b, **k: os.symlink(a, b); pf.shutil = types.SimpleNamespace(copy2=link, disk_usage=lambda p: types.SimpleNamespace(free=10**12)); pf.place = lambda a, b: (b.parent.mkdir(parents=True, exist_ok=True), b.is_symlink() and b.unlink(), link(a, b))
    engine = pf.Engine(identify=lambda bgr, row: m(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), last["p"])); measure = engine._measure
    def careful(img, row):          # one difficult face is left as it is; it never stops the other photos
        try: return measure(img, row)
        except MemoryError: raise
        except Exception as e: print("face skipped:", type(e).__name__, e); return None
    engine._measure = careful; return pf, engine

# ---- who is who: small records that the page keeps with each photo
import base64
def record(pf, c, pixels, scale):
    """One face: what it looks like to the app, and a small picture. `pixels` may be a smaller copy of the photo."""
    crop = pf.face_crop(pixels, [b * scale for b in c["box"]]); b = io.BytesIO(); from PIL import Image
    if min(crop.shape[:2]) < 2: return None
    crop = pf.shrink(crop, 220)[0]; Image.fromarray(np.ascontiguousarray(crop)).save(b, "JPEG", quality=84)
    return dict(photo=c["photo"], v=base64.b64encode(np.float32(c["v"]).tobytes()).decode(), w=round(c["w"], 1), yaw=round(c["yaw"], 1), open=c["open"], clear=c["clear"], pic=base64.b64encode(b.getvalue()).decode())
def records(pf, r):
    out, have = [], {p.name for p in r.photos}; work = r.out / "PhotoFix data"; seen = {}
    for c in r.crowd:
        if c["photo"] not in have: continue
        if c["photo"] not in seen: small = np.rot90(pf.load(pf.small_copy(work, c["photo"], "before")).pixels, c["turn"]); size = pf.load_width(c["path"]) if c["turn"] % 2 == 0 else None; seen = {c["photo"]: (small, size)}
        small, size = seen[c["photo"]]
        if size is None:
            from PIL import Image
            with Image.open(c["path"]) as im: size = im.size[0] if im.getexif().get(274, 1) >= 5 else im.size[1]
        out.append(record(pf, c, small, small.shape[1] / size))
    return [x for x in out if x]
def scan(pf, engine, path):
    """The faces in one picture, upright, largest first."""
    p = pf.load(path); pf.turn(p, engine.upright(p)); f = sorted(engine.find_faces(p), key=lambda f: -f.box[2]); return json.dumps([x for x in (record(pf, c, p.pixels, 1) for c in pf.crowd_of("", f, pf.BLURRED_BELOW / 2)) if x])
def people(pf, asked):
    d = json.loads(asked); vec = lambda s: np.frombuffer(base64.b64decode(s), np.float32); crowd = [dict(c, v=vec(c["v"])) for c in d["crowd"]]
    r = pf.sort_people(crowd, [dict(n, faces=[vec(v) for v in n["faces"]]) for n in d["named"]], pf.SAME_PERSON_AT, pf.LOOKALIKE_GAP)
    for p in r: p["samples"] = [] if p["name"] else [base64.b64encode(v.tobytes()).decode() for v in pf.samples(p, crowd)]
    return json.dumps(r)

def correct(pf, engine, source, out, options, tell, show):
    """Corrects one set of photos. show(info, before, after, photo) gets each one as soon as it is ready."""
    def ready(p, before, after):
        path = p.file.resolve(); show(json.dumps(dict(name=p.name, file=p.file.name, what=p.what, doubles=[n for n in p.group if n != p.name] if p.final else [], details=p.details() if p.what != "already good" else [], final=p.final)), before.read_bytes(), after.read_bytes(), str(path), p.final)
    r = pf.run(source, out, engine=engine, quiet=True, progress=tell, options=pf.Options(**{k: v for k, v in options.items() if v is not None}), on_saved=ready)
    return json.dumps(dict(total=r.total, saved=len(r.photos), left_out=r.left_out, skipped=[n for n, _ in r.skipped], faces=records(pf, r)))
