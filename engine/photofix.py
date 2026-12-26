# ============================== SETTINGS ==============================
# These are the starting choices. Everything here can also be changed in the app window.
PHOTO_FOLDER = ""          # example: r"D:\Wedding photos"
OUTPUT_FOLDER = ""         # empty = a new folder beside it, "<name> - corrected"

FIX_COLOR = True
FIX_LIGHT = True
STRAIGHTEN = True
CLEAN = True               # less grain, more depth, sharpened for print
FIX_RED_EYE = True         # and a light brightening of dull eyes
SKIN = True                # red spots, shine, dark circles, teeth; moles, freckles and bindis stay
EVEN_LIGHT = True          # lifts a person who stands in shadow, judged by how they look in other photos
CROP = False               # off, so the photo stays as you took it: plain empty space, and strangers cut in half at the edge
ENLARGE_SMALL = False      # off, so no photo is altered in size: small photos, for example from WhatsApp: cleaned and larger
MATCH_CAMERAS = True       # phones get the same skin color as the main camera
SOFTEN_CHIN = True         # the shadow line of a double chin, with light only; no face is reshaped
OPEN_CLOSED_EYES = True    # closed and half closed, with the same person's own eyes from another photo
EYES_FORWARD = True        # eyes looking aside in a posed photo, corrected the same way
SMILES = True              # open mouths, and missing smiles where the others smile, with the person's own face from another photo
STRENGTH = "natural"       # light / natural / strong

ONE_OF_SIMILAR = True      # save only the best photo when there are doubles
KEEP_GOOD_AS_IS = True     # copy photos that need nothing, without changing them
BY_EVENT = True            # a folder for each event, by day and time
ALBUM_SIZE = 150           # photos in the "Best for album" view
NAMES = "describe"         # describe: "IMG_1 - eyes opened"   original: "IMG_1"   number: "Wedding 0001"

# When something counts as a problem. Scores run from 0 to 1.
EYES_CLOSED_AT = 0.5       # both eyes must reach this
HALF_CLOSED_AT = 0.72      # open less than this share of how open the person's own eyes usually are
EYES_ASIDE_AT = 14         # degrees the eyes may point beside the lens in a posed photo
AT_THE_LENS = 6            # degrees; corrected eyes must be at least this exact
MOUTH_OPEN_AT = 0.16       # lips apart, by mouth width, without a smile
SIDE_FACE_AT = 22          # degrees; from here the nearer eye decides
HEAD_TURNED_AT = 35        # degrees
LOOKING_AWAY_AT = 0.5
WEAK_SMILE_BELOW = 0.05
BLURRED_BELOW = 12.0
SMALLEST_FACE = 60         # pixels wide; smaller faces are ignored

# When another photo may lend its open eyes.
SAME_PERSON_AT = 0.45      # OpenCV's own limit is 0.363; higher is safer
SAME_IN_DOUBLES = 0.363    # everyone in two photos must match before one is left out as a double
LOOKALIKE_GAP = 0.08       # the match must beat everyone else by this much
MAX_ANGLE_GAP = 12         # degrees
MIN_SIZE_RATIO = 0.7
MAX_LIGHT_GAP = 70         # brightness levels, 0-255

BURST_SECONDS = 30         # doubles are looked for among photos this close together
JPEG_QUALITY = 98          # no visible loss; files are larger than from the camera
PHOTOS_AT_ONCE = 0         # 0 = choose by the computer's processor and memory
# ======================================================================
# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==0.10.21", "opencv-contrib-python==4.10.0.84", "numpy==1.26.4", "pillow==11.3.0", "pillow-heif==1.1.1", "imageio-ffmpeg==0.6.0", "jax==0.4.38", "jaxlib==0.4.38", "sentencepiece==0.2.2", "certifi"]
# ///
"""PhotoFix, test version 13.

Takes a folder of photos and fills one new folder with corrected photos: one of each,
the best where there are doubles, with closed eyes opened using the same person's own
eyes from another photo. Original photos are only ever read. Nothing is uploaded; the
internet is used once, to download the person-matching model.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("GLOG_minloglevel", "3")
import base64, hashlib, html, io, json, queue, shutil, sqlite3, ssl, subprocess, sys, threading, time, urllib.error, urllib.request, webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote
import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
import pillow_heif
from people import crowd_of, folder_name, samples, sort_people

pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = 400_000_000
RAW_TYPES = {".nef", ".cr2", ".cr3", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}
PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
MODEL_DIR = Path(__file__).resolve().parent / "models"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {  # file: (official address, SHA-256 published by OpenCV)
    "face_detection_yunet_2023mar.onnx": (ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79")}


@dataclass
class Options:
    """The checkmarks in the window."""
    color: bool = FIX_COLOR
    light: bool = FIX_LIGHT
    straighten: bool = STRAIGHTEN
    clean: bool = CLEAN
    red_eye: bool = FIX_RED_EYE
    chin: bool = SOFTEN_CHIN
    crop: bool = CROP
    weak: bool = ENLARGE_SMALL
    cameras: bool = MATCH_CAMERAS
    by_event: bool = BY_EVENT
    skin: bool = SKIN
    even: bool = EVEN_LIGHT
    open_eyes: bool = OPEN_CLOSED_EYES
    eyes_forward: bool = EYES_FORWARD
    smiles: bool = SMILES
    one_of_similar: bool = ONE_OF_SIMILAR
    keep_good: bool = KEEP_GOOD_AS_IS
    strength: str = STRENGTH
    names: str = NAMES


class BadPhoto(Exception): """This file cannot be opened as a photo."""
class UserMessage(Exception): """A problem the user can fix, in plain words."""


# ---------------------------------------------------------------- 1. files
@dataclass
class Photo:
    path: Path
    pixels: np.ndarray          # upright RGB
    taken_at: datetime | None
    exif: bytes
    icc: bytes | None
    camera: str = ""
    tagged: bool = False        # the camera wrote down which way was up

def find_photos(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in PHOTO_TYPES and p.is_file() and not p.name.startswith("._"))

def is_srgb(icc: bytes) -> bool:
    """Most photos are sRGB already; converting them again only costs time."""
    try: return icc == SRGB or ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip().lower().startswith("srgb")
    except Exception: return False

def load(path: Path) -> Photo:
    try:
        with Image.open(path) as im:
            icc, exif = im.info.get("icc_profile"), im.getexif(); camera = str(exif.get(272) or "").strip("\0 "); tagged = exif.get(274) in range(1, 9)
            taken = exif.get_ifd(0x8769).get(36867) or exif.get(306)
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                im = im.convert("RGBA"); white = Image.new("RGBA", im.size, "white")
                im = Image.alpha_composite(white, im).convert("RGB")
            elif icc and not is_srgb(icc):
                try:
                    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                   ImageCms.createProfile("sRGB"), outputMode="RGB")
                except ImageCms.PyCMSError:
                    pass
            pixels = np.array(im.convert("RGB"))
        exif[274] = 1; exif[282] = exif[283] = 300.0; exif[296] = 2     # upright, 300 dots per inch
        try: raw = exif.tobytes()
        except Exception: raw = b""
    except Exception as e:
        raise BadPhoto(f"{type(e).__name__}: {e}") from e
    try: when = datetime.strptime(str(taken).strip("\0 ")[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError: when = None
    return Photo(Path(path), pixels, when, raw, icc, camera, tagged)

def turn(photo: Photo, quarters: int) -> Photo:
    """Turns a photo by quarters, to the left. Pixels only change places, so nothing is lost."""
    if quarters % 4: photo.pixels = np.ascontiguousarray(np.rot90(photo.pixels, quarters))
    return photo

def output_name(rel: Path) -> Path:
    """1.jpg stays 1.jpg; 1.heic becomes 1_heic.jpg, so equal names never collide."""
    ext = rel.suffix.lower().lstrip(".")
    return rel if rel.suffix == ".jpg" else rel.with_name(f"{rel.stem}.jpg" if rel.suffix == ".JPG" else f"{rel.stem}_{ext}.jpg")

def check_folders(source: Path, out: Path):
    s, o = Path(source).resolve(), Path(out).resolve()
    if s == o or s in o.parents or o in s.parents:
        raise ValueError("The new folder must be outside the original photo folder.")

def save(photo: Photo, pixels, source_root: Path, out_root: Path) -> Path:
    check_folders(source_root, out_root)
    target = Path(out_root) / output_name(photo.path.relative_to(source_root))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")          # a power cut never leaves half a photo
    Image.fromarray(pixels).save(part, "JPEG", quality=JPEG_QUALITY, subsampling=0, dpi=(300, 300), exif=photo.exif, icc_profile=SRGB)
    os.replace(part, target)
    return target

SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


# ---------------------------------------------------------------- 2. faces
R_UP, R_LO = [160, 159, 158], [144, 145, 153]
L_UP, L_LO = [387, 386, 385], [373, 374, 380]
R_RING = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
L_RING = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
R_LID = [226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25]
L_LID = [446, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255]
R_BROW, L_BROW = [70, 63, 105, 66, 107], [300, 293, 334, 296, 336]
BRIDGE = [168, 6]

@dataclass
class Face:
    box: tuple                  # x, y, width, height
    landmarks: np.ndarray       # 478 points in photo pixels
    identity: np.ndarray
    blink_left: float
    blink_right: float
    smile: float
    looking_away: float
    yaw: float
    pitch: float
    roll: float
    sharpness: float
    eyes_covered: bool
    open: float = .3            # how open the eyes are, height by width
    usual: float = 0.           # how open this person's eyes usually are; 0 = not known
    gx: float = 0.              # where the eyes point, sideways: 0 = at the lens, times 170 = degrees
    gy: float = 0.              # the same, up and down
    middle: float = 0.          # this person's own measure when looking at the lens
    level: float | None = None  # the same, up and down; None = not known
    aside: bool = False         # eyes turned away in a posed photo
    mouth: float = 0.           # how far the lips are apart, by mouth width
    light: float = 0.           # brightness of the skin after correction
    normal: float = 0.          # how bright this person's skin usually is; 0 = not known
    tone: tuple = (0., 0.)      # skin color after correction
    lift: float = 0.            # how much more light this person needs
    gape: bool = False          # mouth open without a smile, in a posed photo
    dull: bool = False          # not smiling while the others do

    def to_json(self):
        d = asdict(self)
        for k in ("landmarks", "identity"):
            d[k] = base64.b64encode(np.asarray(d[k], np.float32).tobytes()).decode()
        return d

    @staticmethod
    def from_json(d):
        un = lambda s: np.frombuffer(base64.b64decode(s), np.float32).copy()
        return Face(**{**d, "box": tuple(d["box"]), "tone": tuple(d["tone"]), "landmarks": un(d["landmarks"]).reshape(-1, 2), "identity": un(d["identity"])})

def problems(face: Face) -> list[str]:
    found = []
    if min(face.blink_left, face.blink_right) >= EYES_CLOSED_AT: found.append("eyes_closed")
    elif face.open < .165 or (face.usual and face.open < face.usual * HALF_CLOSED_AT and face.smile < .8): found.append("half_closed")
    if face.aside and not found: found.append("eyes_aside")
    if face.gape: found.append("mouth_open")
    if abs(face.yaw) >= HEAD_TURNED_AT: found.append("head_turned")
    elif face.looking_away >= LOOKING_AWAY_AT and not found: found.append("looking_away")
    if face.smile < WEAK_SMILE_BELOW: found.append("weak_expression")
    if face.sharpness < BLURRED_BELOW: found.append("blurred")
    return found

def beside(f: Face) -> float:
    """How many degrees the eyes point beside the lens, sideways."""
    return abs(f.gx - f.middle) * 170

def eye_opening(lab, ring, size, u, v, T, B, old, W):
    """Finds the real edges of the open eye in the photo. The measured lid lines are only a first guess, a few pixels off."""
    px = 1 / W; core = (v > T + .3 * (B - T)) & (v < B - .25 * (B - T)) & (u > .1) & (u < .9); disc = core & (old > size * .5) & (old < size * .88); pale = core & (old > size * 1.15)
    under = (v > B + .07) & (v < B + .14) & (u > .2) & (u < .8)
    if disc.sum() < 10 or pale.sum() < 12 or under.sum() < 12: return None
    L = lab[..., 0]; bright = np.percentile(L[pale], 55); pale &= L > bright * .75; white, iris, skin = (np.median(lab[m], 0) for m in (pale, disc, under)); d = [np.linalg.norm((lab - c) * (.6, 1.3, 1.3), axis=2) for c in (white, iris, skin)]
    eye = np.where(old < size * 1.04, (np.minimum(d[1], d[0]) < d[2]) | (L < iris[0]), (d[0] < d[2]) & (L > (white[0] + iris[0]) / 2))
    def smooth(us, off, line, power, first=6):
        us, off = np.array(us), np.array(off); fit = np.ones(len(us), bool)
        for _ in range(5):
            if fit.sum() < first: return None
            q = np.polyfit(us[fit] - .5, off[fit], power); miss = np.abs(np.polyval(q, us - .5) - off); fit = miss < max(2.5 * np.median(miss[fit]), 1.2 * px)
        return line + np.clip(np.polyval(q, np.clip(u, us[0], us[-1]) - .5), -.13, .13)
    # upper lid: the lash line is a dark line under skin. Its top is visible everywhere, also above the pupil; its thickness is measured over the white
    us, tops, wide, low_u, low = [], [], [], [], []
    for c in np.arange(.08, .93, max(1.5 * px, .012)):
        col = np.abs(u - c) < .75 * px + .002; order = np.argsort(v[col]); z, l, good = (k[col][order] for k in (v - T, L, eye)); near = np.nonzero((z > -.1) & (z < .07))[0]
        if len(near) >= 6:
            k = near[int(np.argmin(l[near] + 60 * np.abs(z[near])))]; over = l[(z < z[k] - .06) & (z > z[k] - .16)]
            if len(over) > 3 and np.median(over) > l[k] + 18:
                up = k; half = (np.median(over) + l[k]) / 2
                while up > 0 and l[up] < half: up -= 1
                if up > 0:
                    a = z[up] + (z[up + 1] - z[up]) * np.clip((l[up] - half) / max(l[up] - l[up + 1], 1e-3), 0, 1); us.append(c); tops.append(a)
                    if abs(c - ring[1]) > size * 1.15:
                        dn = k; half = (white[0] + l[k]) / 2
                        while dn < len(l) - 1 and l[dn] < half: dn += 1
                        if z[dn] < .12: wide.append(z[dn] - a)
        z = (v - B)[col][order]; near = (z > -.085) & (z < .085)
        if near.sum() >= 6: score = np.cumsum(np.where(good[near], 1, -1)); k = int(np.argmax(score)); low_u.append(c); low.append(z[near][k] if score[k] > 0 else -.085)
    if len(us) < 14 or len(wide) < 5 or len(low_u) < 14 or np.percentile(wide, 80) - np.percentile(wide, 20) > .07: return None
    high, bottom = smooth(us, tops, T, 4), smooth(low_u, low, B, 4); return None if high is None or bottom is None else (high + np.median(wide), bottom)

def turn_eyes(img, face: Face, dx: float, dy: float = 0.):
    """Moves the iris inside the eye by a share of the eye's width. The iris is lifted out, the white behind it is filled from the
    person's own eye white, and the iris is set down again at full sharpness. Lids, lashes and skin do not change. None if it cannot be done cleanly."""
    out = img.copy(); l = face.landmarks.astype(np.float64)
    for ring, iris, a, b in ((R_RING, 468, 33, 133), (L_RING, 473, 362, 263)):
        A, axis = l[a], l[b] - l[a]; W = np.linalg.norm(axis)
        if W < 14: return None
        px = 1 / W; e = axis / W; n = np.array([-e[1], e[0]]); uv = lambda q: np.stack([(q - A) @ e / W, (q - A) @ n / W], 1); p = uv(l[ring])
        top, low = p[:9], np.vstack([p[8:], p[:1]]); top, low = top[np.argsort(top[:, 0])], low[np.argsort(low[:, 0])]
        c = uv(l[iris][None])[0]; rad = np.linalg.norm(l[iris + 1:iris + 5] - l[iris], axis=1).mean() / W; to = c + (dx, dy)
        if not .17 < to[0] < .83: return None
        g = int(W * .2) + 4; x0, y0 = np.maximum(l[ring].min(0) - g, 0).astype(int); x1, y1 = np.minimum(l[ring].max(0) + g, img.shape[1::-1]).astype(int); part = img[y0:y1, x0:x1].astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]; q = np.stack([xx, yy], 2) - A; u, v = q @ e / W, q @ n / W; T, B = np.interp(u, *top.T), np.interp(u, *low.T); old = np.hypot(u - c[0], v - c[1])
        lab = cv2.cvtColor(cv2.GaussianBlur(np.uint8(part), (0, 0), max(W * .004, .5)), cv2.COLOR_RGB2LAB).astype(np.float32); grey = lab[..., 0]
        # where the iris really is and how large: the circle with the strongest edge towards the white, near the measured one
        ang = np.radians(np.r_[-42:43:7, 138:223:7]); ca, sa = np.cos(ang), np.sin(ang); best = (0., c[0], c[1], rad * 1.05); gap = max(.022, 1.2 * px)
        def look(cx, cy, z):
            qu, qv = cx + z * ca, cy + z * sa; ok = (qu > .03) & (qu < .97) & (qv > np.interp(qu, *top.T) + .02) & (qv < np.interp(qu, *low.T) - .01); X_, Y_ = (A[i] + qu * W * e[i] + qv * W * n[i] - o_ for i, o_ in ((0, x0), (1, y0)))
            return np.where(ok, cv2.remap(grey, np.float32(X_)[None], np.float32(Y_)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0], np.nan)
        for z in np.arange(.82, 1.36, .045) * rad:
            for cx in c[0] + np.arange(-.05, .051, .01):
                for cy in c[1] + np.arange(-.03, .031, .015):
                    step = look(cx, cy, z + gap) - look(cx, cy, z - gap); ok = np.isfinite(step)
                    if ok.sum() >= 7: score = float(np.clip(step[ok], -20, 70).mean()) * min(1, ok.sum() / 13); best = max(best, (score, cx, cy, z))
        if best[0] < 8: return None
        shift = np.array(best[1:3]) - c; c = np.array(best[1:3]); to = to + shift * (1, 1); size = best[3]; old = np.hypot(u - c[0], v - c[1])
        found = eye_opening(lab, (0, c[0]), size, u, v, T, B, old, W)
        if found is None: return None
        T, B = found; inside = (v > T) & (v < B) & (u > 0) & (u < 1); t = np.clip((v - T) / np.maximum(B - T, .02), 0, 1); deep = np.minimum(v - T, B - v)
        # the white behind the iris: a smooth continuation of the white that is visible
        white = inside & (old > size * 1.12) & (deep > .025) & (u > .1) & (u < .9)
        if white.sum() < 20: return None
        white &= grey > np.percentile(grey[white], 60) * .78
        X = lambda m: np.stack([np.ones(m.sum()), t[m] - .5, (t[m] - .5) ** 2], 1); f = np.linalg.solve(X(white).T @ X(white) + np.diag([1e-3, .4, .8]) * max(white.sum() * .05, 1), X(white).T @ part[white])
        fill = np.clip((X(np.ones_like(white)) @ f).reshape(part.shape), np.percentile(part[white], 8, axis=0), np.percentile(part[white], 97, axis=0)); soft = max(1.1 * px, size * .06)
        gone = cv2.GaussianBlur(np.float32((old < size * 1.06 + 1.6 * soft + px) & (u > .02) & (u < .98)), (0, 0), max(soft * W * .4, .5))[..., None]; eye = part * (1 - gone) + fill * gone
        # the iris itself, sharp and unchanged; the parts a lid covered before continue in the color of the same ring
        du, dv = u - to[0], v - to[1]; new = np.hypot(du, dv); seen = inside & (deep > .02 + .5 * px) & (old < size * 1.1); rings = np.arange(0, size * 1.12, max(size * .07, px)); tone = []
        for z in rings: m = seen & (np.abs(old - z) < max(size * .06, px)); tone.append(np.median(part[m], 0) if m.sum() > 3 else (tone[-1] if tone else np.zeros(3)))
        plain = np.dstack([np.interp(new, rings, np.array(tone)[:, k]) for k in range(3)]); su, sv = u - dx, v - dy
        mx, my = (np.float32(A[i] + su * W * e[i] + sv * W * n[i] - o_) for i, o_ in ((0, x0), (1, y0))); sharp = cv2.remap(part, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        sure = cv2.remap(np.float32(np.clip((deep - .012) / .025, 0, 1) * inside), mx, my, cv2.INTER_LINEAR); disc = inside & (new < size)
        if disc.sum() < 12 or sure[disc].mean() < .3: return None
        value = sharp * sure[..., None] + plain * (1 - sure[..., None]); on = np.clip((size + .3 * soft - new) / soft + .5, 0, 1)[..., None]
        done = eye * (1 - on) + value * on; fresh = np.maximum(gone, on)
        m = np.clip(np.minimum(np.minimum(v - T, B - v), np.minimum(u, 1 - u)) / px / 1.2 + .5, 0, 1)[..., None] * (fresh > .004)
        # a hairline of the old iris right at the lower lid: covered with the skin just below it
        below = (v > B - px) & (v < B + max(.05, 4 * px)) & (u > .1) & (u < .9); skin = np.median(part[(v > B + .07) & (v < B + .14) & (u > .2) & (u < .8)], 0).mean(); tone_ = part[(old < size * .9) & inside & (deep > .03)].mean(1); iris_ = np.median(tone_) if len(tone_) else 0
        hair = below & (old < size * 1.12) & (new > size * .97) & (part.mean(2) < skin - .25 * (skin - iris_)); hold = cv2.GaussianBlur(cv2.dilate(np.uint8(hair), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .7)[..., None] * (v > B - px)[..., None]
        drop = max(.055, 4.5 * px) * W; lift = cv2.remap(part, np.float32(xx - x0 + n[0] * drop), np.float32(yy - y0 + n[1] * drop), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        done = done * (1 - hold * (1 - m)) + lift * hold * (1 - m); m = np.maximum(m, hold)
        # nothing of the old iris may be left in the white
        clear = inside & (new > size * 1.12 + 2 * px) & (old < size * 1.25) & (deep > .018 + px) & (u > .06) & (u < .94); tint = np.median(done[white], 0).mean()
        if clear.sum() > 10 and ((done * m + part * (1 - m))[clear].mean(1) < tint * .72).mean() > .05: return None
        out[y0:y1, x0:x1] = np.where(m > 0, np.uint8(np.clip(part * (1 - m) + done * m + .5, 0, 255)), img[y0:y1, x0:x1])
    return out

def judge_eyes(shots):
    """Compares everyone's eyes with their own eyes in the other photos, and finds eyes turned away in posed photos."""
    faces = [f for s in shots for f in s.faces]
    if faces:
        who = np.stack([f.identity / (np.linalg.norm(f.identity) + 1e-9) for f in faces]); how = np.array([f.open for f in faces])
        gaze, up, yaws = (np.array([getattr(f, n) for f in faces]) for n in ("gx", "gy", "yaw")); lit = np.array([f.light for f in faces]); fair = np.array([abs(f.yaw) < 50 and not f.eyes_covered for f in faces])
        for i in range(0, len(faces), 500):
            for f, near in zip(faces[i:i + 500], who[i:i + 500] @ who.T >= SAME_PERSON_AT):
                calm = near & fair & (np.abs(yaws) < 20) & (np.abs(gaze) < .1); f.middle = float(np.median(gaze[calm])) if calm.sum() >= 4 else 0.; f.level = float(np.median(up[calm])) if calm.sum() >= 4 else None
                own = how[near & fair]; mine = lit[near & (lit > 0)]; f.normal = float(np.median(mine)) if len(mine) >= 4 else 0.; f.usual = float(np.percentile(own, 75)) if len(own) >= 3 else 0.
    for s in shots:
        for f in s.faces:
            others = [o for o in s.faces if o is not f]; camera = sum(beside(o) < EYES_ASIDE_AT and abs(o.yaw) < 25 for o in others)
            # posed: most others look at the lens, or everybody stands straight and looks at another photographer
            posed = (camera >= len(others) / 2 and abs(f.yaw) <= (20 if others else 14)) or (np.mean([abs(o.yaw) <= 12 for o in s.faces]) >= .7 and abs(f.yaw) <= 12)
            f.lift = 0.
            f.gape = f.mouth >= MOUTH_OPEN_AT and f.smile < .55 and abs(f.yaw) <= 25 and f.looking_away < .45
            f.dull = bool(others) and f.smile < .32 and abs(f.yaw) <= 20 and not f.eyes_covered and sum(o.smile >= .5 for o in others) >= .6 * len(others)
            f.aside = bool(posed and f.box[2] >= 100 and (beside(f) >= EYES_ASIDE_AT or (f.level is not None and abs(f.gy - f.level) > .085)) and not f.eyes_covered and min(f.blink_left, f.blink_right) < .4)
            # in shadow: darker than this same person usually is, while the others here are not
            if f.normal and f.light and f.light < f.normal * .84 and any(o.normal and o.light > o.normal * .93 for o in others): f.lift = float(min((f.normal * .95 / f.light - 1) * .75, .35))

def same_person_score(a: Face, b: Face) -> float:
    return float(a.identity @ b.identity / (np.linalg.norm(a.identity) * np.linalg.norm(b.identity) + 1e-9))

def download(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as r: return r.read()
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLError): raise
        import certifi                              # some computers have no certificate list Python can find
        with urllib.request.urlopen(url, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as r: return r.read()

def model_bytes(name: str, url: str, digest: str) -> np.ndarray:
    path, ok = MODEL_DIR / name, lambda b: hashlib.sha256(b).hexdigest() == digest
    data = path.read_bytes() if path.exists() else b""
    if not ok(data):
        print("Downloading the person-matching model (one time only)...")
        try: data = download(url)
        except OSError as e: raise UserMessage(f"Could not download {name}. Check your internet and try again. ({e})")
        if not ok(data): raise UserMessage(f"The downloaded file {name} is not the official one, so it was not used. Try again later.")
        MODEL_DIR.mkdir(exist_ok=True); path.write_bytes(data)
    return np.frombuffer(data, np.uint8)

def opening(l, up, lo, a, b) -> float:
    return float(np.mean([np.linalg.norm(l[i] - l[j]) for i, j in zip(up, lo)]) / (np.linalg.norm(l[a] - l[b]) + 1e-6))

def patch(img, xy, r):
    x, y = int(xy[0]), int(xy[1]); r = max(int(r), 1)
    return img[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, img.shape[2] if img.ndim == 3 else 1)

def covered(crop, l, yaw=0.) -> bool:
    """True for glasses, hair or cloth over the eyes. A hand has skin color and can be missed."""
    side = 0 if abs(yaw) < SIDE_FACE_AT else 1 if yaw > 0 else -1       # 1: only the eye on the left of the picture is near
    span = max(np.linalg.norm(l[33] - l[263]), np.linalg.norm(l[10] - l[152]) * .45 if side else 0)
    a = np.degrees(np.arctan2(*(l[263] - l[33])[::-1])); middle = (l[33] + l[263]) / 2
    m = cv2.getRotationMatrix2D(tuple(float(v) for v in middle), a, 200 / span); m[:, 2] += np.array([150, 80]) - middle
    face = cv2.warpAffine(crop, m, (300, 240), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    p = l @ m[:, :2].T + m[:, 2]
    # a glasses frame crosses the nose bridge as a line
    left, right = (p[133][0], p[362][0]) if not side else (p[133][0], p[168][0]) if side > 0 else (p[168][0], p[362][0])
    x0, x1 = int(left * .75 + right * .25), int(left * .25 + right * .75) + 1
    y0, y1 = int(min(p[107][1], p[336][1]) + 12), int(p[197][1])
    gray = cv2.GaussianBlur(cv2.cvtColor(face, cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float32)
    strip = gray[y0:y1, x0:x1]
    if strip.size and np.abs(np.diff(strip.mean(1))).max(initial=0) > 11: return True
    # skin between the eye and the cheek should look like the cheek
    lab = cv2.cvtColor(face, cv2.COLOR_RGB2LAB).astype(np.float32)
    for under, cheek in ((230, 50), (450, 280)) if not side else ((230, 50),) if side > 0 else ((450, 280),):
        a_, b_ = (np.median(patch(lab, p[i], 6), 0) for i in (under, cheek))
        if np.hypot(*(a_ - b_)[1:]) > 20 or abs(a_[0] - b_[0]) > 75: return True
    return False

class Engine:
    """Holds the face models. `identify` can be swapped in tests."""
    def __init__(self, identify=None):
        import mediapipe  # noqa: F401  loaded here, so a problem shows at the start
        self._own, self._mine = threading.local(), identify
        self._files = {n: model_bytes(n, *MODELS[n]) for n in MODELS if identify is None or "yunet" in n}
        path = MODEL_DIR / "face_recognition_sface_2021dec.onnx"        # a short name also works in folders with special letters
        self._sface = os.path.relpath(path) if Path.cwd() == path.parent.parent else str(path)
        self.tools()

    def tools(self):
        """The models cannot be shared between photos worked on at the same time, so each thread has its own."""
        t = self._own
        if not hasattr(t, "mesh"):
            import mediapipe as mp
            none = np.zeros(0, np.uint8); yunet, *sface = self._files.values(); t.identify = self._mine
            t.detector = cv2.FaceDetectorYN.create("onnx", yunet, none, (320, 320), .7, .3, 500)
            if sface:
                sf = cv2.FaceRecognizerSF.create(self._sface, "")      # this OpenCV version loads it only by file name
                t.identify = lambda bgr, row: sf.feature(sf.alignCrop(bgr, row)).flatten().copy()
            t.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1, min_detection_confidence=.3)
            t.people = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
        return t

    def upright(self, photo: Photo) -> int:
        """How many quarters to turn a photo that lies on its side. Faces tell which way is up; 0 when in doubt."""
        small = cv2.cvtColor(shrink(shrink(photo.pixels, 1920)[0], 800)[0], cv2.COLOR_RGB2BGR); detector = self.tools().detector; seen = []
        for k in range(4):
            im = np.ascontiguousarray(np.rot90(small, k)); detector.setInputSize(im.shape[1::-1]); got = detector.detect(im)[1]; up = []
            for r in ([] if got is None else got):
                d = (r[10:12] + r[12:14] - r[4:6] - r[6:8]) / 2                     # from the eyes to the mouth
                if r[14] > .8 and r[2] >= 26 and d[1] > .85 * np.hypot(*d): up.append(float(r[14]))
            seen.append(up)
            if k == 0 and len(up) >= 2: return 0                                    # several upright faces: nothing to do
        best = max(range(4), key=lambda k: sum(seen[k])); need = 2 if photo.tagged else 1       # someone may really be lying down, so a camera's own word counts more than one face
        return best if len(seen[best]) >= max(need, 3 * len(seen[0])) else 0

    def find_faces(self, photo: Photo) -> list[Face]:
        img = photo.pixels; h, w = img.shape[:2]; rows = []; detector = self.tools().detector; middle, _ = shrink(img, 1920)
        for side in (1920, 512):                    # small faces, then very large ones
            small = cv2.cvtColor(shrink(middle, side)[0], cv2.COLOR_RGB2BGR); k = small.shape[1] / w
            detector.setInputSize(small.shape[1::-1])
            got = detector.detect(small)[1]
            for r in ([] if got is None else got): r = r.copy(); r[:14] /= k; rows.append(r)
        rows.sort(key=lambda r: -r[14]); keep = []
        for r in rows:
            if all(overlap(r[:4], q[:4]) < .35 for q in keep): keep.append(r)
        def careful(r):                             # one difficult face is left as it is; it never costs the whole photo
            try: return self._measure(img, r)
            except (cv2.error, ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): return None
        faces = [careful(r) for r in keep if r[2] >= SMALLEST_FACE]
        return sorted((f for f in faces if f), key=lambda f: -f.box[2])

    def _measure(self, img, row) -> Face | None:
        H, W = img.shape[:2]; x, y, w, h = row[:4]; side = max(w, h) * 1.7; c = np.array([x + w / 2, y + h / 2])
        x0, y0 = np.maximum(c - side / 2, 0).astype(int); x1, y1 = np.minimum(c + side / 2, (W, H)).astype(int)
        if min(x1 - x0, y1 - y0) < 20: return None
        k = 480 / side
        crop = cv2.resize(img[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        got = self.tools().mesh.process(crop).multi_face_landmarks
        if not got: return None
        ch, cw = crop.shape[:2]
        l3 = np.array([(p.x * cw, p.y * ch, p.z * cw) for p in got[0].landmark], np.float32); l = l3[:, :2]
        full = l / [cw, ch] * [x1 - x0, y1 - y0] + [x0, y0]
        mid = full[[33, 263, 61, 291]].mean(0)
        if not (x - .1*w < mid[0] < x + 1.1*w and y < mid[1] < y + h): return None     # found a neighbour instead
        ax, up = l3[263] - l3[33], l3[152] - l3[10]
        yaw, pitch = np.degrees(np.arctan2(ax[2], np.hypot(*ax[:2]))), np.degrees(np.arctan2(up[2], np.hypot(*up[:2])))
        blink = lambda e: float(np.clip((.19 - e) / .12, 0, 1))
        iris = np.mean([(l[c_] - l[a]) @ (l[b] - l[a]) / (np.sum((l[b] - l[a]) ** 2) + 1e-6) for c_, a, b in ((468, 33, 133), (473, 362, 263))])
        away = abs(yaw + (iris - .5) * 170) / 50; gx = float(iris - .5 + yaw / 170)
        gy = float(np.mean([(l[c_] - (l[a] + l[b]) / 2) @ np.array([-(l[b] - l[a])[1], (l[b] - l[a])[0]]) / (np.sum((l[b] - l[a]) ** 2) + 1e-6) for c_, a, b in ((468, 33, 133), (473, 362, 263))]))
        e = (l[263] - l[33]) / np.linalg.norm(l[263] - l[33]); down = np.array([-e[1], e[0]]); width = np.linalg.norm(l[61] - l[291])
        lift = (l[[13, 14]].mean(0) - l[[61, 291]].mean(0)) @ down / (width + 1e-6)
        smile = np.clip((lift + .02) / .16, 0, 1) * .5 + np.clip((width / np.linalg.norm(l[33] - l[263]) - .5) / .25, 0, 1) * .5
        fc = cv2.resize(crop[int(l[10][1]) if l[10][1] > 0 else 0:max(int(l[152][1]), 1), max(int(l[234][0]), 0):max(int(l[454][0]), 1)], (160, 200), interpolation=cv2.INTER_AREA) \
            if min(l[454][0] - l[234][0], l[152][1] - max(l[10][1], 0)) > 5 else crop
        sharp = cv2.Laplacian(cv2.cvtColor(fc, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()
        # identity needs only the area around the face, which saves converting the whole photo
        r = row.copy(); r[:2] -= (x0, y0); r[4:14:2] -= x0; r[5:14:2] -= y0; r[:14] *= k
        ident = np.asarray(self.tools().identify(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), r), np.float32)
        tall = np.linalg.norm(l[10] - l[152]); eyes = []
        for up_, lo_, a_, b_ in ((L_UP, L_LO, 263, 362), (R_UP, R_LO, 33, 133)):
            wide = np.linalg.norm(l[a_] - l[b_]); how = opening(l, up_, lo_, a_, b_); eyes.append((how, how * wide / max(wide, tall * .155 if abs(yaw) > SIDE_FACE_AT else 0)))
        if abs(yaw) > SIDE_FACE_AT: eyes = [eyes[1 if yaw > 0 else 0]] * 2         # the far eye is half hidden: trust the near one
        return Face(tuple(float(v) for v in row[:4]), full.astype(np.float32), ident, blink(eyes[0][0]), blink(eyes[1][0]), float(smile),
                    float(np.clip(away, 0, 1)), float(yaw), float(pitch), float(np.degrees(np.arctan2(e[1], e[0]))),
                    float(sharp), bool(covered(crop, l, yaw)), float(eyes[0][1] + eyes[1][1]) / 2, mouth=float(np.linalg.norm(l[13] - l[14]) / (width + 1e-6)), gx=gx, gy=gy)

    # ------------------------------------------------------------ 5. eyes
    def open_eyes(self, target_pixels, target: Face, donor_pixels, donor: Face):
        """Returns a copy with the donor's eyes blended in, or None if it would not look right."""
        out = target_pixels.copy()
        t = target.landmarks; tall = np.linalg.norm(t[10] - t[152])
        for ring, lid, brow, corners in ((R_RING, R_LID, R_BROW, (33, 133)), (L_RING, L_LID, L_BROW, (263, 362))):
            if abs(target.yaw) > SIDE_FACE_AT and np.linalg.norm(t[corners[0]] - t[corners[1]]) < tall * .09: continue      # the far eye can hardly be seen
            done = blend_eye(out, target.landmarks, donor_pixels, donor.landmarks, ring, lid, brow, corners)
            if done is None: return None
            (y0, x0), piece = done; out[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece
        near = self.look_again(out, target)
        if not near or max(near[0].blink_left, near[0].blink_right) >= EYES_CLOSED_AT: return None
        kinds = problems(target)                    # it must really be better than before
        if "half_closed" in kinds and near[0].open < target.open * 1.15: return None
        if abs(target.yaw) <= 20:                   # open eyes must also look at the lens
            exact = self.face_camera(out, target)
            if exact is not None: return exact
            if "eyes_aside" in kinds: return None
        return out

    turn_limit = .2             # share of the eye's width

    def face_camera(self, pixels, target: Face):
        """Turns the eyes to the lens: measures, moves, and measures again. None if they do not end up at the lens."""
        now = self.look_again(pixels, target); moved = np.zeros(2); start = pixels
        for _ in range(4):
            if not now: return None
            f = now[0]; dx, dy = target.middle - f.gx, 0. if target.level is None else float(np.clip(target.level - f.gy, -.06, .06))
            if abs(dy) < .035: dy = 0.
            if abs(dx) * 170 <= AT_THE_LENS and not dy: return pixels
            moved += (dx, dy)
            if abs(moved[0]) > self.turn_limit + (.05 if _ else 0) or abs(moved[1]) > .07: return None
            if not _: first = f
            pixels = turn_eyes(start, first, *moved)          # always from the untouched eye, so nothing gets blurred twice
            if pixels is None: return None
            now = self.look_again(pixels, target)
        return pixels if now and abs(now[0].gx - target.middle) * 170 <= AT_THE_LENS * 1.4 else None

    def look_again(self, out, target: Face):
        """Measures the changed face, so a bad result is never used."""
        x, y, w, h = target.box; m = .8
        X0, Y0 = max(int(x - w * m), 0), max(int(y - h * m), 0)
        again = self.find_faces(Photo(Path("check"), out[Y0:int(y + h * (1 + m)), X0:int(x + w * (1 + m))], None, b"", None))
        near = [f for f in again if overlap((f.box[0] + X0, f.box[1] + Y0, *f.box[2:]), target.box) > .4]
        return near

    def change_face(self, target_pixels, target: Face, donor_pixels, donor: Face):
        """Returns a copy with the person's better expression from a similar shot, or None if it would not look right."""
        a, b = donor.landmarks, target.landmarks; m = similarity(a[FIT].astype(float), b[FIT].astype(float), np.array(FIT_WEIGHT)); moved = a @ m[:, :2].T + m[:, 2]
        tall = np.linalg.norm(b[10] - b[152])       # chin and cheeks must fall in the same place, or it would look like another face
        if np.linalg.norm(moved[152] - b[152]) > tall * .055 or max(np.linalg.norm(moved[i] - b[i]) for i in (234, 454)) > tall * .06: return None
        done = blend_face(target_pixels, target.landmarks, donor_pixels, donor.landmarks)
        if done is None: return None
        out = target_pixels.copy(); (y0, x0), piece = done; out[y0:y0 + piece.shape[0], x0:x0 + piece.shape[1]] = piece
        near = self.look_again(out, target)
        if not near or max(near[0].blink_left, near[0].blink_right) >= EYES_CLOSED_AT or (target.dull and near[0].smile < target.smile + .15) or (near[0].mouth > .12 and near[0].smile < .55): return None
        if beside(near[0]) > EYES_ASIDE_AT and abs(target.yaw) <= 20: exact = self.face_camera(out, target); out = out if exact is None else exact
        before = self.look_again(target_pixels, target)      # still clearly the same person, compared in the same light
        return out if before and same_person_score(near[0], before[0]) >= SAME_PERSON_AT else None

def overlap(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]); h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0); return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

def similarity(src, dst, weight):
    """Best scale, rotation and shift from src points to dst points."""
    w = weight / weight.sum(); a, b = src - w @ src, dst - w @ dst
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    s = (w * za.conj() * zb).sum() / (w * abs(za) ** 2).sum()
    r = np.array([[s.real, -s.imag], [s.imag, s.real]]); return np.hstack([r, (w @ dst - r @ (w @ src))[:, None]])

FIT, FIT_WEIGHT = [33, 133, 362, 263, 168, 6, 234, 454, 127, 356], [3., 3, 3, 3, 2, 2, 1, 1, 1, 1]
INNER = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 383, 372, 345, 352, 376, 433, 434, 430, 431, 262, 428, 199, 208, 32, 211, 210, 214, 213, 147, 123, 116, 143, 156]

def blend_eye(target, tl, donor, dl, ring, lid, brow, corners):
    width = np.linalg.norm(tl[corners[0]] - tl[corners[1]])
    return blend(target, tl, donor, dl, list(corners) + brow + BRIDGE, [4., 4.] + [1.] * 7, lid, width, brow)

def blend_face(target, tl, donor, dl):
    """The middle of the face, from the brows to the chin. The outline of the face and the hair stay as they are."""
    return blend(target, tl, donor, dl, FIT, FIT_WEIGHT, INNER, np.linalg.norm(tl[33] - tl[263]) * .55, None)

def blend(target, tl, donor, dl, points, weight, outline, width, brow):
    if width < 8: return None
    m = similarity(dl[points].astype(float), tl[points].astype(float), np.array(weight)); moved = dl @ m[:, :2].T + m[:, 2]
    # the area to change covers the features of both photos
    shape = np.vstack([tl[outline], moved[outline]]); pad = width * .7
    x0, y0 = np.maximum(shape.min(0) - pad, 0).astype(int); x1, y1 = np.minimum(shape.max(0) + pad, target.shape[1::-1]).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    base = target[y0:y1, x0:x1]; size = (x1 - x0, y1 - y0); m[:, 2] -= (x0, y0)
    scale = np.hypot(m[0, 0], m[1, 0]); source = donor
    if scale < .6:                                  # shrink smoothly before moving
        k = max(scale * 1.2, .05); source = cv2.resize(donor, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); m[:, :2] /= k
    eye = cv2.warpAffine(source, m, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    feather = max(width * .07, 1.); mask = np.zeros(size[::-1], np.uint8); keep = np.zeros_like(mask)
    for part in ((tl[outline], moved[outline]) if brow else (tl[outline],)): cv2.fillPoly(mask, [np.int32(np.round(part - (x0, y0)))], 255)
    if brow:                                        # eyes only: keep clear of the brow
        cv2.polylines(keep, [np.int32(tl[brow] - (x0, y0))], False, 255, max(int(width * .2), 1))
        keep = cv2.dilate(keep, np.ones((int(feather * 3) | 1,) * 2, np.uint8)); mask[keep > 0] = 0
    grow = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(width * (.3 if brow else .16)) | 1,) * 2))
    ring_px = (grow > 0) & (mask == 0) & (keep == 0)
    # match color and brightness from the skin around it, allowing a gentle slope across it
    t, d = (cv2.GaussianBlur(i, (0, 0), max(width * .05, .8)).astype(np.float32) for i in (base, eye)); every = (t - d)
    if not brow and ring_px.any():                  # hair and scarf beside the face do not count as skin
        near = np.linalg.norm(every - np.median(every[ring_px], 0), axis=2) < 34; fair = (ring_px & near).sum() / ring_px.sum(); ring_px &= near
        if fair < .7: return None
    if ring_px.sum() < 30: return None
    yy, xx = np.nonzero(ring_px); A = np.stack([np.ones(len(xx)), xx / size[0] - .5, yy / size[1] - .5], 1); gap = every[ring_px]
    if np.abs(np.median(gap, 0)).max() > MAX_LIGHT_GAP * (1 if brow else .7): return None
    coef = np.linalg.lstsq(A, gap, rcond=None)[0]
    if np.abs(gap - A @ coef).mean() > (16 if brow else 10): return None       # hair, frames or shadow in the way
    gy, gx = np.mgrid[:size[1], :size[0]].astype(np.float32)
    shift = np.stack([gx * 0 + 1, gx / size[0] - .5, gy / size[1] - .5], 2) @ coef.astype(np.float32)
    level = np.clip(eye.astype(np.float32) / np.maximum(np.median(d[ring_px], 0), 1), 0, 1.15)
    eye = eye + shift * level                       # dark lashes and pupils stay dark
    # match softness, then grain
    detail = lambda i: float(np.std((i.astype(np.float32) - cv2.GaussianBlur(i, (0, 0), 1.2).astype(np.float32))[ring_px]))
    have, want = detail(np.uint8(np.clip(eye, 0, 255))), detail(base)
    if want < have * .7:
        eye = cv2.GaussianBlur(eye.astype(np.float32), (0, 0), float(np.clip(.45 * have / max(want, .3), .4, 1.4)))
    elif want > have * 1.2:
        eye = eye + np.random.default_rng(0).normal(0, (want ** 2 - have ** 2) ** .5, eye.shape[:2])[..., None]
    soft = cv2.GaussianBlur(mask, (0, 0), feather).astype(np.float32) / 255; soft[(keep > 0) | (soft < .01)] = 0
    if brow:                                        # fade out near the brow instead of stopping sharply
        soft = soft * np.clip(cv2.distanceTransform(np.uint8(keep == 0), cv2.DIST_L2, 3) / (feather * 1.5), 0, 1)
    soft = soft[..., None]; mixed = np.uint8(np.clip(base * (1 - soft) + eye * soft + .5, 0, 255))
    return (y0, x0), np.where(soft > 0, mixed, base)


# ---------------------------------------------------------------- 3. color and light
@dataclass
class Recipe:
    temperature: float = 0.     # + warmer, - cooler
    tint: float = 0.            # + pinker, - greener
    exposure: float = 1.        # brightness multiplier for the middle tones
    shadows: float = 0.
    highlights: float = 0.
    contrast: float = 0.        # haze to remove from the darks
    saturation: float = 1.
    denoise: float = 0.
    clarity: float = 0.         # depth: local contrast
    sharpen: float = 0.
    tilt: float = 0.            # degrees
    red_eye: bool = False
    chin: bool = False          # someone has a double-chin shadow
    skin: bool = False          # someone's skin or teeth need a little work
    crop: tuple = ()            # left, top, right, bottom as shares of the photo
    scale: float = 1.           # enlargement of a small photo
    fringe: bool = False        # purple or green edges beside bright areas
    turn: int = 0               # quarters to the left, for a photo that lies on its side

def shrink(img, side=1024):
    k = min(1., side / max(img.shape[:2]))
    return (cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img), k

def gains(r: Recipe): return np.array([1 + r.temperature + r.tint / 2, 1 - r.tint / 2, 1 - r.temperature + r.tint / 2])

def find_white_balance(small, faces, k):
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32); L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    ok = (L > 60) & (L < 245) & (np.hypot(a, b) < 22)
    for f in faces:                                 # skin must not steer the color
        x, y, w, h = (np.array(f.box) * k); ok[int(max(y - h * .3, 0)):int(y + h * 1.6), int(max(x - w * .3, 0)):int(x + w * 1.3)] = False
    share = ok.mean()
    if share < .06: return 0., 0.                   # stage or party light: keep the mood
    # bad light colors the dark, middle and bright greys alike; a painted wall colors only one of them
    level = (L // 32).astype(int); casts = [np.array([np.median(a[m]), np.median(b[m])]) * 153 / np.median(L[m]) for m in (ok & (level == n) for n in range(1, 8)) if m.mean() > .02]
    if len(casts) < 3: return 0., 0.
    main = np.median(casts, 0); size = np.hypot(*main)
    if size < 2.5: return 0., 0.
    along = np.array(casts) @ main / size
    if np.percentile(along, 25) < size * .35: return 0., 0.
    ma, mb = main * min(np.percentile(along, 30) / size, 1)
    even = np.exp(-(max(np.hypot(a[ok] - ma, b[ok] - mb).mean() - 3, 0) / 6) ** 2)
    grey = cv2.cvtColor(np.float32([[[60, ma, mb]]]), cv2.COLOR_LAB2RGB)[0, 0]
    g = grey.mean() / np.maximum(grey, .05); amount = (.45 + .43 * even) * min(share / .15, 1)
    t = float(np.clip((g[0] - g[2]) / 2 * amount, -.2, .2)); ti = float(np.clip(((g[0] + g[2]) / 2 - g[1]) * amount, -.12, .12))
    if faces:                                       # never push natural skin away from natural
        skin = np.median(np.vstack([patch(small, f.landmarks[i] * k, f.box[2] * k * .05) for f in faces for i in (50, 280)]), 0)
        hue = lambda c: np.degrees(np.arctan2(*cv2.cvtColor(np.float32([[c / 255]]), cv2.COLOR_RGB2LAB)[0, 0][:0:-1]))
        after = np.clip(skin * gains(Recipe(t, ti)), 0, 255)
        if 25 < hue(skin) < 75 and not 25 < hue(after) < 75: t, ti = t * .3, ti * .3
    return t, ti

def find_tilt(gray):
    diag = np.hypot(*gray.shape)
    lines = cv2.HoughLinesP(cv2.Canny(gray, 60, 160), 1, np.pi / 1800, 90, minLineLength=diag * .12, maxLineGap=diag * .008)
    if lines is None: return 0.
    x0, y0, x1, y1 = lines.reshape(-1, 4).T.astype(float); ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    dev = (ang + 45) % 90 - 45; size = np.hypot(x1 - x0, y1 - y0); near = np.abs(dev) < 7
    if size[near].sum() < diag * 2.5: return 0.
    order = np.argsort(dev[near]); d, s = dev[near][order], size[near][order]
    mid = d[np.searchsorted(np.cumsum(s), s.sum() / 2)]
    agree = s[np.abs(d - mid) < .7].sum() / s.sum()
    return float(mid) if agree > .7 and .5 <= abs(mid) <= 5 else 0.

def grain(img) -> float:
    h, w = img.shape[:2]; c = img[max(h//2 - 700, 0):h//2 + 700, max(w//2 - 700, 0):w//2 + 700]
    g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
    k = np.abs(cv2.filter2D(g, cv2.CV_32F, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])))
    n = 24; b = k[:k.shape[0]//n*n, :k.shape[1]//n*n].reshape(k.shape[0]//n, n, -1, n).mean((1, 3)) if min(k.shape) >= n else k
    return float(np.percentile(b, 30) * np.sqrt(np.pi / 2) / 6)

def make_recipe(photo: Photo, faces: list[Face], strength=STRENGTH, small=None, mask=None) -> Recipe:
    amount = {"light": .6, "natural": 1., "strong": 1.35}[strength]
    img = photo.pixels; small = shrink(img)[0] if small is None else small; k = small.shape[1] / img.shape[1]; gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY); r = Recipe()
    t, ti = find_white_balance(small, faces, k); r.temperature, r.tint = t * min(amount, 1.1), ti * min(amount, 1.1)
    p1, p25, mid, p99 = np.percentile(gray, [1, 25, 50, 99])
    if mid < 92: r.exposure = 1 + (float(np.clip((105 / max(mid, 8)) ** .6, 1, 1.9)) - 1) * amount
    elif mid > 190 and p25 > 140: r.exposure = 1 - .08 * amount
    r.shadows = float(np.clip((45 - p25) / 45, 0, 1)) * .35 * amount
    room = 215 / max(np.percentile(gray, 95), 1)      # what is already bright must not burn out
    if faces:                                   # a face lit by flash is bright enough already
        room = min(room, 135 / max(max(np.median([np.median(patch(gray, f.landmarks[i] * k, f.box[2] * k * .06)) for i in (50, 280)]) for f in faces), 1))
    if r.exposure > 1: r.exposure = float(np.clip(room, 1, r.exposure))
    if faces:                                   # backlit: the face is dark because the background is bright
        fl = np.median([np.median(patch(gray, f.landmarks[i] * k, f.box[2] * k * .06)) for f in faces for i in (50, 280, 151)])
        edge = np.concatenate([gray[:, :gray.shape[1]//8].ravel(), gray[:, -gray.shape[1]//8:].ravel()])
        if fl < 80 and np.median(edge) > 170: r.shadows = max(r.shadows, .4 * amount)
    r.highlights = .06 * amount if p99 > 250 else 0.
    r.contrast = float(np.clip(p1 - 28, 0, 30)) * .5 * amount
    r.saturation = 1 + .04 * amount
    r.denoise = float(np.clip((grain(img) - 3) / 7, 0, 1)) * min(amount, 1.1)
    if r.denoise < .2:
        detail = cv2.Laplacian(gray, cv2.CV_32F).var()
        r.sharpen = (.45 if 25 < detail < 160 else .22) * amount
    r.clarity = .22 * amount
    r.tilt = find_tilt(gray); r.red_eye = any(red_pupils(img, f, side) is not None for f in faces for side in (0, 1)); r.chin = any(chin_shadow(img, f) is not None for f in faces); r.skin = any(retouch(img, f, dry=True) for f in faces); r.fringe = remove_fringe(small if max(img.shape[:2]) > 1600 else img, dry=True)
    if mask is not None: r.crop = find_crop(mask, faces, small, k) or ()
    side = max(img.shape[:2]); r.scale = round(min(2., 3000 / side), 2) if side <= 2048 else 1.
    return r

def chosen(r: Recipe, o: Options) -> Recipe:
    """Keeps only the corrections that are checked."""
    off = {}
    if not o.color: off.update(temperature=0., tint=0., saturation=1.)
    if not o.light: off.update(exposure=1., shadows=0., highlights=0., contrast=0.)
    if not o.clean: off.update(denoise=0., sharpen=0., clarity=0.)
    if not o.straighten: off.update(tilt=0., turn=0)
    if not o.red_eye: off.update(red_eye=False)
    if not o.chin: off.update(chin=False)
    if not o.skin: off.update(skin=False)
    if not o.crop: off.update(crop=())
    if not o.weak: off.update(scale=1.)
    elif r.scale > 1: off.update(sharpen=0., clarity=r.clarity * .5)      # enlarging sharpens already; more would look hard on faces
    if not o.clean: off.update(fringe=False)
    return replace(r, **off)

def already_good(r: Recipe) -> bool:
    """True when a correction would hardly be visible, so the photo is better left alone."""
    return (abs(r.temperature) < .02 and abs(r.tint) < .02 and .95 < r.exposure < 1.06 and r.shadows < .1
            and r.contrast < 3 and r.denoise < .15 and not r.tilt and not r.red_eye and not r.chin and not r.skin and not r.fringe and not r.crop and r.scale == 1 and not r.turn)

def share_recipe(recipes: list[Recipe]) -> list[Recipe]:
    t, ti = (float(np.median([getattr(r, n) for r in recipes])) for n in ("temperature", "tint"))
    return [replace(r, temperature=t, tint=ti) for r in recipes]

def light_curve(r: Recipe):
    b = np.linspace(0, 1, 256); g = 1 + (r.exposure - 1) * (1 - b ** 2 if r.exposure > 1 else 1)
    g = g * (1 + r.shadows * np.clip(1 - b / .45, 0, 1) ** 1.5) * (1 - r.highlights * np.clip((b - .8) / .2, 0, 1))
    g = g * (1 - r.contrast / 255 / np.maximum(b, .1) * np.clip(1 - b / .4, 0, 1))      # hazy photos: deepen only the darks
    return g.astype(np.float32)

def tilt_matrix(size, tilt):
    """Rotates and zooms just enough that no empty corners show."""
    w, h = size
    if not tilt: return np.float64([[1, 0, 0], [0, 1, 0]])
    a = np.radians(abs(tilt)); z = max(np.cos(a) + np.sin(a) * h / w, np.cos(a) + np.sin(a) * w / h)
    return cv2.getRotationMatrix2D((w / 2, h / 2), tilt, z)

def frame(size, r: Recipe):
    """Where every point of the original goes after straightening, cropping and enlarging, and the new size."""
    w, h = size; m = tilt_matrix(size, r.tilt); x0, y0, x1, y1 = r.crop or (0, 0, 1, 1); a, b, c, d = round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)
    m = m.copy(); m[:, 2] -= (a, b); return m * r.scale, (max(round((c - a) * r.scale), 1), max(round((d - b) * r.scale), 1))

def find_crop(mask, faces, small, scale=1.):
    """Cuts plain empty space and half-visible strangers at the sides. Nobody with a face in the photo is ever cut."""
    H, W = small.shape[:2]; mask = np.uint8(cv2.resize(np.float32(mask), (W, H)) > .5)
    if not faces or mask.mean() < .02: return None
    heads = np.array([f.box for f in faces]) * scale
    if heads[:, 2].max() < .05 * W: return None                 # a wide view of the hall
    n, tag, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))); most = st[1:, 4].max() if n > 1 else 0; keep = []; left, right = 0, W
    for i in range(1, n):
        x, y, w, h, a = st[i]; has = any(x - 4 <= bx + bw / 2 <= x + w + 4 and y - bh <= by + bh / 2 <= y + h for bx, by, bw, bh in heads)
        if not has and w < .13 * W and a < .3 * most and a > .002 * W * H and (x <= 2 or x + w >= W - 2): left, right = (max(left, x + w + 2), right) if x <= 2 else (left, min(right, x - 2))
        elif has or a > .15 * most: keep.append((x, y, x + w, y + h))
    keep += [(x - .35 * w, y - .7 * h, x + 1.35 * w, y + 1.5 * h) for x, y, w, h in heads]; x0, y0, x1, y1 = np.min([b[0] for b in keep]), np.min([b[1] for b in keep]), np.max([b[2] for b in keep]), np.max([b[3] for b in keep])
    if left > x0 - 3: left = 0
    if right < x1 + 3: right = W
    # the frame we would like: some air around the people, same shape as before
    pad = .09 * W; a, b, c, d = max(x0 - pad, left), max(y0 - pad, 0), min(x1 + pad, right), min(y1 + pad, H); share = max((c - a) / W, (d - b) / H, .6)
    cx, cy = (a + c) / 2, (b + d) / 2; w, h = share * W, share * H; X, Y = float(np.clip(cx - w / 2, 0, W - w)), float(np.clip(cy - h / 2, 0, H - h)); cut = share < .86
    if cut:                                                     # only plain space may go: decoration belongs to the photo
        busy = np.abs(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), 1.2), cv2.CV_32F)); out = np.ones((H, W), bool); out[int(Y):int(Y + h), int(X):int(X + w)] = False; cut = busy[out].mean() < 1.6
    if not cut:
        if (left, right) == (0, W): return None
        share = (right - left) / W; h = share * H; X, Y, w = float(left), float(np.clip(cy - h / 2, 0, H - h)), right - left
        if share < .8 or y0 < Y - 1 or (y1 > Y + h + 1 and y1 < H - 2): return None
    return tuple(round(float(v), 4) for v in (X / W, Y / H, (X + w) / W, (Y + h) / H))

def move_face(face: Face, m) -> Face:
    l = (face.landmarks @ m[:, :2].T + m[:, 2]).astype(np.float32); x, y, w, h = face.box
    c = m[:, :2] @ [x + w / 2, y + h / 2] + m[:, 2]; z = np.hypot(m[0, 0], m[0, 1])
    return replace(face, landmarks=l, box=(float(c[0] - w*z/2), float(c[1] - h*z/2), w * z, h * z))

def apply_recipe(photo: Photo, faces: list[Face], r: Recipe, o: Options = Options(), notes=None):
    img = photo.pixels; notes = [] if notes is None else notes
    if r.scale > 1:                                 # small and strongly compressed: remove the blocks first
        soft = cv2.bilateralFilter(img, 9, 24, 2.6); img = cv2.addWeighted(img, .12, soft, .88, 0); notes.append(f"Small photo cleaned and enlarged {r.scale:g} times")
    if r.fringe: img = img.copy(); remove_fringe(img); notes.append("Color edges removed")
    if r.denoise > 0:
        y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb); h, w = img.shape[:2]
        # colored speckle goes; the light carries the detail, so it is left exactly as it is
        color = cv2.resize(y[..., 1:], (max(w // 2, 1), max(h // 2, 1)), interpolation=cv2.INTER_AREA)
        color = np.dstack([cv2.bilateralFilter(color[..., i], 9, 24 + 60 * r.denoise, 5) for i in (0, 1)])
        y[..., 1:] = cv2.resize(color, (w, h), interpolation=cv2.INTER_LINEAR); img = cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB)
    lum = np.array([.299, .587, .114]); sat = np.eye(3) * r.saturation + (1 - r.saturation) * lum
    out = cv2.transform(img, sat @ np.diag(gains(r)))
    curve = light_curve(r)
    if np.ptp(curve) > .002 or abs(curve[0] - 1) > .002 or r.clarity:
        small, k = shrink(out); y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        base = cv2.ximgproc.guidedFilter(y, y, 24, .008)          # light of the area, so fine detail keeps its contrast
        light = curve[np.uint8(np.clip(base * 255, 0, 255))]
        if r.clarity:                               # more depth in clothes, flowers and background, but not on faces
            wide = cv2.GaussianBlur(y, (0, 0), 14); part = np.float32(r.clarity * 4 * y * (1 - y))
            for f in faces:
                x0, y0, fw, fh = (v * k for v in f.box); cv2.ellipse(part, (int(x0 + fw/2), int(y0 + fh/2)), (int(fw * .75) + 1, int(fh * .75) + 1), 0, 0, 360, 0, -1)
            part = cv2.GaussianBlur(part, (0, 0), 5); light = light * np.clip(1 + part * (cv2.GaussianBlur(y, (0, 0), 1) - wide) / np.maximum(y, .15), .85, 1.15)
        g = cv2.resize(np.float32(light), out.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        for i in range(0, len(out), 512): out[i:i+512] = cv2.multiply(out[i:i+512], cv2.merge([g[i:i+512]] * 3), dtype=cv2.CV_8U)
    if o.color and protect_colors(out): notes.append("Detail kept in red and gold")
    low = cv2.min(cv2.min(photo.pixels[..., 0], photo.pixels[..., 1]), photo.pixels[..., 2])       # burnt-out white has no color to correct: keep it clean
    if (low > 244).any():
        keep = cv2.GaussianBlur(cv2.LUT(low, np.uint8(np.clip((np.arange(256) - 238) / 14., 0, 1) * 255)), (0, 0), 1); rows = np.nonzero(keep.max(1))[0]
        for i in range(rows[0], rows[-1] + 1, 512):
            part = np.s_[i:min(i + 512, rows[-1] + 1)]; m = cv2.merge([keep[part]] * 3)
            out[part] = cv2.add(cv2.multiply(out[part], 255 - m, scale=1 / 255), cv2.multiply(photo.pixels[part], m, scale=1 / 255))
    if r.sharpen > 0: out = cv2.addWeighted(out, 1 + r.sharpen, cv2.GaussianBlur(out, (0, 0), float(np.clip(max(out.shape[:2]) / 4500, .8, 1.6))), -r.sharpen, 0)
    if out is photo.pixels: out = out.copy()
    if out is photo.pixels: out = out.copy()
    for f in faces:
        if o.skin and f.eyes_covered and remove_glare(out, f): notes.append("Reflection on glasses removed")
        if r.skin: notes += retouch(out, f)
        if o.red_eye: fix_eyes(out, f)
    notes[:] = dict.fromkeys(notes)
    if r.chin:
        for f in faces: soften_chin(out, f)
    if r.tilt or r.scale != 1: m, size = frame(out.shape[1::-1], r); out = cv2.warpAffine(out, m, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    elif r.crop: m, (w, h) = frame(out.shape[1::-1], r); x, y = int(-m[0, 2]), int(-m[1, 2]); out = out[y:y + h, x:x + w].copy()
    if r.scale > 1: out = cv2.addWeighted(out, 1.6, cv2.GaussianBlur(out, (0, 0), 1.5), -.6, 0)
    return out

def skin_light(img, face: Face) -> float:
    return float(np.median([np.median(patch(img, face.landmarks[i], face.box[2] * .05) @ [.299, .587, .114]) for i in (50, 280, 151)]))

def skin_tone(img, face: Face):
    """Lightness and color of the skin."""
    rgb = np.median(np.vstack([patch(img, face.landmarks[i], face.box[2] * .05) for i in (50, 280, 151)]), 0); return cv2.cvtColor(np.float32([[rgb / 255]]), cv2.COLOR_RGB2LAB)[0, 0]

def match_cameras(shots, cameras) -> dict:
    """Compares the same people's skin between cameras. Returns a small color change for each camera that is not the main one."""
    count = {}; [count.update({c: count.get(c, 0) + 1}) for c in cameras]; main = max(count, key=lambda c: (c != "", count[c])) if count else ""
    if len(count) < 2 or not main: return {}
    faces = [(f, c) for s, c in zip(shots, cameras) for f in s.faces if f.light and abs(f.yaw) < 30]; seen = {}
    if not faces: return {}
    who = np.stack([f.identity / (np.linalg.norm(f.identity) + 1e-9) for f, _ in faces]); left = np.ones(len(faces), bool); change = {}
    while left.any():
        i = int(np.argmax(left)); same = left & (who @ who[i] >= SAME_PERSON_AT); left &= ~same; left[i] = False; tones = {}
        for j in np.nonzero(same)[0]: tones.setdefault(faces[j][1], []).append((faces[j][0].light, *faces[j][0].tone))
        if len(tones.get(main, [])) < 2: continue
        base = np.median(tones[main], 0)
        for c, t in tones.items():
            if c != main and len(t) >= 2: seen.setdefault(c, []).append((len(t), base, np.median(t, 0)))
    for c, rows in seen.items():
        if len(rows) < 2 and rows[0][0] < 4: continue
        gap = np.median([a[1:] - b[1:] for _, a, b in rows], 0)
        if np.hypot(*gap) < 2: continue
        a, b = (cv2.cvtColor(np.float32([[[65, *t]]]), cv2.COLOR_LAB2RGB)[0, 0] for t in (np.median([b[1:] for _, _, b in rows], 0), np.median([b[1:] for _, _, b in rows], 0) + gap)); g = b / np.maximum(a, .05); g /= g.mean()
        change[c] = (float(np.clip((g[0] - g[2]) / 2, -.08, .08)), float(np.clip((g[0] + g[2]) / 2 - g[1], -.06, .06)))
    return change

def eye_parts(img, face: Face, side):
    """One eye cut out of the photo: (y, x), pixels, eye area, iris area, iris radius. None if closed or tiny."""
    l = face.landmarks; ring, iris, blink = ((R_RING, 468, face.blink_right), (L_RING, 473, face.blink_left))[side]
    w = np.linalg.norm(l[ring[0]] - l[ring[8]]); pts = l[ring]
    if blink >= .4 or w < 12: return None
    x0, y0 = np.maximum(pts.min(0) - 2, 0).astype(int); x1, y1 = pts.max(0).astype(int) + 3; eye = img[y0:y1, x0:x1]
    if eye.size == 0: return None
    inside = np.zeros(eye.shape[:2], np.uint8); cv2.fillPoly(inside, [np.int32(pts - (x0, y0))], 255)
    rad = np.linalg.norm(l[iris + 1:iris + 5] - l[iris], axis=1).mean(); disc = np.zeros_like(inside)
    cv2.circle(disc, tuple(int(v) for v in l[iris] - (x0, y0)), int(rad) + 1, 255, -1)
    return (y0, x0), eye, inside, disc & inside, rad, w

def red_pupils(img, face: Face, side):
    got = eye_parts(img, face, side)
    if got is None: return None
    _, eye, _, disc, _, _ = got; f = eye.astype(np.float32); R = f[..., 0]
    red = (disc > 0) & (R > 85) & (R > np.maximum(f[..., 1], f[..., 2]) * 1.9)
    return red if red.sum() > .08 * max((disc > 0).sum(), 1) else None

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIPS_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
NOSE = [168, 193, 122, 174, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429, 420, 399, 351, 417]

def retouch(img, face: Face, dry=False) -> list:
    """Small skin work on one face. Changes only light and color, softly, so pores and lines stay. Returns what was done."""
    fw = face.box[2]; l = face.landmarks; H, W = img.shape[:2]
    if fw < 110 or abs(face.yaw) > 35: return []
    x0, y0 = np.maximum(l[OVAL].min(0) - 4, 0).astype(int); x1, y1 = np.minimum(l[OVAL].max(0) + 4, (W, H)).astype(int)
    if x1 - x0 < 60 or y1 - y0 < 60: return []
    k = min(1., 340 / (x1 - x0)); crop = img[y0:y1, x0:x1]; work = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
    lab = cv2.cvtColor(cv2.GaussianBlur(work, (0, 0), .9), cv2.COLOR_RGB2LAB).astype(np.float32); L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]; h, w = L.shape; p = (l - (x0, y0)) * k; u = w / 100
    def area(ids, grow=0., shift=0):
        m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(p[ids] + (0, shift))], 255); n = int(abs(grow) * u) | 1
        return m if not grow else (cv2.dilate if grow > 0 else cv2.erode)(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n * 2 + 1,) * 2))
    skin = area(OVAL, -4); eyes = area(R_LID, 2) | area(L_LID, 2)
    for part in (eyes, area(R_BROW + [46, 53, 52, 65, 55], 4), area(L_BROW + [276, 283, 282, 295, 285], 4), area(LIPS_OUT, 3)): skin[part > 0] = 0
    if (skin > 0).sum() < 400: return []
    ml, ma, mb = (float(np.median(c[skin > 0])) for c in (L, A, B)); skin[(np.hypot(A - ma, B - mb) > 26) | (L < ml * .35)] = 0
    add = np.zeros((h, w, 3), np.float32); notes = []; smooth = lambda m, z: cv2.GaussianBlur(np.float32(m), (0, 0), max(z * u, .6)); size = lambda z: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(z * u) | 1,) * 2)
    # soft red marks. Dark ones are moles or freckles, sharp or strong ones are bindis and jewellery: both stay
    red = A - cv2.morphologyEx(A, cv2.MORPH_OPEN, size(9)); dark = cv2.morphologyEx(L, cv2.MORPH_CLOSE, size(9)) - L; nose = area(NOSE, 1)
    n, tag, st, _ = cv2.connectedComponentsWithStats(np.uint8((red > 4.5) & (skin > 0) & (nose == 0))); spots = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]; m = tag[y:y + bh, x:x + bw] == i; top = red[y:y + bh, x:x + bw][m].max()
        if not (.6 * u) ** 2 * 3 < a < (5 * u) ** 2 or max(bw, bh) > 2.2 * min(bw, bh) or a < .5 * bw * bh or top > 24 or top < 7: continue
        if dark[y:y + bh, x:x + bw][m].max() < min(1.9 * top, 26): spots[tag == i] = 255
    if spots.any():
        around = cv2.dilate(spots, size(3.2)); clean = cv2.cvtColor(cv2.GaussianBlur(cv2.inpaint(work, around, 4, cv2.INPAINT_TELEA), (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32)
        add += smooth(cv2.dilate(around, size(1.5)), .6)[..., None] / 255 * (clean - cv2.GaussianBlur(lab, (0, 0), .8)) * .92; notes.append("Skin spots removed")
    if dry and notes: return notes
    # shine and redness: forehead, nose and chin. Cheeks are left alone, because of blush and highlighter
    middle = np.zeros((h, w), np.float32); cheeks = np.zeros_like(middle)
    for i in (50, 280): cv2.circle(cheeks, tuple(int(v) for v in p[i]), int(17 * u), 1, -1)
    middle[(skin > 0) & (cheeks == 0)] = 1; inner = smooth(cv2.erode(area(OVAL), size(9)), 3) / 255 * middle; low = smooth(L, 1.2)
    # shine is a small bright patch with less color than the skin around it; an evenly lit forehead is not shine
    round_ = smooth(L * (skin > 0), 11) / np.maximum(smooth(np.float32(skin > 0), 11), .05); pale = np.hypot(A - 128, B - 128) < np.hypot(ma - 128, mb - 128) - 1.5
    over = np.maximum(low - np.maximum(round_ + 9, ml + 14), 0) * inner * smooth(np.float32(pale), .8)
    if (over > 5).sum() > .004 * h * w:
        m = np.clip(smooth(over, 1.2) / 24, 0, 1); add[..., 0] -= smooth(over, 1.2) * .7; add[..., 1] += m * np.clip(ma - A, 0, 12) * .5; add[..., 2] += m * np.clip(mb - B, 0, 16) * .5; notes.append("Shiny skin softened")
    if dry and notes: return notes
    warm = np.maximum(smooth(A, 3) - (ma + 5), 0) * middle * (spots == 0)
    if (warm > 3).sum() > .02 * h * w: add[..., 1] -= smooth(warm, 1.5) * .55; notes.append("Red skin calmed")
    if dry and notes: return notes
    # under the eyes
    tired = False
    for lid, cheek in ((R_LID[8:], 50), (L_LID[8:], 280)):
        edge = p[lid]; deep = np.linalg.norm(p[lid[0]] - p[lid[-1]]) * .55; m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(np.vstack([edge + (0, 1.5 * u), (edge + (0, deep))[::-1]]))], 255); m[skin == 0] = 0
        if (m > 0).sum() < 60 or face.eyes_covered: continue
        near = float(np.median(patch(L[..., None], edge.mean(0) + (0, deep * 1.55), 4 * u))); gap = near - float(np.percentile(L[m > 0], 35))
        if 11 < gap < 70: add[..., 0] += smooth(m, 1.6) / 255 * np.clip(near - smooth(L, 2.5), 0, 40) * .42; tired = True
    if tired: notes.append("Dark circles softened")
    if dry and notes: return notes
    # teeth
    if face.mouth > .07:
        m = area(LIPS_IN, -1); m[(L < max(ml * .75, 95)) | (np.abs(A - 128) > 16)] = 0; m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); yellow = np.clip(B - 128, 0, 60)
        if (m > 0).sum() > .0025 * h * w and np.median(yellow[m > 0]) > 8: m = smooth(m, .5) / 255 * (area(LIPS_IN) > 0); add[..., 2] -= m * yellow * .4; add[..., 0] += m * 5; notes.append("Teeth whitened lightly")
    if dry or not notes: return notes
    add = cv2.resize(add, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR); touch = np.abs(add).max(2) > .35; full = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32) + add
    done = cv2.cvtColor(np.uint8(np.clip(full + .5, 0, 255)), cv2.COLOR_LAB2RGB); img[y0:y1, x0:x1] = np.where(touch[..., None], done, crop); return notes

def remove_glare(img, face: Face) -> bool:
    """Small white reflections on glasses. Large ones hide the eye completely and stay."""
    l = face.landmarks; any_ = False
    if face.box[2] < 110: return False
    for lid, iris in ((R_LID, 468), (L_LID, 473)):
        w = np.linalg.norm(l[lid[0]] - l[lid[8]]); c = l[lid].mean(0); x0, y0 = np.maximum(c - [w * .75, w * .6], 0).astype(int); x1, y1 = np.minimum(c + [w * .75, w * .6], img.shape[1::-1]).astype(int); part = img[y0:y1, x0:x1]
        if min(part.shape[:2]) < 12: continue
        m = np.uint8((part.min(2) > 222) & (cv2.GaussianBlur(part, (0, 0), w * .25).mean(2) < 215)) * 255; m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, tag, st, _ = cv2.connectedComponentsWithStats(m); bad = np.zeros_like(m)
        for i in range(1, n):
            if (w * .06) ** 2 < st[i, 4] < .1 * m.size: bad[tag == i] = 255        # the tiny sparkle in the eye stays
        if bad.any(): img[y0:y1, x0:x1] = cv2.inpaint(part, cv2.dilate(bad, np.ones((max(int(w * .05), 3),) * 2, np.uint8)), max(w * .06, 3), cv2.INPAINT_TELEA); any_ = True
    return any_

def lift_faces(img, faces):
    """More light on a person who stands in shadow, fading out softly around them."""
    k = min(1., 700 / max(img.shape[:2])); h, w = int(img.shape[0] * k), int(img.shape[1] * k); g = np.zeros((h, w), np.float32)
    for f in faces:
        if f.lift <= 0: continue
        x, y, fw, fh = (v * k for v in f.box); m = np.zeros((h, w), np.float32); cv2.ellipse(m, (int(x + fw / 2), int(y + fh * .75)), (int(fw * .95), int(fh * 1.15)), 0, 0, 360, 1, -1); g = np.maximum(g, cv2.GaussianBlur(m, (0, 0), max(fw * .35, 1)) * f.lift)
    g[g < .004] = 0; out = img.copy(); ys, xs = np.nonzero(g.max(1))[0], np.nonzero(g.max(0))[0]
    if not len(ys): return out
    a, b, c, d = int(ys[0] / k), min(int((ys[-1] + 1) / k) + 1, img.shape[0]), int(xs[0] / k), min(int((xs[-1] + 1) / k) + 1, img.shape[1]); M = np.float32([[k, 0, c * k + (k - 1) / 2], [0, k, a * k + (k - 1) / 2]])
    roof = cv2.LUT(np.arange(256, dtype=np.uint8), np.float32(1 - (np.arange(256) / 255) ** 3)).ravel()       # bright things get less, so nothing burns out
    for y in range(a, b, 256):
        part = img[y:min(y + 256, b), c:d]; m = M.copy(); m[1, 2] += (y - a) * k; big = cv2.warpAffine(g, m, part.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        out[y:y + len(part), c:d] = cv2.multiply(part, cv2.merge([1 + big * cv2.LUT(part.max(2), roof)] * 3), dtype=cv2.CV_8U)
    return out

def protect_colors(out) -> bool:
    """Strong red and gold cloth: brings back the pattern where one color is at its limit."""
    small = shrink(out, 700)[0]; hot = lambda i: (i.max(2) > 238) & (i.min(2) < 110)
    if hot(small).mean() < .004: return False
    for i in range(0, len(out), 512):
        part = out[max(i - 16, 0):i + 528]; top = part.max(2); low = part.min(2); m = cv2.LUT(top, np.uint8(np.clip((np.arange(256) - 222) / 26, 0, 1) * 255)); m[low > 120] = 0
        if not m.any(): continue
        m = cv2.GaussianBlur(m, (0, 0), 1.5).astype(np.float32)[..., None] / 255; g = part[..., 1].astype(np.float32); new = part * (1 - .08 * m) + m * .9 * (g - cv2.GaussianBlur(g, (0, 0), 5))[..., None]
        a = i - max(i - 16, 0); out[i:i + 512] = np.uint8(np.clip(new[a:a + 512] + .5, 0, 255)) if i == 0 or True else out[i:i + 512]
    return True

def remove_fringe(img, dry=False) -> bool:
    """Thin purple or green lines beside very bright areas, made by the lens."""
    def find(part, z):
        bright = np.uint8(part.min(2) > 235)
        if not bright.any(): return None
        near = cv2.dilate(bright, np.ones((int(9 * z) | 1,) * 2, np.uint8)) & (1 - bright); lab = cv2.cvtColor(part, cv2.COLOR_RGB2LAB); a, b = lab[..., 1].astype(np.int16) - 128, lab[..., 2].astype(np.int16) - 128
        odd = np.uint8(((a > 12) & (b < -14)) | ((a < -16) & (b > 0) & (b < 18))); wide = cv2.morphologyEx(odd, cv2.MORPH_OPEN, np.ones((int(9 * z) | 1,) * 2, np.uint8)); return near & odd & (1 - cv2.dilate(wide, np.ones((5, 5), np.uint8)))
    z = max(max(img.shape[:2]) / 3000, .7); small, k = shrink(img, 1600); m = find(small, max(z * k, .6))
    if m is None or m.mean() < .0004: return False
    if dry: return True
    for i in range(0, len(img), 1024):
        part = img[i:i + 1024]; m = find(part, z)
        if m is None or not m.any(): continue
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8); m = np.minimum(m * 1.6, 1)[..., None]; grey = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)[..., None].astype(np.float32); img[i:i + 1024] = np.where(m > .02, part * (1 - .85 * m) + grey * .85 * m, part).astype(np.uint8)
    return True

def worse(before, after, faces, k=1.) -> bool:
    """The final check: small copies before and after. True when a correction did more harm than good."""
    if before.shape != after.shape: before = cv2.resize(before, after.shape[1::-1], interpolation=cv2.INTER_AREA)
    burnt = lambda i: float((i.min(2) > 250).mean()); lost = lambda i: float((i.max(2) < 5).mean()); g = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (before, after)]; detail = [cv2.Laplacian(cv2.GaussianBlur(i, (0, 0), 1), cv2.CV_32F).std() for i in g]
    if burnt(after) > burnt(before) + .03 or lost(after) > lost(before) + .06 or (detail[0] > 2 and detail[1] < detail[0] * .5): return True
    for f in faces:
        x, y, w, h = (int(v * k) for v in f.box); a, b = (i[max(y, 0):y + h, max(x, 0):x + w] for i in (before, after))
        if min(a.shape[:2]) > 8 and (float((b.max(2) > 251).mean()) > float((a.max(2) > 251).mean()) + .06 or np.median(b) > max(np.median(a) * 1.9, 215)): return True
    return False

def calmer(r: Recipe, much=.45) -> Recipe:
    """The same correction, less of it."""
    return replace(r, temperature=r.temperature * much, tint=r.tint * much, exposure=1 + min(r.exposure - 1, .9) * much, shadows=r.shadows * much, highlights=r.highlights * much, contrast=r.contrast * much, saturation=1 + (r.saturation - 1) * much, clarity=r.clarity * much, sharpen=r.sharpen * much, denoise=r.denoise * much)

def correct(photo: Photo, faces, r: Recipe, o: Options, small):
    """Corrects a photo and checks the result. Returns pixels, the correction used, and what was done; None when nothing helps."""
    for step in (r, calmer(r), Recipe(turn=r.turn, tilt=r.tilt, red_eye=r.red_eye, chin=r.chin, skin=r.skin, crop=r.crop, scale=r.scale)):
        notes = []; out = apply_recipe(photo, faces, step, o, notes); m, (w, _) = frame(photo.pixels.shape[1::-1], step); after = shrink(out)[0]
        n, size = frame(small.shape[1::-1], replace(step, scale=1.)); before = cv2.warpAffine(small, n, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if not worse(before, after, [move_face(f, m) for f in faces], after.shape[1] / w): return out, step, notes
    return (photo.pixels, Recipe(turn=r.turn), []) if r.turn else (None, r, [])

JAW = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]

def chin_shadow(img, face: Face):
    """Finds the dark line of a double chin: (area, light to add). None when there is no such line."""
    l = face.landmarks; fw, fh = face.box[2:]
    if fw < 90 or abs(face.yaw) > 30 or abs(face.roll) > 20: return None
    jaw = l[JAW]; x0, x1 = int(jaw[:, 0].min()), int(jaw[:, 0].max()); y0, y1 = int(jaw[:, 1].min()), int(l[152][1] + fh * .32)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 - x0 < 40 or y1 - l[152][1] < fh * .1: return None
    k = 260 / (x1 - x0); part = cv2.resize(img[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    lab = cv2.cvtColor(cv2.GaussianBlur(part, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32); h, w = lab.shape[:2]
    top = (jaw - (x0, y0)) * k + (0, 5); area = np.zeros((h, w), np.uint8); cv2.fillPoly(area, [np.int32(np.vstack([top, [(w * .9, h), (w * .1, h)]]))], 255)
    cheek = np.median(np.vstack([patch(cv2.cvtColor(img[max(int(l[i][1]) - 20, 0):int(l[i][1]) + 21, max(int(l[i][0]) - 20, 0):int(l[i][0]) + 21], cv2.COLOR_RGB2LAB), (20, 20), 8) for i in (50, 280)]), 0)
    skin = (np.hypot(lab[..., 1] - cheek[1], lab[..., 2] - cheek[2]) < 15) & (lab[..., 0] > cheek[0] * .3)      # not a necklace, collar, scarf or beard
    if (skin & (area > 0)).sum() < .5 * (area > 0).sum(): return None
    L = np.where(area > 0, lab[..., 0], 0); other = cv2.dilate(np.uint8(~skin & (area > 0)), np.ones((9, 9), np.uint8)) > 0
    dark = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 45))) - L          # darker than the skin above and below
    dark[(area == 0) | other] = 0; found = dark > 7; mid = found[:, int(w * .3):int(w * .7)]
    if mid.any(0).mean() < .7 or np.percentile(dark[found], 80) < 9: return None
    # a double chin has a light fold between the jaw and the line; the natural shadow right under the jaw does not
    rows = np.where(mid.any(0), (dark[:, int(w * .3):int(w * .7)]).argmax(0), h); line = int(np.median(rows)); edge = int((l[152][1] - y0) * k); a, b = int(w * .42), int(w * .58)
    if line - edge < fh * k * .055 or line >= h: return None
    fold = np.median(L[edge + 6:max(line - 5, edge + 7), a:b], 1).max(); below = np.median(L[min(line + 8, h - 2):min(line + 40, h), a:b]); here = np.median(L[max(line - 2, 0):line + 3, a:b])
    if fold < here + 9 or below < here + 6: return None
    soft = cv2.GaussianBlur(np.float32((area > 0) & ~other), (0, 0), 3)
    return (y0, x0, y1, x1), cv2.resize(cv2.GaussianBlur(dark, (0, 0), 2) * soft * .7, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)

def soften_chin(img, face: Face) -> bool:
    got = chin_shadow(img, face)
    if got is None: return False
    (y0, x0, y1, x1), add = got; part = img[y0:y1, x0:x1].astype(np.float32); light = np.maximum(part @ np.float32([.299, .587, .114]), 12)
    img[y0:y1, x0:x1] = np.where((add > .4)[..., None], np.clip(part * (1 + add / light)[..., None] + .5, 0, 255), part).astype(np.uint8); return True

def fix_eyes(img, face: Face):
    for side in (0, 1):
        got = eye_parts(img, face, side)
        if got is None: continue
        (y0, x0), eye, inside, disc, rad, w = got; f = eye.astype(np.float32); red = red_pupils(img, face, side)
        if red is not None:
            m = cv2.GaussianBlur(cv2.dilate(np.uint8(red) * 255, np.ones((3, 3), np.uint8)) & disc, (0, 0), max(rad * .06, .5))[..., None] / 255.
            f = f * (1 - m) + (f[..., 1:].mean(2, keepdims=True) * .8) * m
        elif w > 20 and not face.eyes_covered:
            m = cv2.GaussianBlur(cv2.erode(inside, np.ones((3, 3), np.uint8)), (0, 0), max(w * .04, .8))[..., None] / 255.
            white = np.uint8((cv2.dilate(disc, np.ones((3, 3), np.uint8)) == 0) & (inside > 0) & (f.max(2) > 90)); extra = np.maximum(f[..., 0] - f[..., 1:].mean(2) - 10, 0) * cv2.GaussianBlur(np.float32(white), (0, 0), .8)
            f = f * (1 + .06 * m); f[..., 0] -= extra * .3; f[..., 1:] += extra[..., None] * .25
        img[y0:y0 + eye.shape[0], x0:x0 + eye.shape[1]] = np.uint8(np.clip(f + .5, 0, 255))


# ---------------------------------------------------------------- 4. similar shots
@dataclass
class Shot:
    path: Path
    taken_at: datetime | None
    fingerprint: np.ndarray
    faces: list = field(default_factory=list)
    sharpness: float = 0.
    camera: str = ""
    lit: int = 0                # how many people were given more light

def fingerprint(img) -> np.ndarray:
    """A tiny blurred copy of the photo, for comparing pictures."""
    t = cv2.resize(cv2.GaussianBlur(shrink(img, 256)[0], (0, 0), 5), (12, 12), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(t, cv2.COLOR_RGB2LAB).astype(np.float32).ravel()

def same_people(a: Shot, b: Shot) -> bool:
    """Guests often take turns in front of the same background, so the people must match too."""
    x, y = sorted((a.faces, b.faces), key=len)
    if len(y) - len(x) > len(y) // 6: return False
    free = list(y)
    for f in x:
        near = max(free, key=lambda o: same_person_score(f, o))
        if same_person_score(f, near) < SAME_IN_DOUBLES: return False
        free = [o for o in free if o is not near]
    return True

def alike(a: Shot, b: Shot) -> bool:
    timed = bool(a.taken_at and b.taken_at)
    if timed and abs((a.taken_at - b.taken_at).total_seconds()) > BURST_SECONDS: return False
    x, y = (s.fingerprint.reshape(-1, 3) for s in (a, b)); x, y = (v - v.mean(0) * [.7, .3, .3] for v in (x, y))
    gap = float(np.sqrt(((x - y) ** 2).sum(1)).mean()); u, v = x[:, 0] - x[:, 0].mean(), y[:, 0] - y[:, 0].mean()
    match = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6))
    return ((gap < 20 and match > .8) if timed else (gap < 12 and match > .92)) and same_people(a, b)

def group_shots(shots: list[Shot]) -> list[list[Shot]]:
    """Every photo is compared with the first of a group, so a slowly changing series is not swallowed whole."""
    order = sorted(shots, key=lambda s: (s.taken_at is None, s.taken_at or datetime.min, str(s.path))); groups = []; tone = []
    for s in order:
        mine = s.fingerprint.reshape(-1, 3)[:, 0]; mine = mine - mine.mean()
        if s.taken_at: near = range(max(len(groups) - 12, 0), len(groups))
        else:                                       # copies from WhatsApp have no date: look through everything
            near = np.nonzero(np.abs(np.array(tone) - mine).mean(1) < 14)[0] if tone else []
        home = next((groups[i] for i in reversed(near) if alike(s, groups[i][0])), None)
        if home is None: groups.append([s]); tone.append(mine)
        else: home.append(s)
    return groups

WRONG_EYES = ("eyes_closed", "half_closed", "eyes_aside")
WRONG = (*WRONG_EYES, "mouth_open")
SERIOUS = (*WRONG, "blurred", "head_turned")
def picture_score(s: Shot) -> float:
    """How good a photo is for the album: people, smiles, open eyes, sharpness."""
    if not s.faces: return .25 + min(s.sharpness / 2000, .2)
    bad = np.mean([bool(set(problems(f)) & {*SERIOUS}) for f in s.faces]); return float(1 + .8 * np.mean([f.smile for f in s.faces]) - 1.2 * bad + min(len(s.faces), 6) * .05 + min(np.median([f.sharpness for f in s.faces]) / 400, .3))

def events(shots) -> dict:
    """Names the events: a new one starts after a break of three hours."""
    names, last, n = {}, None, 0; part = lambda h: "morning" if 5 <= h < 12 else "afternoon" if 12 <= h < 17 else "evening" if 17 <= h < 22 else "night"; dated = sorted((s for s in shots if s.taken_at), key=lambda s: s.taken_at)
    for s in dated:
        if last is None or s.taken_at - last > timedelta(hours=3): n += 1; t = s.taken_at; title = f"{n} - {DAYS[t.weekday()]} {t.day} {MONTHS[t.month - 1]} {part(t.hour)}"
        names[id(s)] = title; last = s.taken_at
    return {**names, **{id(s): "No date" for s in shots if not s.taken_at}} if n > 1 else {}

DAYS, MONTHS = "Mon Tue Wed Thu Fri Sat Sun".split(), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

def best_album(photos, people, n=ALBUM_SIZE) -> list:
    """The best photos, spread over the whole wedding, with everyone who appears at least three times."""
    good = sorted((p for p in photos if p.what != "please check"), key=lambda p: p.number); n = min(n, max(int(np.ceil(len(photos) * .4)), 1)); by = {p.name: p for p in good}; take = {}
    for d in people:
        own = sorted((by[x] for x in d["photos"] if x in by), key=lambda p: -p.score)
        if len(d["photos"]) >= 3 and len(take) < n:
            for p in own[:max(2 - sum(x in take for x in d["photos"]), 0)]: take[p.name] = p
    rest = [p for p in good if p.name not in take]; room = max(n - len(take), 0)
    if room and rest:
        for part in np.array_split(np.arange(len(rest)), min(room, len(rest))): p = max((rest[i] for i in part), key=lambda p: p.score); take[p.name] = p
    return [p.name for p in sorted(take.values(), key=lambda p: p.number)][:n]

def best_shot(group: list[Shot]) -> Shot:
    def rank(s):
        found = [problems(f) for f in s.faces]
        return (sum(p in SERIOUS for f in found for p in f) - .4 * len(s.faces), sum(len(f) for f in found), -s.sharpness)
    return min(group, key=rank)

def mirrored(f: Face, width: int) -> Face:
    """The same face seen in a mirror, for side faces photographed only from the other side."""
    l = f.landmarks.copy()
    for a, b in ((R_RING, L_RING), (R_LID, L_LID), (R_BROW, L_BROW), (list(range(468, 473)), list(range(473, 478))), ([234, 127, 50], [454, 356, 280])): l[a], l[b] = f.landmarks[b], f.landmarks[a]
    l[:, 0] = width - 1 - l[:, 0]; x, y, w, h = f.box
    return replace(f, landmarks=l, box=(width - 1 - x - w, y, w, h), yaw=-f.yaw, roll=-f.roll, blink_left=f.blink_right, blink_right=f.blink_left)

def find_smiles(target: Face, target_shot: Shot, group: list[Shot], shots=(), limit=3) -> list:
    """The same person with a better mouth: first in the doubles, then in all photos with the head held the same way."""
    if target.eyes_covered or target.box[2] < 90: return []
    found = []; merry = sum(o.smile >= .5 for o in target_shot.faces if o is not target) >= .5 * max(len(target_shot.faces) - 1, 1)
    for s in (*group, *(s for s in shots if not any(s is g for g in group))):
        if s is target_shot: continue
        mine = any(s is g for g in group)
        for f in s.faces:
            score = same_person_score(target, f); turn = max(abs(f.yaw - target.yaw), abs(f.pitch - target.pitch))
            if (score < SAME_PERSON_AT or turn > (8 if mine else 6) or abs(f.roll - target.roll) > 12 or f.eyes_covered or (f.mouth > .1 and f.smile < .6)
                    or (target.dull and f.smile < max(.5, target.smile + .25)) or set(problems(f)) & {*WRONG, "blurred", "head_turned"} or f.looking_away > .35 or not .7 < target.box[2] / f.box[2] < 1.4): continue
            if max([same_person_score(target, o) for o in s.faces if o is not f] + [same_person_score(f, o) for o in target_shot.faces if o is not target], default=-1) > score - LOOKALIKE_GAP: continue
            found.append((not mine, turn / 3 - f.smile * (3 if merry or target.dull else 1.5), Donor(s, f, score, mine)))
    return [d for *_, d in sorted(found, key=lambda x: x[:2])[:limit]]

@dataclass
class Donor:
    shot: Shot
    face: Face
    score: float
    from_same_group: bool
    flip: bool = False

def find_donors(target: Face, target_shot: Shot, groups: list[list[Shot]], limit=3) -> list[Donor]:
    found = []
    for g in groups:
        mine = any(s is target_shot for s in g)
        if target.eyes_covered and not mine: continue           # behind glasses: only from the same moment
        for s in g:
            if s is target_shot: continue
            for f, flip in [(f, flip) for f in s.faces for flip in ((False, True) if abs(target.yaw) > 15 and target.yaw * f.yaw < 0 and not target.aside else (False,))]:
                score = same_person_score(target, f); original = f
                if flip: f = replace(f, yaw=-f.yaw, roll=-f.roll)
                if (score < SAME_PERSON_AT or max(f.blink_left, f.blink_right) > .25 or f.eyes_covered != target.eyes_covered
                        or (abs(target.yaw) <= SIDE_FACE_AT and (abs(target.yaw / 170 + f.gx - f.yaw / 170 - target.middle) * 170 > 24 or (not target.aside and f.looking_away >= LOOKING_AWAY_AT))) or "half_closed" in problems(f) or f.open < target.open * (1.2 if "half_closed" in problems(target) else 0) or f.sharpness < BLURRED_BELOW * 1.5
                        or max(abs(f.yaw - target.yaw), abs(f.pitch - target.pitch)) > (5 if target.eyes_covered else MAX_ANGLE_GAP)
                        or f.box[2] < target.box[2] * MIN_SIZE_RATIO): continue
                # brothers and sisters: the match must be clearly better than anyone else's, both ways round
                rivals = [same_person_score(target, o) for o in s.faces if o is not original] + \
                         [same_person_score(f, o) for o in target_shot.faces if o is not target]
                if max(rivals, default=-1) > score - LOOKALIKE_GAP: continue
                fit = score - abs(target.yaw / 170 + f.gx - f.yaw / 170 - target.middle) * 2.5 - max(abs(f.yaw - target.yaw), abs(f.pitch - target.pitch)) / 60 - abs(f.roll - target.roll) / 120
                found.append((not mine, flip, -fit, Donor(s, original, score, mine, flip)))
    return [d for *_, d in sorted(found, key=lambda x: x[:3])[:limit]]


# ---------------------------------------------------------------- 6. the full run
@dataclass
class Saved:
    """One photo in the new folder."""
    name: str                   # the original it came from
    file: Path
    what: str                   # corrected / already good / eyes opened / please check
    group: list                 # names of all its doubles, itself included
    problems: list
    eyes: list = field(default_factory=list)
    size: tuple = (0, 0)
    sources: dict = field(default_factory=dict)     # version: (file, what), for Accept and Undo
    version: str = "auto"
    number: int = 0
    faces: list = field(default_factory=list)       # boxes, so prints never cut a face
    recipe: Recipe = None                           # what was corrected; None = nothing
    notes: list = field(default_factory=list)       # small finishing work
    lit: int = 0
    matched: bool = False
    event: str = ""
    score: float = 0.

    def details(self) -> list:
        """What was corrected in this photo, in plain words."""
        if self.version == "original": return ["Nothing changed: you chose the original"]
        done, r = [], self.recipe
        if self.version == "auto":
            for *_, donor, kind in self.eyes: done.append({"closed": "Eyes opened", "eyes_aside": "Eyes turned to the camera", "face": "Mouth and expression corrected"}[kind] + ("" if donor == self.name else f" (from {Path(donor).name})"))
        if self.version == "auto" and self.lit: done.append(f"More light on {self.lit} {'person' if self.lit == 1 else 'people'} in shadow")
        done += self.notes
        if r:
            if self.matched: done.append("Skin color matched to the main camera")
            if r.crop: done.append("Cropped")
            if r.chin: done.append("Double chin softened")
            if r.red_eye: done.append("Red-eye removed")
            if abs(r.temperature) > .008: done.append("Color made " + ("warmer" if r.temperature > 0 else "cooler"))
            if abs(r.tint) > .008: done.append(("Green" if r.tint > 0 else "Pink") + " tint removed")
            if r.exposure > 1.02: done.append(f"Brightened {(r.exposure - 1) * 100:.0f}%")
            if r.exposure < .98: done.append(f"Darkened {(1 - r.exposure) * 100:.0f}%")
            if r.shadows > .04: done.append("Dark areas lightened")
            if r.highlights: done.append("Bright areas softened")
            if r.contrast > 1: done.append("Haze removed")
            if r.turn: done.append("Turned upright")
            if r.tilt: done.append(f"Straightened {abs(r.tilt):.1f} degrees")
            if r.denoise > .03: done.append("Color grain reduced")
            if r.clarity: done.append("More depth")
            if r.sharpen: done.append("Sharpened for print")
        words = {"eyes_closed": "closed eyes", "half_closed": "half-closed eyes", "eyes_aside": "eyes looking aside", "mouth_open": "open mouth", "blurred": "blurred face"}
        left = [words[p] for p in self.problems if p in words]
        if not self.final: left = []; done += ["Faces are finished at the end"] if any(p in words and p != "blurred" for p in self.problems) else []
        if left: done.append("Not corrected: " + ", ".join(left) + (" (no good match in this folder)" if left != ["blurred face"] else ""))
        return done or ["Nothing changed: this photo was already good"]
    final: bool = True          # False while doubles and closed eyes are still to be dealt with

@dataclass
class RunResult:
    photos: list
    skipped: list
    seconds_per_photo: float
    report: Path
    total: int
    out: Path = None
    title: str = ""
    style: str = "describe"
    people: list = field(default_factory=list)
    album: list = field(default_factory=list)       # names of the best photos
    spare: dict = field(default_factory=dict)       # doubles that were left out
    crowd: list = field(default_factory=list)       # every face in every photo
    saved = property(lambda s: len(s.photos))
    opened = property(lambda s: [p for p in s.photos if p.eyes and p.version == "auto"])

    def choose(self, p: Saved, version: str):
        """Uses another version of one photo: auto, no_eyes or original. The file in the new folder changes at once."""
        store = Store(self.out / "PhotoFix data")
        try: store.forget(p.file); p.version = version; put_in_folder(p, self.out, self.style, self.title, store); store.choose(p.name, version)
        finally: store.db.close()

    def keep_double(self, name: str) -> Saved:
        """Also saves a double that was left out."""
        p = self.spare.pop(name); p.number = max(x.number for x in self.photos) + 1; store = Store(self.out / "PhotoFix data")
        try: put_in_folder(p, self.out, self.style, self.title, store); store.choose(p.name, "auto", keep=1)
        finally: store.db.close()
        self.photos.append(p); return p

    # ---- people: names, answers and a folder for each person
    book_file = property(lambda s: s.out / "PhotoFix data" / "people.json")
    def book(self) -> dict:
        try: b = json.loads(self.book_file.read_text("utf-8")); [p.update(faces=[np.frombuffer(base64.b64decode(v), np.float32) for v in p["faces"]]) for p in b["named"]]; return b
        except (OSError, ValueError, KeyError): return dict(named=[], files=[])
    def keep_book(self, b): self.book_file.write_text(json.dumps(dict(b, named=[dict(p, faces=[base64.b64encode(np.float32(v).tobytes()).decode() for v in p["faces"]]) for p in b["named"]])), "utf-8")
    def add_person(self, name, faces):
        """A name with one or more pictures of the face. A name that exists already learns the new picture too."""
        name = " ".join(name.split()); b = self.book(); old = next((p for p in b["named"] if p["name"].lower() == name.lower()), None)
        if old: old["faces"] = (old["faces"] + list(faces))[-24:]
        else: b["named"].append(dict(name=name, faces=list(faces), yes=[], no=[]))
        self.keep_book(b)
    def name_person(self, person, name):
        """Gives a found person a name, or changes the name. An empty name makes them nameless again."""
        name = " ".join(name.split()); b = self.book()
        if person["named"] is None: return self.add_person(name, samples(person, self.living())) if name else None
        p = b["named"].pop(person["named"]); self.keep_book(b)
        if name:
            self.add_person(name, p["faces"]); b = self.book(); q = next(x for x in b["named"] if x["name"].lower() == name.lower()); q["yes"] = sorted({*q["yes"], *p["yes"]}); q["no"] = sorted({*q["no"], *p["no"]} - {*q["yes"]}); self.keep_book(b)
    def answer(self, person, photo, yes: bool):
        b = self.book(); p = b["named"][person["named"]]; [p[k].remove(photo) for k in ("yes", "no") if photo in p[k]]; p["yes" if yes else "no"].append(photo); self.keep_book(b)
    def living(self): have = {p.name for p in self.photos}; return [c for c in self.crowd if c["photo"] in have]
    def sorted_people(self) -> list: return sort_people(self.living(), self.book()["named"], SAME_PERSON_AT, LOOKALIKE_GAP)
    def face_picture(self, i) -> Path:
        """A small picture of one face, for the window."""
        c = self.living()[i]; kind = f"who{int(c['box'][0])}-{int(c['box'][1])}"; work = self.out / "PhotoFix data"; path = work / "small" / f"{hashlib.sha1(c['photo'].encode()).hexdigest()[:16]}-{kind}.jpg"
        return path if path.exists() else thumb(work, c["photo"], kind, face_crop(turn(load(c["path"]), c["turn"]).pixels, c["box"]), 300)
    def person_folders(self, people, kinds=("corrected", "original"), tell=lambda i, n: None) -> int:
        """People/<name>/Corrected and People/<name>/Original. Folders from an earlier time are renewed; files that are not ours stay."""
        b = self.book(); by = {p.name: p for p in self.photos}; root = self.out / "People"; folders, used, jobs, n = [], [], [], 0
        for p in people:
            if p["name"] is None: n += 1
            f = folder_name(p["name"] or f"Person {n}", used); used.append(f); folders.append(f)
        for rel in b["files"]:
            q = self.out / rel
            if q.is_file(): q.unlink()
            for d in (q.parent, q.parent.parent, root):
                try: d.rmdir()
                except OSError: break
        for f, p in zip(folders, people):
            for kind in kinds:
                names = set()
                for photo in sorted({q for q, *_ in p["sure"]}, key=lambda q: by[q].number):
                    x = by[photo]; src = x.file if kind == "corrected" else x.sources["original"][0]; name = src.name; k = 2
                    while name.lower() in names: name = f"{src.stem} ({k}){src.suffix}"; k += 1
                    names.add(name.lower()); jobs.append((src, root / f / kind.capitalize() / name, kind))
        need = sum(src.stat().st_size for src, _, kind in jobs if kind == "original"); free = shutil.disk_usage(self.out).free
        if need > free - 5e8 and not clone_works(self.out): raise UserMessage(f"Not enough space for the original photos: {need / 1e9:.1f} GB is needed and {free / 1e9:.1f} GB is free. Choose only corrected photos, or fewer people")
        made = []
        try:
            for i, (src, dst, kind) in enumerate(jobs):
                tell(i, len(jobs))
                if dst.exists(): dst = dst.with_name(f"{dst.stem} (new){dst.suffix}")
                dst.parent.mkdir(parents=True, exist_ok=True); made.append(dst.relative_to(self.out).as_posix()); place(src, dst) if kind == "corrected" else copy(src, dst)
        finally: b["files"] = made; self.keep_book(b)
        return len(made)

    def slideshow(self, photos, music=None, tell=lambda i, n: None) -> Path:
        """A video of the photos with slow movement, soft changes and your own music."""
        return make_slideshow([(p.file, p.faces) for p in photos], music, self.out / "Slideshow.mp4", tell)

    def export(self, photos, kind, tell=lambda i, n: None) -> list:
        """Copies in a size for printing or sharing, in their own folder."""
        folder, size, _ = EXPORTS[kind]; done = []
        for i, p in enumerate(photos):
            tell(i, len(photos)); q = load(p.file); pixels = fit(q.pixels, p.faces, size); target = self.out / folder / p.file.relative_to(self.out).with_suffix(".jpg")
            target.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(pixels).save(target, "JPEG", quality=92, subsampling=0, dpi=(300, 300), exif=q.exif, icc_profile=SRGB); done.append(target)
        return done
    as_is = property(lambda s: sum(p.what == "already good" for p in s.photos))
    left_out = property(lambda s: s.total - len(s.photos))

WORDS = {"check": "Correcting photos", "save": "Taking out doubles and correcting faces"}
class Paused(KeyboardInterrupt): """The user pressed Pause."""

def workers(cores=None, gb=None) -> int:
    """How many photos to work on at once: limited by processor cores and by memory."""
    if cores is None:
        if PHOTOS_AT_ONCE: return PHOTOS_AT_ONCE
        cores, gb = os.cpu_count() or 2, memory_gb()
    return int(np.clip(min(cores // 2, (gb or 8) // 3), 1, 4))

def memory_gb():
    try:
        if os.name != "nt": return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
        import ctypes; state = (ctypes.c_ulonglong * 8)(); ctypes.cast(state, ctypes.POINTER(ctypes.c_ulong))[0] = 64
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)); return round(state[1] / 2**30)
    except (ValueError, OSError, AttributeError): return None

class Ahead:
    """Works on the next few photos in the background and hands them over in order."""
    def __init__(self, n): self.n, self.pool = n, ThreadPoolExecutor(n)
    def __enter__(self): return self
    def __exit__(self, *a): self.pool.shutdown(wait=True, cancel_futures=True)
    def map(self, work, items):
        """Yields (item, wait): call wait() for the finished result."""
        items = iter(items); line = deque()
        def fill():
            while len(line) <= self.n:
                x = next(items, line)
                if x is line: return
                line.append((x, self.pool.submit(work, x)))
        fill()
        while line: x, job = line.popleft(); fill(); yield x, job.result

class Store:
    """Saved progress, so a stopped run carries on where it was."""
    def __init__(self, folder: Path):
        self.db = sqlite3.connect(folder / "progress.db", check_same_thread=False); self.lock = threading.RLock()
        self.db.execute("create table if not exists photos(name text primary key, stamp text, info text, corrected text, error text, seconds real default 0)")
        self.db.execute("create table if not exists files(path text primary key, stamp text)")
        self.db.execute("create table if not exists eyes(name text primary key, key text, pairs text)")
        self.db.execute("create table if not exists notes(name text primary key, text text)")
        self.db.execute("create table if not exists choices(name text primary key, version text, keep int default 0)")
    def note(self, name, notes):
        with self.lock, self.db: self.db.execute("insert or replace into notes values(?,?)", (name, json.dumps(notes)))
    def notes(self, name):
        with self.lock: row = self.db.execute("select text from notes where name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else []
    def choices(self):
        with self.lock: return {n: (v, k) for n, v, k in self.db.execute("select name, version, keep from choices")}
    def choose(self, name, version, keep=0):
        with self.lock, self.db: self.db.execute("insert into choices values(?,?,?) on conflict(name) do update set version=excluded.version, keep=max(keep, excluded.keep)", (name, version, keep))
    def forget(self, path: Path):
        """Takes one of our files out of the new folder, unless the user changed it."""
        row = self.db.execute("select stamp from files where path=?", (str(path),)).fetchone()
        if row and path.exists() and file_stamp(path) == row[0]: path.unlink()
        with self.lock, self.db: self.db.execute("delete from files where path=?", (str(path),))
    def get(self, name):
        with self.lock: return self.db.execute("select stamp, info, corrected, error, seconds from photos where name=?", (name,)).fetchone()
    def put(self, name, stamp, info, error, seconds):
        with self.lock, self.db: self.db.execute("insert or replace into photos values(?,?,?,null,?,?)", (name, stamp, info, error, seconds))
    def corrected(self, name, key, seconds):
        with self.lock, self.db: self.db.execute("update photos set corrected=?, seconds=seconds+? where name=?", (key, seconds, name))
    def eyes(self, name, key):
        with self.lock: row = self.db.execute("select pairs from eyes where name=? and key=?", (name, key)).fetchone()
        return row and json.loads(row[0])
    def keep_eyes(self, name, key, pairs):
        with self.lock, self.db: self.db.execute("insert or replace into eyes values(?,?,?)", (name, key, json.dumps(pairs)))
    def remember(self, path: Path):
        with self.lock, self.db: self.db.execute("insert or replace into files values(?,?)", (str(path), file_stamp(path)))
    def clear_files(self):
        """Removes the photos of the last run, but never one the user has changed since."""
        for path, stamp in self.db.execute("select path, stamp from files").fetchall():
            p = Path(path)
            if p.exists() and file_stamp(p) == stamp: p.unlink()
        with self.lock, self.db: self.db.execute("delete from files")

def file_stamp(p: Path) -> str: st = p.stat(); return f"{st.st_size}-{st.st_mtime_ns}"

EXPORTS = {  # folder, size in pixels (long side, or long x short), text
    "whatsapp": ("For WhatsApp", 2048, "WhatsApp and phone"), "instagram": ("For Instagram", (1350, 1080), "Instagram"),
    "print_10x15": ("Print 10x15 cm", (1800, 1200), "Print 10 x 15 cm"), "print_13x18": ("Print 13x18 cm", (2100, 1500), "Print 13 x 18 cm"),
    "print_20x30": ("Print 20x30 cm", (3600, 2400), "Print 20 x 30 cm")}

def fit(img, faces, size):
    """Crops to the shape of the print without cutting a face. If that is impossible, it adds white borders."""
    h, w = img.shape[:2]
    if isinstance(size, int): return shrink(img, size)[0]
    tw, th = size if w >= h and size != (1350, 1080) else size[::-1]; k = min(w / tw, h / th); cw, ch = tw * k, th * k; cx, cy = w / 2, h / 2; whole = True
    if faces:
        f = np.array(faces); x0, x1 = (f[:, 0] - f[:, 2] * .35).min(), (f[:, 0] + f[:, 2] * 1.35).max(); y0, y1 = (f[:, 1] - f[:, 3] * .5).min(), (f[:, 1] + f[:, 3] * 1.3).max()
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h); whole = x1 - x0 <= cw and y1 - y0 <= ch
        cx, cy = np.clip(cx, x1 - cw / 2, x0 + cw / 2) if whole else cx, np.clip(cy, y1 - ch / 2, y0 + ch / 2) if whole else cy
    how = lambda big: cv2.INTER_AREA if big else cv2.INTER_CUBIC
    if whole:
        x, y = int(np.clip(cx - cw / 2, 0, w - cw)), int(np.clip(cy - ch / 2, 0, h - ch)); return cv2.resize(img[y:y + int(ch), x:x + int(cw)], (tw, th), interpolation=how(k > 1))
    k = min(tw / w, th / h); a, b = round(w * k), round(h * k); page = np.full((th, tw, 3), 255, np.uint8)
    page[(th - b) // 2:(th - b) // 2 + b, (tw - a) // 2:(tw - a) // 2 + a] = cv2.resize(img, (a, b), interpolation=how(k < 1)); return page

def make_slideshow(items, music, target: Path, tell=lambda i, n: None, seconds=4., fade=.8, fps=25) -> Path:
    import imageio_ffmpeg
    W, H = 1920, 1080; hold, mix = int(seconds * fps), int(fade * fps); step = hold - mix; total = step * len(items) + mix; part = target.with_name("Slideshow part.mp4")
    def slide(path, faces, n):
        """One photo on a softly blurred copy of itself. Returns a function that gives each frame."""
        img = shrink(load(path).pixels, 2600)[0]; h, w = img.shape[:2]; back = cv2.resize(cv2.GaussianBlur(cv2.resize(img, (96, 54), interpolation=cv2.INTER_AREA), (0, 0), 5), (W, H), interpolation=cv2.INTER_CUBIC); back = cv2.convertScaleAbs(back, alpha=.55)
        fill = w / h > 1.25; k = max(W / w, H / h) if fill else H * .94 / h; cx, cy = w / 2, h / 2
        if fill and faces:                          # keep the heads in the picture
            f = np.array(faces, float) * (w / load_width(path)); cy = float(np.clip((f[:, 1] + f[:, 3] / 2).mean() + H / k * .08, H / k / 2, h - H / k / 2))
        grow = (1.0, 1.06) if n % 2 else (1.06, 1.0)
        def at(t):
            z = k * (grow[0] + (grow[1] - grow[0]) * t); y = np.clip(cy, H / z / 2, max(h - H / z / 2, H / z / 2)) if fill else cy; m = np.float32([[z, 0, W / 2 - cx * z], [0, z, H / 2 - y * z]])
            return cv2.warpAffine(img, m, (W, H), dst=back.copy(), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        return at
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]; length = total / fps
    if music: cmd += ["-stream_loop", "-1", "-i", str(music), "-map", "0:v", "-map", "1:a:0", "-af", f"afade=t=out:st={max(length - 3, 0):.2f}:d=3", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", f"{length:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)]
    log = target.with_name("Slideshow part.txt"); black = np.zeros((H, W, 3), np.uint8)
    with open(log, "wb") as err: out = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        before = None
        for n, (path, faces) in enumerate(items):
            now = slide(path, faces, n); tell(n, len(items))
            for i in range(step):
                f = now(i / hold)
                if i < mix: f = cv2.addWeighted(f, i / mix, before((step + i) / hold) if before else black, 1 - i / mix, 0)
                out.stdin.write(f.data)
            before = now
        for i in range(mix): out.stdin.write(cv2.convertScaleAbs(before((step + i) / hold), alpha=1 - i / mix).data)
        out.stdin.close()
        if out.wait(): raise OSError
    except (BrokenPipeError, OSError):
        out.kill(); raise UserMessage("The slideshow could not be made. " + ("Try another music file, for example an MP3. " if music else "") + log.read_text(errors="ignore")[-200:])
    except BaseException: out.kill(); raise
    finally: log.unlink(missing_ok=True)
    os.replace(part, target); return target

def load_width(path) -> int:
    with Image.open(path) as im: w, h = im.size; return h if im.getexif().get(274, 1) >= 5 else w

def face_crop(pixels, box, room=.35):
    x, y, w, h = box; return pixels[max(int(y - h * room), 0):int(y + h * (1 + room)), max(int(x - w * room), 0):int(x + w * (1 + room))]

def faces_in(path, engine) -> list:
    """The faces on a picture someone gives us: what each looks like to the app, and a small picture to choose from. Largest first."""
    p = load(path); turn(p, engine.upright(p)); faces = sorted(engine.find_faces(p), key=lambda f: -f.box[2])
    return [(np.float32(f.identity), Image.fromarray(np.ascontiguousarray(shrink(face_crop(p.pixels, f.box), 360)[0]))) for f in faces]

def clone(src, dst) -> bool:
    """On a Mac: a real, separate copy that needs no extra space until one of them changes."""
    if sys.platform != "darwin": return False
    try: import ctypes; return ctypes.CDLL(None, use_errno=True).clonefile(os.fsencode(src), os.fsencode(dst), 0) == 0
    except (OSError, AttributeError): return False
def copy(src, dst): clone(src, dst) or shutil.copy2(src, dst)
def clone_works(folder) -> bool:
    a, b = Path(folder) / ".photofix-a", Path(folder) / ".photofix-b"
    try: a.write_bytes(b"x"); return clone(a, b)
    except OSError: return False
    finally: a.unlink(missing_ok=True); b.unlink(missing_ok=True)

def find_people(shots, info, corrected, work) -> list:
    """Groups the faces into people, most photographed first. Everything stays on this computer."""
    faces = sorted(((f, s) for s in shots for f in s.faces if f.box[2] >= 80 and abs(f.yaw) < 45 and f.sharpness > BLURRED_BELOW / 2), key=lambda x: -x[0].box[2]); groups = []; middle = np.zeros((0, 128), np.float32)
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    for f, s in faces:
        v = unit(f.identity); near = middle @ v if len(groups) else np.zeros(0); i = int(near.argmax()) if len(near) else -1
        if i >= 0 and near[i] >= SAME_PERSON_AT: groups[i].append((f, s)); middle[i] = unit(middle[i] * (len(groups[i]) - 1) + v)
        else: groups.append([(f, s)]); middle = np.vstack([middle, v[None]])
    people = []
    for g in groups:
        names = list(dict.fromkeys(info[id(s)][0] for _, s in g))
        if len(names) < 2: continue
        f, s = max(g, key=lambda x: min(x[0].box[2], 400) * (1 - abs(x[0].yaw) / 90) * (.4 if set(problems(x[0])) & {*WRONG_EYES, "blurred"} else 1)); name = info[id(s)][0]
        kind = f"person{int(f.box[0])}-{int(f.box[1])}"; path = work / "small" / f"{hashlib.sha1(name.encode()).hexdigest()[:16]}-{kind}.jpg"
        people.append((len(names), dict(photos=names, picture=path), f, s, kind))
    people = sorted(people, key=lambda x: -x[0])[:60]
    for _, d, f, s, kind in people:
        if not d["picture"].exists():
            img = turn(load(s.path), info[id(s)][1].turn).pixels; x, y, w, h = f.box; m = .35
            thumb(work, info[id(s)][0], kind, img[max(int(y - h * m), 0):int(y + h * (1 + m)), max(int(x - w * m), 0):int(x + w * (1 + m))], 360)
    return [d for _, d, *_ in people]

class Clock:
    """Turns steps into one overall percentage and the time left."""
    SHARE = {"check": (0, 85), "save": (85, 15)}
    def __init__(self, now=time.time): self.now, self.stage, self.marks = now, None, []
    def step(self, stage, i, n):
        if stage != self.stage: self.stage, self.marks = stage, []
        self.marks = (self.marks + [self.now()])[-31:]; start, share = self.SHARE[stage]; left = None
        if len(self.marks) > 3:
            each = (self.marks[-1] - self.marks[0]) / (len(self.marks) - 1)
            left = each * (n - i) + (each * .15 * n if stage == "check" else 0)
        return start + share * i / n, left

def in_words(seconds) -> str:
    if seconds is None: return ""
    m = round(seconds / 60)
    if seconds < 45: return "less than 1 minute left"
    if m < 60: return f"about {m} minute{'s' if m > 1 else ''} left"
    return f"about {m // 60} hour{'s' if m // 60 > 1 else ''} left" if m % 60 == 0 else f"about {m // 60} h {m % 60} min left"

def bar(clock):
    def show(stage, i, n, name):
        pct, left = clock.step(stage, i, n)
        print(f"\r{pct:3.0f}%  {WORDS[stage]}: {i + 1} of {n}  {in_words(left)}".ljust(78), end="" if i + 1 < n else "\n", flush=True)
    return show

def place(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try: os.link(src, dst)                          # no extra disk space on the same drive
    except OSError: shutil.copy2(src, dst)

def new_name(rel: Path, ext: str, what: str, doubles: int, style: str, number: int, title: str, event="") -> Path:
    if event: return Path(event) / new_name(Path(rel.name), ext, what, doubles, style, number, title)
    if style == "number": return Path(f"{title} {number:04d}{ext}")
    if style == "original": return rel.with_name(rel.stem + ext)
    best = f" - best of {doubles}" if doubles > 1 else ""
    return rel.with_name(f"{rel.stem}{best} - {what}{ext}")

def put_in_folder(p: Saved, out: Path, style: str, title: str, store, used=None):
    """Puts the chosen version of a photo into the new folder under its name."""
    src, p.what = p.sources.get(p.version) or p.sources["auto"]; rel = Path(p.name)
    target = new_name(rel, src.suffix, p.what, len(p.group), style, p.number, title, p.event); used = set() if used is None else used
    if str(target).lower() in used: target = target.with_name(f"{target.stem} ({rel.suffix[1:].lower()}){target.suffix}")
    while str(target).lower() in used or (out / target).exists(): target = target.with_name(f"{target.stem} (new){target.suffix}")
    used.add(str(target).lower()); p.file = out / target; p.file.parent.mkdir(parents=True, exist_ok=True)
    if src == p.sources["original"][0]: shutil.copy2(src, p.file)        # never link to an original
    else: place(src, p.file)
    store.remember(p.file)

def run(source, out, engine=None, quiet=False, progress=None, options: Options | None = None, on_saved=None) -> RunResult:
    o = options or Options(); source, out = Path(source).resolve(), Path(out).resolve()
    if not source.is_dir(): raise UserMessage(f"This folder was not found: {source}")
    try: check_folders(source, out)
    except ValueError as e: raise UserMessage(str(e))
    try: os.listdir(source)
    except PermissionError: raise UserMessage(f"Your computer did not allow PhotoFix to open '{source.name}'. On a Mac: open System Preferences, Security & Privacy, Privacy, Files and Folders, and allow Terminal. Or move the photos to a new folder in your home folder.")
    files = find_photos(source)
    if not files:
        raw = sum(p.suffix.lower() in RAW_TYPES for p in source.rglob("*"))
        if raw: raise UserMessage(f"No photos found that this version can open. The folder has {raw:,} camera RAW files. Please export them as JPEG first.")
        raise UserMessage("No photos found in this folder. PhotoFix opens JPEG, PNG and HEIC photos.")
    work = out / "PhotoFix data"; fresh = not (work / "progress.db").exists()
    if fresh and out.exists() and any(not p.name.startswith(".") and p.name.lower() not in ("desktop.ini", "thumbs.db") for p in out.iterdir()):
        raise UserMessage(f"The folder '{out.name}' already has other files in it. Choose an empty folder, so nothing gets mixed up.")
    if fresh:
        need = int(sum(f.stat().st_size for f in files) * 2.2) + 200_000_000; spot = next(p for p in out.parents if p.exists())
        free = shutil.disk_usage(spot).free
        if free < need: raise UserMessage(f"Not enough free disk space. This needs about {need/1e9:.1f} GB, and {free/1e9:.1f} GB is free. Choose a smaller photo folder, or put the new folder on an external drive.")
    engine = engine or Engine()
    tell = progress or ((lambda *a: None) if quiet else bar(Clock()))
    (work / "small").mkdir(parents=True, exist_ok=True); store = Store(work)
    try: return _run(source, out, work, store, files, engine, tell, o, on_saved or (lambda *a: None))
    finally: store.db.close()

def _run(source, out, work, store, files, engine, tell, o, on_saved) -> RunResult:
    shots, info, skipped, n = [], {}, [], workers(); cv2.setNumThreads(max((os.cpu_count() or 2) // n, 1))
    names = [f.relative_to(source).as_posix() for f in files]; stamps = [f"{file_stamp(f)}-16-{o.strength}-{o.crop}-{o.straighten}-{SMALLEST_FACE}" for f in files]
    good = work / "corrected"
    known = {name: row for name in names if (row := store.get(name))}
    todo = [i for i, name in enumerate(names) if name not in known or known[name][0] != stamps[i] or known[name][3]]

    def look(i):
        t = time.time()
        try:
            p = load(files[i]); path = files[i]; thumb(work, names[i], "before", p.pixels); quarters = engine.upright(p) if o.straighten else 0; turn(p, quarters); middle = shrink(p.pixels, 1920)[0]; small = shrink(middle)[0]; faces = engine.find_faces(p); gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            d = dict(taken=p.taken_at and p.taken_at.isoformat(), print=[round(float(v), 1) for v in fingerprint(small)],
                     sharp=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                     size=p.pixels.shape[1::-1], camera=p.camera)
            full = make_recipe(p, faces, o.strength, small, engine.tools().people.process(shrink(small, 512)[0]).segmentation_mask if o.crop and faces else None); full.turn = quarters; recipe = chosen(full, o); key, notes, pixels = None, [], None
            if not (o.keep_good and already_good(recipe)):      # correct it now, while it is open
                pixels, used, notes = correct(p, faces, recipe, o, small)
                if used is not recipe or pixels is None: full = replace(full, **{n: getattr(used, n) for n in ("temperature", "tint", "exposure", "shadows", "highlights", "contrast", "saturation", "clarity", "sharpen", "denoise")}) if pixels is not None else Recipe(); recipe = chosen(full, o)
            for f in faces: f.light, f.tone = (lambda i, q: (skin_light(i, q), tuple(float(v) for v in skin_tone(i, q)[1:])))(p.pixels if pixels is None else pixels, f if pixels is None else move_face(f, frame(p.pixels.shape[1::-1], recipe)[0]))
            d["faces"], d["recipe"] = [x.to_json() for x in faces], asdict(full)
            if pixels is not None:
                path = save(p, pixels, source, good); thumb(work, names[i], "after", pixels); key = json.dumps([asdict(recipe), o.red_eye, o.skin])
            return (json.dumps(d), None, (time.time() - t) / n), key, path, sorted({x for f in faces for x in problems(f)}), recipe, notes
        except (BadPhoto, cv2.error, MemoryError) as e: return (None, f"{e}"[:300] or type(e).__name__, 0), None, None, [], None, []
    with Ahead(n) as ahead:                         # 1. look at every photo
        for i, ready in ahead.map(look, todo):
            tell("check", i, len(files), names[i]); row, key, path, found, recipe, notes = ready(); store.put(names[i], stamps[i], *row)
            if key: store.corrected(names[i], key, 0); store.note(names[i], notes)
            if path is None: continue
            rel = Path(names[i]); what = "corrected" if key else "already good"       # into the new folder at once; tidied up at the end
            early = out / new_name(rel, path.suffix, what, 1, o.names, i + 1, source.name)
            if not early.exists():
                if key: place(path, early)
                else: early.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, early)
                store.remember(early)
            on_saved(Saved(names[i], early, what, [names[i]], found, final=False, recipe=recipe if key else None, notes=notes), small_copy(work, names[i], "before"), small_copy(work, names[i], *(("after",) if key else ()), "before"))
    for f, name in zip(files, names):
        row = store.get(name)
        if row[3]: skipped.append((name, "This file is damaged or is not a photo.")); continue
        d = json.loads(row[1]); s = Shot(f, d["taken"] and datetime.fromisoformat(d["taken"]), np.float32(d["print"]), [Face.from_json(x) for x in d["faces"]], d["sharp"])
        shots.append(s); info[id(s)] = (name, chosen(Recipe(**{**d["recipe"], "crop": tuple(d["recipe"]["crop"])}), o), d["size"]); s.camera = d["camera"]

    # 2. find doubles and choose what to save
    judge_eyes(shots); groups = group_shots(shots); home = {id(s): g for g in groups for s in g}
    for g in groups if not o.one_of_similar else []:    # doubles that are all kept get matching colors
        for s, r in zip(g, share_recipe([info[id(s)][1] for s in g])): info[id(s)] = (info[id(s)][0], r, info[id(s)][2])
    change = match_cameras(shots, [s.camera for s in shots]) if o.cameras else {}
    for s in shots:
        if s.camera in change: t, ti = change[s.camera]; name, rec, size = info[id(s)]; info[id(s)] = (name, replace(rec, temperature=round(rec.temperature + t, 4), tint=round(rec.tint + ti, 4)), size)
    happening = events(shots) if o.by_event else {}
    choices = store.choices(); every = [s for g in groups for s in g]
    picked = every if not o.one_of_similar else [b for g in groups for b in [best_shot(g)]]; first = {id(s) for s in picked}
    picked += [s for s in every if id(s) not in first and choices.get(info[id(s)][0], ("", 0))[1]]
    locks = {id(s): threading.Lock() for s in shots}

    def corrected(s) -> Path:                       # corrects a photo once and keeps it
        with locks[id(s)]: return _corrected(s)
    def _corrected(s) -> Path:
        name, r, _ = info[id(s)]; path = good / output_name(Path(name)); key = json.dumps([asdict(r), o.red_eye, o.skin])
        if store.get(name)[2] != key or not path.exists():
            t = time.time(); p = turn(load(s.path), r.turn); notes = []; pixels = apply_recipe(p, s.faces, r, o, notes); store.note(name, notes)
            save(p, pixels, source, good); thumb(work, name, "after", pixels); store.corrected(name, key, (time.time() - t) / n)
        return path
    straight = lambda s: frame(info[id(s)][2], info[id(s)][1])[0]
    leave = {id(s) for s in picked if o.keep_good and already_good(info[id(s)][1]) and (len(home[id(s)]) == 1 or not o.one_of_similar)}     # the best of doubles is always finished
    for s in picked:                                # and it gets everyone's best face from its doubles
        for f in s.faces:
            if len(home[id(s)]) > 1 and f.smile < .5 and abs(f.yaw) <= 25 and not f.eyes_covered and any(d.smile >= max(.5, f.smile + .3) and same_person_score(f, d) >= SAME_PERSON_AT for x in home[id(s)] if x is not s for d in x.faces): f.dull = True
    def shut(s):
        """Faces whose eyes need work, limited to what is checked."""
        want = (("eyes_closed", "half_closed") if o.open_eyes else ()) + (("eyes_aside",) if o.eyes_forward else ())
        return [f for f in s.faces if any(p in want for p in problems(f))]
    everything = hashlib.sha1(json.dumps([[info[id(s)][0], store.get(info[id(s)][0])[0], asdict(info[id(s)][1])] for s in shots] + [o.red_eye, SAME_PERSON_AT, LOOKALIKE_GAP, MAX_ANGLE_GAP, MIN_SIZE_RATIO, MAX_LIGHT_GAP, 12, EYES_CLOSED_AT, HALF_CLOSED_AT, EYES_ASIDE_AT, o.open_eyes, o.eyes_forward, o.smiles, o.even]).encode()).hexdigest()

    def open_closed(s):
        """Opens the closed eyes in one photo. Returns what to show in the report, and how many stayed closed."""
        name = info[id(s)][0]; closed = shut(s); dull = [f for f in s.faces if f.dull or f.gape] if o.smiles else []; ignored = ["eyes_closed"] if any("eyes_closed" in problems(f) and not any(f is x for x in closed) for f in s.faces) else []
        todo = [f for f in s.faces if any(f is x for x in (*closed, *dull))]; dim = [move_face(f, straight(s)) for f in s.faces if f.lift] if o.even else []
        if not todo and not dim: return [], ignored
        known = store.eyes(name, everything); final = work / "eyes opened" / output_name(Path(name))
        if known is not None and (not (known["shown"] or known["lit"]) or final.exists()): s.lit = known["lit"]; return [(work / "small" / a, work / "small" / b, d, kind) for a, b, d, kind in known["shown"]], known["still"]
        done, pixels, p, still = [], None, None, set(ignored); s.lit = len(dim)
        if dim: p = load(corrected(s)); pixels = lift_faces(p.pixels, dim)
        for f in todo:
            here = move_face(f, straight(s)); wrong = any(f is x for x in closed); solved = False
            if wrong and "eyes_aside" in problems(f) and not f.gape and not (f.dull and o.smiles):      # their own eyes, turned to the lens
                if pixels is None: p = load(corrected(s)); pixels = p.pixels
                got = engine.face_camera(pixels, here)
                if got is not None: pixels = got; done.append((here, Donor(s, f, 1., True), "eyes_aside")); solved = "eyes"
            for way, d in ([("face", d) for d in find_smiles(f, s, home[id(s)], shots)] if any(f is x for x in dull) else []) + ([("eyes", d) for d in find_donors(f, s, groups)] if wrong else []) if not solved else []:
                if pixels is None: p = load(corrected(s)); pixels = p.pixels
                there = move_face(d.face, straight(d.shot)); other = load(corrected(d.shot)).pixels
                if d.flip: there, other = mirrored(there, other.shape[1]), cv2.flip(other, 1)
                got = (engine.change_face if way == "face" else engine.open_eyes)(pixels, here, other, there)
                if got is None: continue
                pixels = got; done.append((here, d, "face" if way == "face" else "eyes_aside" if "eyes_aside" in problems(f) else "closed")); solved = way; break
            if (wrong and not solved) or (f.gape and o.smiles and solved != "face"): still.update(p_ for p_ in problems(f) if p_ in (("mouth_open",) if solved == "eyes" else WRONG))
        shown = []
        if done or dim:
            save(p, pixels, good, work / "eyes opened"); thumb(work, name, "final", pixels)
            for m, (f, d, kind) in enumerate(done):
                x, y, w, h = f.box; c = np.s_[max(int(y - h*.25), 0):int(y + h*1.25), max(int(x - w*.35), 0):int(x + w*1.35)]
                shown.append((thumb(work, name, f"eyes{m}a", p.pixels[c], 520), thumb(work, name, f"eyes{m}b", pixels[c], 520), info[id(d.shot)][0], kind))
        store.keep_eyes(name, everything, dict(shown=[(a.name, b.name, d, kind) for a, b, d, kind in shown], still=sorted(still), lit=len(dim))); return shown, sorted(still)

    going = {id(s) for s in picked}
    def describe(s, eyes, still, number) -> Saved:
        name = info[id(s)][0]; found = sorted({p for f in s.faces for p in problems(f)}); g = home[id(s)]; fine = id(s) in leave or (id(s) not in going and already_good(info[id(s)][1]) and o.keep_good)
        plain = s.path if fine else good / output_name(Path(name)); word = "already good" if fine else "corrected"; full = "corrected" if s.lit else word
        what = "please check" if still or "blurred" in found else ("face corrected" if any(e[3] == "face" for e in eyes) else "eyes opened" if any(e[3] == "closed" for e in eyes) else "eyes corrected") if eyes else full
        sources = dict(auto=(work / "eyes opened" / output_name(Path(name)) if eyes or s.lit else plain, what), original=(s.path, "original"))
        if eyes or s.lit: sources["no_eyes"] = (plain, word)
        return Saved(name, None, what, [info[id(x)][0] for x in g] if o.one_of_similar else [name], [p for p in found if (p not in WRONG or p in still) and (p != "looking_away" or "eyes_aside" not in found)], eyes,
                     size=info[id(s)][2] if fine else frame(info[id(s)][2], info[id(s)][1])[1], sources=sources, number=number, recipe=None if fine else info[id(s)][1], notes=[] if fine else store.notes(name), lit=s.lit, matched=s.camera in change and not fine, event=happening.get(id(s), ""), score=picture_score(s), faces=[move_face(f, straight(s)).box for f in s.faces])

    # 3. finish the photos one by one, each going straight into the new folder
    store.clear_files(); photos, used = [], set()
    picked.sort(key=lambda s: (s.taken_at is None, s.taken_at or datetime.min, info[id(s)][0]))
    def finish(s):
        eyes, still = open_closed(s); return eyes, still, None if id(s) in leave else corrected(s)
    ahead = Ahead(n)
    with ahead:
      for i, (s, ready) in enumerate(ahead.map(finish, picked)):
        name = info[id(s)][0]; tell("save", i, len(picked), name)
        eyes, still, done = ready(); p = describe(s, eyes, still, i + 1); p.version = choices.get(name, ("auto", 0))[0]
        if p.version not in p.sources: p.version = "auto"
        put_in_folder(p, out, o.names, source.name, store, used); photos.append(p)
        on_saved(p, *pictures(work, p))
    each = float(np.mean([store.get(info[id(s)][0])[4] for s in shots])) if shots else 0.
    have = {p.name for p in photos}; spare = {info[id(s)][0]: describe(s, [], [], 0) for s in every if info[id(s)][0] not in have}
    result = RunResult(photos, skipped, each, out / "Report.html", len(shots), out, source.name, o.names, find_people(shots, info, corrected, work), spare=spare, crowd=[dict(c, path=s.path, turn=info[id(s)][1].turn) for s in shots for c in crowd_of(info[id(s)][0], s.faces, BLURRED_BELOW / 2)]); result.album = best_album(photos, result.people)
    write_report(result, source.name, out); return result


# ---------------------------------------------------------------- 7. the report
def small_copy(work, name, *kinds) -> Path:
    """The small picture of a photo: the first of these kinds that exists."""
    base = hashlib.sha1(name.encode()).hexdigest()[:16]; return next(p for p in (work / "small" / f"{base}-{k}.jpg" for k in kinds) if p.exists())

def pictures(work, p: Saved):
    """The small before and after pictures for the version in use."""
    after = () if p.version == "original" else ("final", "after") if p.version == "auto" and (p.eyes or p.lit) else ("after",) if p.sources[p.version][0] != p.sources["original"][0] else ()
    return small_copy(work, p.name, "before"), small_copy(work, p.name, *after, "before")

def thumb(work, name, kind, pixels, side=720) -> Path:
    path = work / "small" / f"{hashlib.sha1(name.encode()).hexdigest()[:16]}-{kind}.jpg"
    small = shrink(pixels, side)[0]
    if max(small.shape[:2]) < 360: small = cv2.resize(small, None, fx=360/max(small.shape[:2]), fy=360/max(small.shape[:2]), interpolation=cv2.INTER_CUBIC)
    Image.fromarray(small).save(path, quality=86); return path

LABEL = {"eyes_closed": "Eyes closed", "half_closed": "Eyes half closed", "eyes_aside": "Eyes looking aside", "mouth_open": "Mouth open", "head_turned": "Head turned", "looking_away": "Looking away", "weak_expression": "Serious expression", "blurred": "Blurred face"}
CSS = """
:root{--bg:#f5f4f1;--card:#fff;--ink:#23211e;--soft:#6d6861;--line:#dedad3;--mark:#1f5f56}
@media(prefers-color-scheme:dark){:root{--bg:#191918;--card:#232321;--ink:#efede8;--soft:#aaa59c;--line:#3a3936;--mark:#7cc4b7}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:40px 20px 80px}h1{font-size:30px;margin:0 0 4px;line-height:1.2}h2{font-size:21px;margin:52px 0 4px}
p{margin:0 0 16px;color:var(--soft);max-width:68ch}nav{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 0;display:flex;gap:22px;flex-wrap:wrap}
a{color:var(--mark)}dl{display:flex;flex-wrap:wrap;gap:14px 44px;margin:24px 0}dt{color:var(--soft);font-size:14px}dd{margin:0;font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.photo,.eye{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin:14px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
figure{margin:0;min-width:0}img{width:100%;height:auto;max-height:560px;object-fit:contain;display:block;border-radius:4px;background:var(--bg)}figcaption{font-size:14px;color:var(--soft);padding-top:5px}
.name{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0 0 10px;font-weight:600;overflow-wrap:anywhere}.name span{font-weight:400;color:var(--soft)}.name b{color:var(--mark)}
.group{display:flex;gap:10px;overflow-x:auto;padding:10px 0 14px;border-bottom:1px solid var(--line)}.group figure{flex:0 0 210px}.group .top img{outline:3px solid var(--mark);outline-offset:-3px}.group .top figcaption{color:var(--mark);font-weight:600}
.done{margin:10px 0 0;font-size:15px}
@media(max-width:640px){.pair{gap:6px}.photo,.eye{padding:8px}h1{font-size:25px}}"""

def print_size(size) -> str:
    """The largest good print at 300 dots per inch."""
    w, h = (round(v / 300 * 2.54) for v in size); return f"{w} x {h} cm" if min(size) >= 1000 else "too small to print well"

def write_report(result: RunResult, title: str, out: Path) -> Path:
    e = html.escape; ref = lambda p: quote(Path(p).relative_to(out).as_posix()); data = out / "PhotoFix data"
    small = lambda name, *kinds: ref(small_copy(data, name, *kinds, "before"))
    pic = lambda src, text, link=None, cls="": f'<figure{cls}>' + (f'<a href="{link}">' if link else "") + f'<img loading="lazy" src="{src}" alt="{e(text)}">' + ("</a>" if link else "") + f"<figcaption>{e(text)}</figcaption></figure>"
    new = lambda p: p.file.relative_to(out).as_posix()
    many = [p for p in result.photos if len(p.group) > 1]; check = [p for p in result.photos if p.what == "please check"]; hours = result.seconds_per_photo * 3000 / 3600
    fact = lambda a, b: f"<div><dt>{a}</dt><dd>{b}</dd></div>"
    parts = [f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)} - photo report</title><style>{CSS}</style><main>
<h1>{e(title)}</h1><p>Your original photos were not changed. Click a new photo to open it at full size.</p>
<dl>{fact("Photos checked", result.total)}{fact("Saved in the new folder", result.saved)}{fact("Doubles left out", result.left_out)}{fact("Already good", result.as_is)}{fact("Faces corrected", len(result.opened))}{fact("Please check", len(check))}{fact("Time per photo", f"{result.seconds_per_photo:.1f} sec")}{fact("Estimate for 3,000", f"{hours:.1f} hours" if hours >= 1 else f"{max(hours*60, 1):.0f} min")}</dl>
<nav><a href="#eyes">Faces corrected</a><a href="#doubles">Doubles</a><a href="#check">Please check</a><a href="#all">All photos</a><a href="#skipped">Skipped files</a></nav>
<h2 id="eyes">Faces corrected</h2><p>Eyes and smiles come from another real photo of the same person, or their own eyes were turned to the lens. Check that it is the right person and looks natural. If not, choose "Without face change" in PhotoFix.</p>"""]
    for p in result.opened:
        for a, b, donor, kind in p.eyes:
            parts.append(f'<div class="eye"><div class="name">{e(new(p))} <span>{"Own eyes, turned to the lens" if donor == p.name else ("Expression" if kind == "face" else "Eyes") + " from " + e(donor)}</span> <a href="{ref(data / "corrected" / output_name(Path(p.name)))}">Version without the face change</a></div><div class="pair">{pic(ref(a), "Before")}{pic(ref(b), "After", ref(p.file))}</div></div>')
    if not result.opened: parts.append("<p>No faces were changed.</p>")
    parts.append('<h2 id="doubles">Doubles</h2><p>Only the outlined photo was saved. The others are still in your original folder.</p>')
    for p in many:
        parts.append('<div class="group">' + pic(ref(pictures(data, p)[1]), "Saved: " + p.file.name, ref(p.file), ' class="top"') + "".join(pic(small(n), "Left out: " + Path(n).name) for n in p.group if n != p.name) + "</div>")
    if not many: parts.append("<p>No doubles were left out.</p>")
    parts.append('<h2 id="check">Please check</h2><p>These were saved, but eyes or an open mouth had no good match in this folder, or a face is blurred.</p><ul>' + "".join(f'<li><a href="{ref(p.file)}">{e(new(p))}</a></li>' for p in check) + "</ul>" if check else '<h2 id="check">Please check</h2><p>Nothing to check.</p>')
    parts.append('<h2 id="all">All photos</h2><p>Every photo in the new folder, before and after.</p>')
    for p in result.photos:
        notes = f'<span>{", ".join(LABEL[x] for x in p.problems)}</span>' if p.problems else ""
        notes += f"<span>Prints up to {print_size(p.size)}</span>" if min(p.size) >= 1000 else "<span>Too small to print well</span>"
        body = pic(small(p.name), "Already good, saved without changes", ref(p.file)) if p.what == "already good" else pic(small(p.name), "Before") + pic(ref(pictures(data, p)[1]), "Original, by your choice" if p.version == "original" else "After", ref(p.file))
        parts.append(f'<div class="photo"><div class="name">{e(new(p))} {notes}</div><div class="pair">{body}</div><p class="done">{e(". ".join(p.details()))}.</p></div>')
    parts.append('<h2 id="skipped">Skipped files</h2>' + ("".join(f"<p>{e(n)}: {e(why)}</p>" for n, why in result.skipped) or "<p>None. Every photo could be opened.</p>") + "</main></html>")
    path = out / "Report.html"; path.write_text("\n".join(parts), "utf-8"); return path


# ---------------------------------------------------------------- start
def new_folder_for(source) -> Path: return Path(source).with_name(Path(source).name + " - corrected")

class Window:
    """The app window: choose a folder, set the checkmarks, press Start."""
    PHOTO = [("color", "Natural colors"), ("light", "Dark or bright photos"), ("straighten", "Turn and straighten photos"), ("crop", "Crop empty space at the edges"),
             ("clean", "Less grain, more depth, sharp for print"), ("weak", "Small WhatsApp photos larger and cleaner"), ("cameras", "Same skin color from every camera")]
    PEOPLE = [("open_eyes", "Open closed and half-closed eyes"), ("eyes_forward", "Eyes looking aside in posed photos"), ("smiles", "Open mouths and missing smiles"), ("red_eye", "Red-eye and dull eyes"),
              ("skin", "Skin, dark circles, teeth and glasses"), ("chin", "Double chin, softened with light"), ("even", "More light on people in shadow")]
    SAVES = [("one_of_similar", "Save only the best photo when there are doubles"), ("keep_good", "Keep photos that are already good as they are"), ("by_event", "A folder for each event, by day and time")]
    NAMING = [("describe", "Name and what was done", "IMG_001 - eyes opened"), ("original", "Same name as before", "IMG_001"), ("number", "Numbered by date", "Wedding 0001")]

    def __init__(self, source="", out="", engine=None):
        import tkinter as tk; from tkinter import ttk
        try: import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception: pass
        self.tk, self.ttk, self.engine, self.inbox, self.pause, self.result, self.busy = tk, ttk, engine, queue.Queue(), threading.Event(), None, False
        root = self.root = tk.Tk(); root.title("PhotoFix"); root.resizable(False, False); root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root); themes = style.theme_names(); mac = "aqua" in themes
        import tkinter.font as tkfont
        style.theme_use("aqua" if mac else "vista" if "vista" in themes else "clam"); soft = "#6d6861"
        if mac: font, size = tkfont.nametofont("TkDefaultFont").actual("family"), 13; soft = "#7d7a75"; root.configure(bg="systemWindowBackgroundColor")
        else:
            font, size, paper = "Segoe UI" if os.name == "nt" else "Helvetica", 10, "#fbfaf8"; root.configure(bg=paper)
            style.configure(".", background=paper, foreground="#23211e", font=(font, size)); style.configure("TButton", padding=(12, 6))
            for w in ("TCheckbutton", "TRadiobutton"): style.map(w, background=[("active", paper)])
        style.configure("Title.TLabel", font=(font, size + 8, "bold")); style.configure("Head.TLabel", font=(font, size + 1, "bold")); style.configure("Soft.TLabel", foreground=soft)
        self.main = f = ttk.Frame(root, padding=24); f.grid(sticky="nw"); self.view = ttk.Frame(root, padding=24); self.controls = []; self.build_view(self.view, font, size)
        ttk.Label(f, text="PhotoFix", style="Title.TLabel").grid(sticky="w", columnspan=2)
        ttk.Label(f, text="Your original photos are never changed.", style="Soft.TLabel").grid(sticky="w", columnspan=2, pady=(0, 16))
        self.source, self.out = tk.StringVar(value=source), tk.StringVar(value=out or (str(new_folder_for(source)) if source else ""))
        for label, var, pick in (("Photo folder", self.source, self.pick_source), ("New folder", self.out, self.pick_out)):
            row = ttk.Frame(f); row.grid(sticky="ew", columnspan=2, pady=4)
            ttk.Label(row, text=label, width=13).pack(side="left"); entry = ttk.Entry(row, textvariable=var, width=56); entry.pack(side="left", padx=(0, 8), ipady=3)
            button = ttk.Button(row, text="Choose", command=pick); button.pack(side="left"); self.controls += [entry, button]
        d = Options(); self.vars = {n: tk.BooleanVar(value=getattr(d, n)) for n, _ in self.PHOTO + self.PEOPLE + self.SAVES}
        self.strength, self.names = tk.StringVar(value=d.strength), tk.StringVar(value=d.names)
        left, right = ttk.Frame(f), ttk.Frame(f); left.grid(row=4, column=0, sticky="nw", pady=(18, 0)); right.grid(row=4, column=1, sticky="nw", padx=(36, 0), pady=(18, 0))
        def head(box, text, top=0): ttk.Label(box, text=text, style="Head.TLabel").pack(anchor="w", pady=(top, 6))
        def add(w, **k): w.pack(anchor="w", pady=2, **k); self.controls.append(w)
        for box, title, rows in ((left, "Correct the photo", self.PHOTO), (right, "Correct the people", self.PEOPLE), (left, "Save", self.SAVES)):
            head(box, title, 16 if title == "Save" else 0)
            for n, text in rows: add(ttk.Checkbutton(box, text=text, variable=self.vars[n]))
        head(right, "File names", 16)
        for n, text, sample in self.NAMING:
            row = ttk.Frame(right); row.pack(anchor="w", pady=2); w = ttk.Radiobutton(row, text=text, value=n, variable=self.names); w.pack(side="left"); self.controls.append(w)
            ttk.Label(row, text=sample, style="Soft.TLabel").pack(side="left", padx=(10, 0))
        row = ttk.Frame(f); row.grid(row=5, column=0, columnspan=2, sticky="w", pady=(16, 0)); ttk.Label(row, text="Strength", style="Head.TLabel").pack(side="left", padx=(0, 16))
        for n in ("light", "natural", "strong"):
            w = ttk.Radiobutton(row, text=n.capitalize(), value=n, variable=self.strength); w.pack(side="left", padx=(0, 14)); self.controls.append(w)
        self.text = tk.StringVar(value="Choose your photo folder, then press Start." if not source else "Press Start when you are ready.")
        ttk.Label(f, textvariable=self.text, wraplength=640, justify="left").grid(row=6, column=0, columnspan=2, sticky="w", pady=(24, 0))
        self.start = ttk.Button(f, text="Start", command=self.begin); self.start.grid(row=7, column=0, columnspan=2, sticky="e", pady=(16, 0))

    PICTURE = (470, 350)
    VIEWS = ["All photos", "Faces corrected", "Please check", "Doubles left out", "Best for album"]
    def items(self):
        """The photos in the chosen view."""
        if self.person: return [e for e in self.photos if e[0].name in self.person["photos"]]
        want = self.filter.get()
        if want == self.VIEWS[1]: return [e for e in self.photos if e[0].eyes]
        if want == self.VIEWS[2]: return [e for e in self.photos if e[0].what == "please check"]
        if want == self.VIEWS[3] and self.result: return [(p, *pictures(self.target / "PhotoFix data", p)) for p in self.result.spare.values()]
        if want == self.VIEWS[4] and self.result: return [e for e in self.photos if e[0].name in set(self.result.album)]
        return self.photos
    def look_at(self, person): self.person = person; self.filter.set((person["who"]["name"] or "One person") if person else self.filter.get() if self.filter.get() in self.VIEWS else self.VIEWS[0]); self.at = 0; self.newest = False; self.show()

    def use(self):
        """Accept or undo: the photo in the new folder changes at once."""
        p = self.items()[self.at][0]; v = self.version.get()
        if p.name in self.result.spare:             # a double that was left out: save it too
            p = self.result.keep_double(p.name); p.version = v; self.result.choose(p, v) if v != "auto" else None
            self.where[p.name] = len(self.photos); self.photos.append(None); self.at = min(self.at, max(len(self.result.spare) - 1, 0))
        elif p.version != v: self.result.choose(p, v)
        self.photos[self.where[p.name]] = (p, *pictures(self.target / "PhotoFix data", p)); self.dirty = True; self.show()
    def finish_report(self):
        if self.result and self.dirty: write_report(self.result, self.result.title, self.target); self.dirty = False

    # ---- people: a face and a name, then a folder for everyone
    def people_window(self):
        tk, ttk = self.tk, self.ttk; top = self.crew = tk.Toplevel(self.root, bg=self.root["bg"]); top.title("Sort by person"); top.transient(self.root); head = ttk.Frame(top, padding=(18, 16, 18, 8)); head.pack(fill="x")
        ttk.Label(head, text="Sort by person", style="Head.TLabel").pack(anchor="w"); self.crew_text = tk.StringVar(value="Looking at the faces"); ttk.Label(head, textvariable=self.crew_text, style="Soft.TLabel", wraplength=720, justify="left").pack(anchor="w", pady=(2, 10))
        self.add_button = ttk.Button(head, text="Add a face and a name", command=self.add_face); self.add_button.pack(anchor="w")
        foot = ttk.Frame(top, padding=(18, 8, 18, 16)); foot.pack(side="bottom", fill="x"); self.kinds = {k: tk.BooleanVar(value=True) for k in ("corrected", "original")}
        for k in self.kinds: ttk.Checkbutton(foot, text=f"{k.capitalize()} photos", variable=self.kinds[k]).pack(side="left", padx=(0, 14))
        self.named_only = tk.BooleanVar(value=False); ttk.Checkbutton(foot, text="Only people with a name", variable=self.named_only).pack(side="left"); self.folder_button = ttk.Button(foot, text="Make the folders", command=self.make_folders); self.folder_button.pack(side="right")
        mid = ttk.Frame(top, padding=(18, 0, 6, 0)); mid.pack(fill="both", expand=True); high = int(np.clip(self.root.winfo_screenheight() - 420, 260, 470))
        area = self.area = tk.Canvas(mid, width=740, height=high, bg=self.root["bg"], highlightthickness=0); bar_ = ttk.Scrollbar(mid, command=area.yview); area.configure(yscrollcommand=bar_.set); bar_.pack(side="right", fill="y"); area.pack(side="left", fill="both", expand=True)
        self.cards = ttk.Frame(area); area.create_window(0, 0, window=self.cards, anchor="nw"); area.bind_all("<MouseWheel>", lambda e: area.winfo_exists() and area.yview_scroll((-1 if e.delta > 0 else 1) * (1 if sys.platform == "darwin" else 2), "units")); self.fill_people(); return top
    def fill_people(self):
        """One card per person. The faces are cut out in the background, so the window opens at once."""
        ttk, tk = self.ttk, self.tk; self.crowd_now = self.result.sorted_people(); [w.destroy() for w in self.cards.winfo_children()]; self.faces, self.name_boxes = {}, []; blank = self.ImageTk.PhotoImage(Image.new("RGB", (128, 128), "#dcd8d1"), master=self.root); self.faces["blank"] = blank; n = 0; pics = []
        for k, p in enumerate(self.crowd_now):
            n += p["name"] is None; c = ttk.Frame(self.cards, padding=(0, 0, 14, 14)); c.grid(row=k // 5, column=k % 5, sticky="n"); look = dict(photos={q for q, *_ in p["sure"]}, who=p)
            b = ttk.Button(c, image=blank, command=lambda look=look: self.see_person(look)); b.pack(); var = tk.StringVar(value=p["name"] or f"Person {n}"); e = ttk.Entry(c, textvariable=var, width=15, justify="center"); e.pack(pady=(4, 2)); self.name_boxes.append((e, var)); done = lambda ev=None, p=p, var=var, was=var.get(): self.rename(p, var.get(), was)
            e.bind("<Return>", done); e.bind("<FocusOut>", done); e.bind("<FocusIn>", lambda ev, e=e: e.select_range(0, "end")); m = len(p["sure"]); ttk.Label(c, text=f"{m:,} photo" + "s" * (m != 1) if m else "Not found yet", style="Soft.TLabel").pack()
            if p["maybe"]: ttk.Button(c, text=f"Check {len(p['maybe'])}", command=lambda k=k: self.check_person(k)).pack(pady=(4, 0))
            if p["cover"] is not None: pics.append((p["cover"], b))
        ask = sum(len(p["maybe"]) for p in self.crowd_now); named_ = sum(p["name"] is not None for p in self.crowd_now); self.crew_text.set(f"{len(self.crowd_now):,} people found, {named_:,} with a name. Write a name under a face, or add a picture of a face. Click a face to see the photos." + (f" {ask:,} photos are not certain: press Check to answer." if ask else "") if self.crowd_now else "No person was found in two or more photos. Add a picture of a face to search for someone.")
        self.folder_button.state(["!disabled" if self.crowd_now else "disabled"]); self.cards.update_idletasks(); self.area.configure(scrollregion=self.area.bbox("all") or (0, 0, 1, 1)); self.round = getattr(self, "round", 0) + 1; mine, got = self.round, queue.Queue(); result = self.result
        def cut():
            for i, b in pics:
                if mine != self.round: return
                try: got.put((b, result.face_picture(i)))
                except Exception: pass
        def put():
            while not got.empty():
                b, path = got.get()
                if mine != self.round or not b.winfo_exists(): return
                with Image.open(path) as im: self.faces[str(b)] = pic = self.ImageTk.PhotoImage(ImageOps.fit(im.convert("RGB"), (128, 128), centering=(.5, .4)), master=self.root); b.configure(image=pic)
            if self.crew.winfo_exists() and mine == self.round and (t.is_alive() or not got.empty()): self.root.after(80, put)
        t = threading.Thread(target=cut, daemon=True); t.start(); self.root.after(80, put)
    def see_person(self, look): self.crew.destroy(); self.look_at(look)
    def rename(self, p, name, was):
        if " ".join(name.split()) == " ".join(was.split()) or not self.crew.winfo_exists() or p not in self.crowd_now: return
        self.result.name_person(p, name); self.root.after_idle(lambda: self.crew.winfo_exists() and self.fill_people())
    def add_face(self, paths=None, name=None):
        from tkinter import filedialog, simpledialog
        paths = paths or filedialog.askopenfilenames(parent=self.crew, title="Choose one or more pictures of the same person", filetypes=[("Pictures", "*.jpg *.jpeg *.png *.heic *.JPG *.JPEG *.PNG *.HEIC"), ("All files", "*.*")])
        if not paths: return
        self.crew_text.set("Looking for the face in your picture"); self.crew.update_idletasks(); vectors, first = [], None
        for path in paths:
            try: found = faces_in(path, self.engine)
            except Exception: found = []
            if len(found) > 1: found = self.which_face(found)
            if found: vectors.append(found[0][0]); first = first or found[0][1]
        if not vectors: self.fill_people(); self.tell("No face was found", "Please choose a clear picture where the face looks at the camera and is not too small."); return
        name = name or simpledialog.askstring("Name", "Whose face is this?", parent=self.crew)
        if name and name.strip(): self.result.add_person(name, vectors)
        self.fill_people()
    def tell(self, title, text): from tkinter import messagebox; messagebox.showinfo(title, text, parent=self.crew)
    def which_face(self, found):
        """The picture shows several people: choose one."""
        tk, ttk = self.tk, self.ttk; top = self.asking = tk.Toplevel(self.crew, bg=self.root["bg"]); top.title("Which person?"); top.transient(self.crew); f = ttk.Frame(top, padding=18); f.pack(); ttk.Label(f, text="This picture shows several people. Click the right face.").grid(columnspan=6, sticky="w", pady=(0, 10)); chosen_, keep = [], []
        for k, x in enumerate(found[:18]): keep.append(self.ImageTk.PhotoImage(ImageOps.fit(x[1], (110, 110)), master=self.root)); ttk.Button(f, image=keep[-1], command=lambda x=x: (chosen_.append(x), top.destroy())).grid(row=1 + k // 6, column=k % 6, padx=3, pady=3)
        self.crew.wait_window(top); return chosen_
    def check_person(self, k):
        """Shows the doubtful photos one by one: is this really the same person?"""
        tk, ttk = self.tk, self.ttk; p = self.crowd_now[k]; todo = list(p["maybe"]); top = self.asking = tk.Toplevel(self.crew, bg=self.root["bg"]); top.title(p["name"]); top.transient(self.crew); f = ttk.Frame(top, padding=20); f.pack(); ttk.Label(f, text=f"Is this {p['name']}?", style="Head.TLabel").grid(columnspan=2, sticky="w", pady=(0, 10)); pics = []
        for n, i in enumerate((p["cover"], None)): ttk.Label(f, text=("Certain", "Not certain")[n], style="Soft.TLabel").grid(row=1, column=n, sticky="w"); w = ttk.Label(f); w.grid(row=2, column=n, padx=(0, 12), pady=(2, 8)); pics.append(w)
        note, held = tk.StringVar(), {}; ttk.Label(f, textvariable=note, style="Soft.TLabel").grid(row=3, columnspan=2, sticky="w")
        def picture(w, i):
            if i is None: return
            with Image.open(self.result.face_picture(i)) as im: held[w] = self.ImageTk.PhotoImage(ImageOps.fit(im.convert("RGB"), (240, 240), centering=(.5, .4)), master=self.root); w.configure(image=held[w])
        def step(yes=None):
            if yes is not None: self.result.answer(p, todo.pop(0)[0], yes)
            if not todo: top.destroy(); self.fill_people(); return
            note.set(f"{todo[0][0]}    {len(todo)} to check"); picture(pics[1], todo[0][1])
        row = ttk.Frame(f); row.grid(row=4, columnspan=2, sticky="e", pady=(14, 0)); self.no = ttk.Button(row, text="No", command=lambda: step(False)); self.no.pack(side="left", padx=(0, 8)); self.yes = ttk.Button(row, text="Yes", command=lambda: step(True)); self.yes.pack(side="left"); picture(pics[0], p["cover"]); step(); top.protocol("WM_DELETE_WINDOW", lambda: (top.destroy(), self.fill_people()))
    def not_this_person(self):
        """The photo in view was sorted to the wrong person."""
        who = self.person["who"]; name = self.items()[self.at][0].name
        if who["named"] is None: return
        self.result.answer(who, name, False); self.person["photos"].discard(name); self.show() if self.items() else self.look_at(None)
    def make_folders(self):
        people = [p for p in self.crowd_now if p["sure"] and (p["name"] or not self.named_only.get())]; kinds = [k for k, v in self.kinds.items() if v.get()]
        if not people or not kinds: self.tell("Nothing to do", "Choose corrected or original photos, and at least one person."); return
        self.crew.destroy(); self.look_at(None); self.background(lambda photos, tell: (self.result.person_folders(people, kinds, tell), f"People, with a folder for {len(people):,} " + ("person" if len(people) == 1 else "people"))[1], "Making the folders for each person")

    def export_window(self):
        tk, ttk = self.tk, self.ttk; top = tk.Toplevel(self.root, bg=self.root["bg"]); top.title("Copies for print and phone"); top.transient(self.root); f = ttk.Frame(top, padding=20); f.pack(); n = len(self.items())
        ttk.Label(f, text=f"Makes copies of the {n:,} photos you are looking at now.\nFaces are never cut off.", justify="left").pack(anchor="w", pady=(0, 10)); on = {k: tk.BooleanVar(value=False) for k in EXPORTS}
        for k, (_, _, text) in EXPORTS.items(): ttk.Checkbutton(f, text=text, variable=on[k]).pack(anchor="w", pady=2)
        self.make = lambda: (top.destroy(), self.export([k for k in EXPORTS if on[k].get()])); self.on = on
        ttk.Button(f, text="Make copies", command=lambda: self.make()).pack(anchor="e", pady=(14, 0)); return top
    def video_window(self):
        tk, ttk = self.tk, self.ttk; from tkinter import filedialog; top = tk.Toplevel(self.root, bg=self.root["bg"]); top.title("Slideshow"); top.transient(self.root); f = ttk.Frame(top, padding=20); f.pack(); n = len(self.items()); self.song = tk.StringVar(value="")
        ttk.Label(f, text=f"Makes a video of the {n:,} photos you are looking at now, about {max(round(n * 3.2 / 60), 1)} min long.\nFor the best photos, choose \"Best for album\" first.", justify="left").pack(anchor="w", pady=(0, 12))
        row = ttk.Frame(f); row.pack(anchor="w"); ttk.Button(row, text="Choose music", command=lambda: self.song.set(filedialog.askopenfilename(parent=top, title="Choose a song", filetypes=[("Music", "*.mp3 *.m4a *.wav *.aac *.flac"), ("All files", "*.*")]) or self.song.get())).pack(side="left"); name = ttk.Label(row, text="No music", style="Soft.TLabel"); name.pack(side="left", padx=10)
        self.song.trace_add("write", lambda *a: name.configure(text=Path(self.song.get()).name or "No music")); self.film = lambda: (top.destroy(), self.background(lambda photos, tell: (self.result.slideshow(photos, self.song.get() or None, tell), "Slideshow.mp4")[1], "Making the slideshow"))
        ttk.Button(f, text="Make slideshow", command=lambda: self.film()).pack(anchor="e", pady=(16, 0)); return top
    def export(self, kinds):
        if kinds: self.background(lambda photos, tell: ([self.result.export(photos, k, lambda i, n, a=a: tell(a * n + i, len(kinds) * n)) for a, k in enumerate(kinds)], ", ".join(EXPORTS[k][0] for k in kinds))[1], "Making copies")
    def background(self, job, title):
        """Runs a longer job on the photos in view while the window stays usable."""
        photos = [e[0] for e in self.items() if e[0].file]; self.busy, self.pause = True, threading.Event(); self.buttons(); self.stop.state(["disabled"]); self.left.set(title)
        def work():
            try: self.inbox.put(("copied", "In the new folder: " + job(photos, lambda i, n: self.inbox.put(("copy", (i, n)))) + "."))
            except UserMessage as e: self.inbox.put(("copied", str(e)))
            except Exception as e: self.inbox.put(("copied", f"Not finished: {type(e).__name__}: {e}"))
        threading.Thread(target=work, daemon=True).start(); self.root.after(100, self.listen)
    def build_view(self, f, font, size):
        """What shows while it works: percentage, time left, and each finished photo beside its original."""
        tk, ttk = self.tk, self.ttk; from PIL import ImageTk; self.ImageTk = ImageTk
        room = self.root.winfo_screenheight()       # smaller pictures on a small screen, so everything fits
        if room < 1000: self.PICTURE = (470, int(np.clip(room - 90 - 410 * (1.12 if sys.platform == "darwin" else 1), 200, 350)))
        ttk.Style(self.root).configure("Big.TLabel", font=(font, size + 22, "bold"))
        self.percent, self.left, self.doing, self.caption = (tk.StringVar() for _ in range(4)); self.photos, self.at, self.newest, self.where = [], -1, True, {}; self.dirty = False
        ttk.Label(f, textvariable=self.percent, style="Big.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(f, textvariable=self.left, style="Head.TLabel").grid(row=0, column=1, sticky="e")
        self.progress = ttk.Progressbar(f, maximum=100); self.progress.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 6))
        ttk.Label(f, textvariable=self.doing, style="Soft.TLabel", wraplength=940, justify="left").grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 16))
        self.panes = []
        for n, text in enumerate(("Before", "After")):
            ttk.Label(f, text=text, style="Head.TLabel").grid(row=3, column=n, sticky="w", padx=(0 if n == 0 else 12, 0))
            c = tk.Canvas(f, width=self.PICTURE[0], height=self.PICTURE[1], bg="#e9e7e2", highlightthickness=0); c.grid(row=4, column=n, padx=(0 if n == 0 else 12, 0), pady=(4, 8)); self.panes.append(c)
            c.bind("<Button-1>", lambda e, n=n: self.open_full(n))
        ttk.Label(f, textvariable=self.caption, wraplength=940, justify="left").grid(row=5, column=0, columnspan=2, sticky="w")
        tools = ttk.Frame(f); tools.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 0)); self.version = tk.StringVar(value="auto"); self.uses = {}
        for n, text in (("auto", "Corrected"), ("no_eyes", "Without face change"), ("original", "Original")):
            self.uses[n] = b = ttk.Radiobutton(tools, text=text, value=n, variable=self.version, command=self.use); b.pack(side="left", padx=(0, 14))
        self.filter = tk.StringVar(value=self.VIEWS[0]); self.person = None
        self.export_button = ttk.Button(tools, text="Copies for print and phone", command=self.export_window); self.export_button.pack(side="right", padx=(8, 0))
        self.video_button = ttk.Button(tools, text="Slideshow", command=self.video_window); self.video_button.pack(side="right", padx=(8, 0))
        self.people_button = ttk.Button(tools, text="Sort by person", command=self.people_window); self.people_button.pack(side="right", padx=(8, 0))
        self.pick = ttk.Combobox(tools, textvariable=self.filter, values=self.VIEWS, state="readonly", width=16); self.pick.pack(side="right"); self.pick.bind("<<ComboboxSelected>>", lambda e: self.look_at(None))
        row = ttk.Frame(f); row.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(14, 0)); self.details = tk.StringVar(value="\n")
        ttk.Label(f, text="Corrected in this photo", style="Head.TLabel").grid(row=8, column=0, sticky="w", pady=(14, 2)); ttk.Label(f, textvariable=self.details, wraplength=940, justify="left").grid(row=9, column=0, columnspan=2, sticky="w")
        make = lambda text, do, side, pad: (b := ttk.Button(row, text=text, command=do)).pack(side=side, padx=pad) or b
        self.back = make("Previous", lambda: self.turn(-1), "left", (0, 8)); self.next = make("Next", lambda: self.turn(1), "left", (0, 8)); self.latest = make("Newest", lambda: self.turn(0), "left", 0); self.wrong = make("Not this person", self.not_this_person, "left", (16, 0)); self.wrong.pack_forget()
        self.stop = make("Pause", self.pause_or_go, "right", (8, 0)); self.settings = make("Settings", self.show_settings, "right", (8, 0))
        self.open_report = make("Open report", lambda: (self.finish_report(), open_path(self.result.report)), "right", (8, 0)); self.open_out = make("Open new folder", lambda: open_path(self.target), "right", (8, 0))
        self.root.bind("<Left>", lambda e: self.view.winfo_ismapped() and self.turn(-1)); self.root.bind("<Right>", lambda e: self.view.winfo_ismapped() and self.turn(1))

    def add(self, entry):
        """A finished photo. At the end it replaces the early one; only a visible change brings it up again."""
        p = entry[0]; at = self.where.get(p.name)
        if at is None: self.where[p.name] = len(self.photos); self.photos.append(entry); return True
        self.photos[at] = entry
        if p.eyes: self.at, self.newest = at, False; self.show()
        return False
    def turn(self, by):
        last = len(self.items()) - 1
        if last < 0: return
        self.at = last if by == 0 else min(max(self.at + by, 0), last); self.newest = self.at == last; self.show()
    def picture(self, n, path):
        c = self.panes[n]; c.delete("all"); w, h = self.PICTURE
        if path is None: return
        with Image.open(path) as im: im = ImageOps.contain(im.convert("RGB"), (w, h))
        c.photo = self.ImageTk.PhotoImage(im, master=self.root); c.create_image(w // 2, h // 2, image=c.photo)
    def show(self):
        items = self.items(); self.at = min(self.at, len(items) - 1)
        if not items: self.picture(0, None); self.picture(1, None); self.caption.set("No photos in this view.\n"); self.details.set("\n"); self.buttons(); return
        self.at = max(self.at, 0); p, before, after = items[self.at]; self.picture(0, before); self.picture(1, after); extra = len(p.group) - 1
        said = {"corrected": "corrected", "already good": "already good, not changed", "eyes opened": "eyes opened", "eyes corrected": "eyes corrected", "face corrected": "face corrected", "original": "original, by your choice", "please check": "please check: " + ", ".join(LABEL[x].lower() for x in p.problems if x in (*WRONG, "blurred"))}[p.what]
        if not p.final and "eyes_closed" in p.problems: said = "closed eyes: opened at the end, when all photos are known"
        if self.result and p.name in self.result.spare: self.version.set(""); self.caption.set(f"{self.at + 1:,} of {len(items):,}    {Path(p.name).name}    (a double that was left out)\nChoose Corrected or Original below to save it too."); self.details.set("Not saved: a better photo of the same moment was chosen.\n"); self.buttons(); return
        text = "  •  ".join(p.details()); self.details.set(text + ("" if len(text) > 120 else "\n")); self.version.set(p.version); self.caption.set(f"{self.at + 1:,} of {len(items):,}    {p.file.name}    ({said}" + (f"; best of {extra + 1}, {extra} left out" if extra else "") + ")\nClick a picture to open it at full size.")
        self.buttons()
    def open_full(self, n):
        if self.items(): p = self.items()[self.at][0]; open_path(p.file if n and p.file else self.origin / p.name)
    def buttons(self):
        on = lambda b, yes: b.state(["!disabled" if yes else "disabled"]); items = self.items(); last = len(items) - 1; ready = self.result is not None and not self.busy; p = items[self.at][0] if 0 <= self.at <= last else None
        for n, b in self.uses.items(): on(b, ready and p is not None and n in p.sources)
        on(self.export_button, ready and p is not None and p.file is not None); on(self.people_button, ready and bool(self.result.crowd)); show_ = ready and self.person and self.person["who"]["named"] is not None and p is not None; self.wrong.configure(text=f"Not {self.person['who']['name']}") if show_ else None; self.wrong.pack(side="left", padx=(16, 0)) if show_ else self.wrong.pack_forget(); on(self.video_button, ready and p is not None and p.file is not None); self.pick.state(["!disabled" if ready else "disabled"])
        on(self.back, self.at > 0); on(self.next, self.at < last); on(self.latest, self.at < last); on(self.settings, not self.busy); on(self.open_report, self.result is not None and not self.busy); on(self.open_out, bool(self.photos))
        self.stop.configure(text="Carry on" if not self.busy and self.result is None else "Pause"); on(self.stop, self.busy and not self.pause.is_set() or not self.busy and self.result is None)
    def show_settings(self): self.finish_report(); self.view.grid_remove(); self.main.grid()

    def pick_source(self):
        from tkinter import filedialog
        got = filedialog.askdirectory(parent=self.root, title="Choose the folder with your photos")
        if got: self.source.set(str(Path(got))); self.out.set(str(new_folder_for(got))); self.text.set("Press Start when you are ready.")
    def pick_out(self):
        from tkinter import filedialog
        got = filedialog.askdirectory(parent=self.root, title="Choose an empty folder for the new photos")
        if got: self.out.set(str(Path(got)))
    def options(self) -> Options: return Options(**{n: v.get() for n, v in self.vars.items()}, strength=self.strength.get(), names=self.names.get())

    def pause_or_go(self):
        if not self.busy: self.begin(); return
        self.pause.set(); self.buttons(); self.left.set("Pausing after this photo")
    def begin(self):
        source, out = self.source.get().strip().strip('"'), self.out.get().strip().strip('"')
        if not source: self.text.set("Choose your photo folder first."); return
        self.origin, self.target = Path(source), Path(out or new_folder_for(source)); self.pause.clear(); self.busy, self.result, self.clock = True, None, Clock()
        self.photos, self.at, self.newest, self.where = [], -1, True, {}; self.picture(0, None); self.picture(1, None); self.caption.set(""); self.progress["value"] = 0
        self.filter.set(self.VIEWS[0]); self.person = None; self.dirty = False; self.percent.set("0%"); self.left.set("Getting ready"); self.doing.set("The first time can take a few minutes."); self.buttons(); self.main.grid_remove(); self.view.grid()
        threading.Thread(target=self.work, args=(source, self.target, self.options()), daemon=True).start(); self.root.after(100, self.listen)
    def work(self, source, out, options):
        def tell(stage, i, n, name):
            if self.pause.is_set(): raise Paused
            self.inbox.put(("step", (stage, i, n, *self.clock.step(stage, i, n))))
        try:
            self.engine = self.engine or Engine(); self.inbox.put(("done", run(source, out, engine=self.engine, progress=tell, options=options, on_saved=lambda *a: self.inbox.put(("saved", a)))))
        except UserMessage as e: self.inbox.put(("stop", str(e)))
        except Paused: self.inbox.put(("stop", "Paused. Your progress is saved. Press Carry on when you are ready."))
        except PermissionError as e: self.inbox.put(("stop", f"Your computer did not allow access to {e.filename}. Close any program that is using it. On a Mac, also check System Preferences, Security & Privacy, Files and Folders, and allow Terminal. Then press Carry on."))
        except Exception as e:
            import traceback; traceback.print_exc(); self.inbox.put(("stop", f"Something went wrong: {type(e).__name__}: {e}. Your progress is saved. Please send a picture of this message."))
    def listen(self):
        new = step = None
        while not self.inbox.empty():
            kind, what = self.inbox.get()
            if kind == "step": step = what
            elif kind == "saved": new = self.add(what) or new
            elif kind == "copy": i, n = what; self.progress["value"] = 100 * i / n; self.percent.set(f"{100 * i / n:.0f}%")
            elif kind == "copied": self.busy = False; self.progress["value"] = 100; self.percent.set("100%"); self.left.set("Ready"); self.doing.set(what); self.buttons()
            elif kind == "stop":
                self.busy = False; step = None; self.left.set("Paused" if self.pause.is_set() else "Stopped"); self.doing.set(what); self.buttons()
                if not self.pause.is_set():
                    if not self.photos: self.text.set(what); self.show_settings()
                    self.alert(what)
            else:
                r = self.result = what; self.busy = False; shown = self.photos[self.at][0].name if self.photos else None
                by = {e[0].name: e for e in self.photos}; self.photos = [by[p.name] for p in r.photos]       # doubles are gone now
                self.where = {e[0].name: i for i, e in enumerate(self.photos)}; self.at = self.where.get(shown, len(self.photos) - 1); self.show() if self.photos else None
                step = None; self.progress["value"] = 100; self.percent.set("100%"); self.left.set("Done"); check = sum(p.what == "please check" for p in r.photos)
                self.doing.set(f"{r.saved:,} photos saved. Doubles left out: {r.left_out:,}. Faces corrected: {len(r.opened):,}. Already good: {r.as_is:,}." + (f" Please check: {check:,}." if check else "") + (f" Files skipped: {len(r.skipped):,}." if r.skipped else "")); self.buttons()
        if step:
            stage, i, n, pct, left = step; self.progress["value"] = pct; self.percent.set(f"{pct:.0f}%")
            if not self.pause.is_set(): self.left.set(in_words(left).capitalize() or "Working out the time left")
            self.doing.set(f"{WORDS[stage]}: {i + 1:,} of {n:,}."+ (" Doubles are taken out and faces are finished at the end." if stage == "check" else ""))
        if new and (self.newest or self.at < 0): self.at = len(self.photos) - 1; self.show()
        elif new: self.show()
        if self.busy: self.root.after(100, self.listen)
    def alert(self, message):
        from tkinter import messagebox; messagebox.showwarning("PhotoFix could not continue", message, parent=self.root)
    def close(self): self.finish_report(); self.pause.set(); self.root.destroy()

def open_path(path):
    """Opens a file or folder the way a double-click would."""
    if os.name == "nt": os.startfile(path)
    elif sys.platform == "darwin": subprocess.run(["open", str(path)])
    else: webbrowser.open(Path(path).as_uri())

def main(args) -> int:
    import faulthandler; faulthandler.enable()      # a hard crash leaves its reason in the Terminal
    plain = "--no-window" in args; args = [a for a in args if a != "--no-window"]
    source = args[0] if args else PHOTO_FOLDER; out = args[1] if len(args) > 1 else OUTPUT_FOLDER
    if not plain: Window(source, out).root.mainloop(); return 0
    if not source: print("Add the photo folder after --no-window."); return 1
    try: r = run(source, out or new_folder_for(source))
    except UserMessage as e: print(f"\n{e}"); return 1
    except KeyboardInterrupt: print("\n\nPaused. Your progress is saved. Start again with the same folder to carry on."); return 1
    print(f"\nDone. {r.saved} photos saved, {r.left_out} doubles left out, {len(r.opened)} with faces corrected, {len(r.skipped)} skipped.\nReport: {r.report}"); return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
