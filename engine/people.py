"""Who is who: finds every photo of a person from one picture of their face, and groups everybody else.
Used by the Mac and Windows app and by the website. Everything stays on the device."""
import re
import numpy as np

unit = lambda v: np.asarray(v, np.float32) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
SMALL = 60          # pixels; below this a face says less about who it is
DOUBT = .11         # this much below "sure" a match is asked about instead of used

def crowd_of(name, faces, blurred_below=0.):
    """One record for every face in a photo."""
    return [dict(photo=name, v=np.asarray(f.identity, np.float32), w=float(f.box[2]), yaw=float(f.yaw), open=bool(f.open > .5) if np.isfinite(f.open) else True, clear=bool(f.sharpness > blurred_below), box=[float(x) for x in f.box]) for f in faces]

def weak(c):
    """How careful to be with this face: small, blurred and turned faces look more alike."""
    return .05 * (c["w"] < SMALL) + .04 * (abs(c["yaw"]) > 40) + .04 * (not c["clear"])

def sort_people(crowd, named, same, gap=.08, least=2):
    """named: [dict(name, faces=[identity, ...], yes=[photo, ...], no=[photo, ...])]. Returns one dict per person:
    name (None for people without a name), sure and maybe (lists of (photo, face, score), best first), cover (a face), named (its place in the list, or None)."""
    if not crowd: return [dict(name=n["name"], sure=[], maybe=[], cover=None, named=k) for k, n in enumerate(named)]
    V = unit(np.stack([c["v"] for c in crowd])); N = len(crowd); care = np.array([weak(c) for c in crowd]); photo = np.array([c["photo"] for c in crowd]); P = len(named); S = np.full((P + 1, N), -1., np.float32)
    for k, n in enumerate(named):
        if not len(n["faces"]): continue
        R = unit(np.stack([np.asarray(f, np.float32) for f in n["faces"]])); s = (R @ V.T).max(0)
        for _ in range(3):              # what is certainly this person helps to recognize the harder photos
            core = s - care >= same + .06; core |= np.isin(photo, n.get("yes", ())) & (s >= same - DOUBT); core &= ~np.isin(photo, n.get("no", ()))
            if core.sum() < 2: break
            middle = unit((V[core] * np.clip(s[core], .3, 1)[:, None]).sum(0) + R.sum(0)); s = np.maximum((R @ V.T).max(0), V @ middle - .09)
        S[k] = s - care
        S[k][np.isin(photo, n.get("no", ()))] = -1
    best = S[:P].argmax(0) if P else np.zeros(N, int); top = S[best, np.arange(N)] if P else np.full(N, -1.); second = np.sort(S, 0)[-2] if P else top; out = [dict(name=n["name"], sure=[], maybe=[], cover=None, named=k) for k, n in enumerate(named)]; used = np.zeros(N, bool)
    for k, n in enumerate(named):
        yes = set(n.get("yes", ())); seen = {}
        for i in np.argsort(-np.where(best == k, S[k], S[k] - 1)):          # one person is in a photo only once: their best face counts
            q = crowd[i]["photo"]; mine = best[i] == k
            if q in seen or not (mine or q in yes) or S[k, i] < same - DOUBT: continue
            sure = q in yes or (S[k, i] >= same and S[k, i] - second[i] >= gap); seen[q] = i; used[i] = True; out[k]["sure" if sure else "maybe"].append((q, int(i), float(S[k, i])))
    # everybody else: clear faces first, small and turned ones join afterwards
    size = np.array([c["w"] for c in crowd]); easy = np.array([c["w"] >= SMALL and abs(c["yaw"]) <= 40 and c["clear"] for c in crowd]); groups = []; middles = np.zeros((0, V.shape[1]), np.float32)
    for i in np.lexsort((-size, ~easy)):
        if used[i]: continue
        near = middles @ V[i] if len(groups) else np.zeros(0); j = int(near.argmax()) if len(near) else -1; taken = j >= 0 and any(crowd[m]["photo"] == crowd[i]["photo"] for m in groups[j])
        if j >= 0 and near[j] - care[i] >= same and not taken: groups[j].append(i); middles[j] = unit(V[groups[j]].sum(0))
        elif easy[i]: groups.append([i]); middles = np.vstack([middles, V[i][None]])
    joined = True
    while joined and len(groups) > 1:               # one person split in two, for example with and without glasses
        M = middles @ middles.T; np.fill_diagonal(M, -1); joined = False
        for flat in np.argsort(-M, None)[:400]:
            a, b = divmod(int(flat), len(groups))
            if M[a, b] < same + .1: break
            if not {crowd[i]["photo"] for i in groups[a]} & {crowd[i]["photo"] for i in groups[b]}: groups[a] += groups[b]; middles[a] = unit(V[groups[a]].sum(0)); del groups[b]; middles = np.delete(middles, b, 0); joined = True; break
    for g, m in sorted(zip(groups, middles), key=lambda x: -len(x[0])):
        if len(g) >= least: out.append(dict(name=None, sure=sorted(((crowd[i]["photo"], int(i), float(V[i] @ m)) for i in g), key=lambda x: -x[2]), maybe=[], cover=None, named=None))
    for p in out:
        if p["sure"]: p["cover"] = max(p["sure"], key=lambda x: min(size[x[1]], 400) * (1 - abs(crowd[x[1]]["yaw"]) / 90) * (1 if crowd[x[1]]["open"] else .4) * (1 if crowd[x[1]]["clear"] else .5))[1]
    return out

def samples(person, crowd, most=8):
    """A few good, different faces of a person: enough to recognize them again after giving them a name."""
    idx = [i for _, i, _ in sorted(person["sure"], key=lambda x: weak(crowd[x[1]]) * 4 - x[2])]; out = []
    for i in idx:
        v = unit(crowd[i]["v"])
        if len(out) < 2 or max(float(v @ o) for o in out) < .9: out.append(v)
        if len(out) >= most: break
    return out

def folder_name(name, used=()):
    """A name that works as a folder on every computer and phone."""
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", name); s = re.sub(r"\s+", " ", s).strip(" .")[:80].strip(" .") or "Person"
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", s): s += " photos"
    have = {u.lower() for u in used}; n, k = s, 2
    while n.lower() in have: n = f"{s} ({k})"; k += 1
    return n
