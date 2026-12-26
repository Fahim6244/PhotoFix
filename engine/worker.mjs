import {loadPyodide} from './pyodide.mjs';
// Everything heavy happens here, away from the page: Python, OpenCV and the face points. Photos never leave the phone.
const base = new URL('./', self.location.href).href, version = self.location.search; let py, phone, busy;
const WHEELS = ['numpy.whl', 'opencv_python.whl', 'pillow.whl'], MATCH = 'match.onnx.gz';
const say = (type, x = {}, move = []) => postMessage({type, ...x}, move);
async function get(name) { const r = await fetch(base + name + (name.endsWith('.py') ? version : '')); if (!r.ok) throw Error('Could not load ' + name + ' (' + r.status + ')'); return new Uint8Array(await r.arrayBuffer()); }
async function start() {
  let n = 0; const step = () => say('loading', {part: ++n / 9});
  const {openMesh} = await import(base + 'mesh.mjs' + version), mesh = await openMesh(base); step();
  py = await loadPyodide({indexURL: base, stdout() {}, stderr() {}}); step();
  const site = py.runPython('import site; site.getsitepackages()[0]');
  for (const w of WHEELS) { py.unpackArchive((await get(w)).buffer, 'wheel', {extractDir: site}); step(); }
  py.FS.mkdirTree('/app/models');
  for (const [from, to] of [['photofix.py', 'photofix.py'], ['phone.py', 'phone.py'], ['match.py', 'match.py'], [MATCH, 'match.onnx.gz'], ['middle.bin', 'middle.bin'], ['srgb.icc', 'srgb.icc'], ['yunet.onnx', 'models/face_detection_yunet_2023mar.onnx']]) py.FS.writeFile('/app/' + to, await get(from));
  step();
  self.ask = a => { const b = a.getBuffer('u8clamped'); try { const [h, w] = b.shape, p = mesh(b.data, w, h); return p ? py.toPy(p) : /* becomes None; null would not */ undefined; } finally { b.release(); } };
  phone = py.runPython(`
import sys; sys.path.insert(0, '/app')
import js, phone
pf, engine = phone.prepare(lambda a: (lambda p: None if p is None else __import__('numpy').asarray(p))(js.ask(a)))
phone`); step();
  say('ready', {heap: py._module.HEAPU8.length});
}
async function work({files, options}) {
  const FS = py.FS; FS.mkdirTree('/in/photos'); FS.mount(FS.filesystems.WORKERFS, {files}, '/in/photos');
  try {
    const own = new Map(files.map(f => ['/in/photos/' + f.name, f]));
    self.tell = (stage, i, n) => say('step', {stage, i, n});
    self.show = (info, a, b, path, final) => {
      const bytes = p => { const v = p instanceof Uint8Array ? p : p.toJs(); return new Blob([v], {type: 'image/jpeg'}); };
      const x = {info: JSON.parse(info), before: bytes(a), after: bytes(b)}; if (final) x.photo = own.get(path) || new Blob([FS.readFile(path)], {type: 'image/jpeg'}); say('photo', x);
    };
    py.globals.set('opts', JSON.stringify(options));
    const r = py.runPython(`
import json, js
from pyodide.ffi import to_js
phone.correct(pf, engine, '/in/photos', '/out', json.loads(opts), lambda s, i, n, name: js.tell(s, i, n), lambda info, a, b, p, final: js.show(info, to_js(a), to_js(b), p, final))`);
    say('done', {result: JSON.parse(r), heap: py._module.HEAPU8.length});
  } finally { py.runPython("import os, gc\nfor r, d, f in os.walk('/out', topdown=False):\n    for x in f: os.unlink(r + '/' + x)\n    for x in d: p = r + '/' + x; os.unlink(p) if os.path.islink(p) else os.rmdir(p)\ngc.collect()"); FS.unmount('/in/photos'); }
}
onmessage = async e => {
  try { if (e.data.type === 'start') await (busy = start()); else { await busy; await work(e.data); } }
  catch (x) { const m = String(x && x.message || x).trim().split('\n').pop(); say('problem', {text: m, more: String(x && x.stack || x).slice(-1500)}); }
};
