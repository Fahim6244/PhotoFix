// Runs Google's face mesh directly, one picture in, 478 points out, without waiting. Used inside worker.mjs.
export async function openMesh(base) {
  const file = await fetch(base + 'face_mesh_solution_packed_assets.data'); if (!file.ok) throw Error('Could not load the face model (' + file.status + ')'); const models = await file.arrayBuffer();
  self.createMediapipeSolutionsWasm = {locateFile: f => base + f}; self.createMediapipeSolutionsPackedAssets = {locateFile: f => base + f, print() {}, printErr() {}, getPreloadedPackage: () => models};
  await import(base + 'face_mesh_assets.mjs'); await import(base + 'face_mesh_wasm.mjs');
  const M = await self.createMediapipeSolutionsWasm(self.createMediapipeSolutionsPackedAssets); const canvas = new OffscreenCanvas(1, 1); M.canvas = canvas;
  const ctx = M.GL.createContext(canvas, {antialias: false, alpha: false, majorVersion: 2}); M.GL.makeContextCurrent(ctx); const gl = canvas.getContext('webgl2');
  const sol = new M.SolutionWasm(); sol.loadGraph(await (await fetch(base + 'face_mesh.binarypb')).arrayBuffer());
  const want = new M.StringList(); want.push_back('multi_face_landmarks'); let got = null;
  sol.attachMultiListener(want, M.PacketListener.implement({onResults(r) { const list = r.get(0); if (!list) return; if (list.size() > 0) { let b = list.get(0); if (typeof b === 'string') b = Uint8Array.from(b, c => c.charCodeAt(0)); got = b.slice(); } list.delete(); }}));
  const set = new M.GraphOptionChangeRequestList(), add = (calculatorType, calculatorName, fieldName, v) => set.push_back({calculatorType, calculatorName, fieldName, calculatorIndex: 0, valueNumber: typeof v === 'number' ? v : 0, valueBoolean: v === true, valueString: ''});
  add('InferenceCalculator', '', 'use_cpu_inference', true); add('ConstantSidePacketCalculator', 'ConstantSidePacketCalculatorNumFaces', 'int_value', 1); add('ConstantSidePacketCalculator', 'ConstantSidePacketCalculatorRefineLandmarks', 'bool_value', true);
  add('TensorsToDetectionsCalculator', 'facelandmarkfrontgpu__facedetectionshortrangegpu__facedetectionshortrangecommon__TensorsToDetectionsCalculator', 'min_score_thresh', .3); sol.changeOptions(set); set.delete();
  const tex = M.createTexture(); let t = 1e6;
  return (rgba, w, h) => {
    got = null; sol.reset(); canvas.width = w; canvas.height = h; gl.activeTexture(gl.TEXTURE0); sol.bindTexture2d ? sol.bindTexture2d(tex) : M.bindTexture2d(tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, new ImageData(new Uint8ClampedArray(rgba), w, h)); M.bindTexture2d(0);
    const f = new M.PacketDataList(); t += 33333; f.pushTexture2d({glName: tex, width: w, height: h, stream: 'input_frames_gpu', timestamp: t}); sol.send(f); f.delete();
    if (!got) return null;
    const v = new DataView(got.buffer, got.byteOffset, got.byteLength), out = new Float32Array(478 * 3); let i = 0, n = 0;       // unpack the points
    while (i < got.length && n < 478) { i++; let len = 0, s = 0, b; do { b = got[i++]; len |= (b & 127) << s; s += 7; } while (b & 128); const end = i + len; while (i < end) { const k = got[i++]; if (k === 13) out[n*3] = v.getFloat32(i, true); else if (k === 21) out[n*3 + 1] = v.getFloat32(i, true); else if (k === 29) out[n*3 + 2] = v.getFloat32(i, true); i += 4; } n++; }
    return n === 478 ? out : null;
  };
}
