import { SHIRT, FIT, buildGrid, bodyFrame, deformMesh, placeGarmentPixel, rigidFit, rigidMesh, rigidPoint, OneEuro } from './garment.js';
import { PALETTES, prepareArtwork, makePrintedTexture, checkerArt, wornTexture } from './texture.js';
import { createRenderer } from './gl.js';

const VISION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
const MODELS = {
  poseFull: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  poseLite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  segmenter: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite',
};
const params = new URLSearchParams(location.search);
const isIOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
const forceCPU = params.get('delegate') === 'cpu';

const $ = selector => document.querySelector(selector);
const stage = $('#stage'), view = $('#view'), overlay = $('#overlay'), video = $('#video');
const hud = $('#hud'), statusText = $('#status'), hint = $('#hint');
const startButton = $('#start'), stopButton = $('#stop'), fitModeButton = $('#fitMode');
const colourSelect = $('#colour'), artworkInput = $('#artwork'), clipInput = $('#clip'), restartButton = $('#restart');
const recordButton = $('#record'), clipLink = $('#clipLink');
const mirrorBox = $('#mirror'), occlusionBox = $('#occlusion'), lightBox = $('#light'), debugBox = $('#debug');

const state = { mode: 'new', mirror: true, debug: params.has('debug'), light: true, occlusion: true, running: false, stream: null, clipUrl: null };
const stats = { fps: 0, poseMs: 0, segMs: 0, drawMs: 0, latencyMs: null };
// Test hooks: overridePose(t) -> { landmarks: [[...33]], worldLandmarks?: [[...33]] }; overrideMask() -> { width, height, data }.
const api = window.liveTryOn = { state, fit: FIT, stats, overridePose: null, overrideMask: null, last: {} };

let renderer;
try {
  renderer = createRenderer(view, { preserve: params.has('preserve') });
} catch (error) {
  hint.textContent = 'This prototype needs WebGL2, which this browser does not provide.';
  throw error;
}
const grid = buildGrid();
renderer.setGrid(grid);
const positions = new Float32Array(grid.count * 2);
const shade = new Float32Array(grid.count);
const overlayContext = overlay.getContext('2d');

// ---------- shirt texture ----------
const shirtImage = new Image();
shirtImage.src = '../assets/shirt.png';
let colour = 'Charcoal';
let art = null;
let printRect = null;
for (const name of Object.keys(PALETTES)) colourSelect.add(new Option(name, name, name === colour, name === colour));
async function refreshShirt() {
  await shirtImage.decode();
  const { canvas, print } = makePrintedTexture(shirtImage, PALETTES[colour], art);
  printRect = print;
  renderer.setShirt('old', canvas);
  renderer.setShirt('new', wornTexture(canvas));
}
const shirtReady = refreshShirt().catch(error => setStatus('Could not load the shirt image: ' + error.message));
colourSelect.addEventListener('change', () => { colour = colourSelect.value; refreshShirt(); });
artworkInput.addEventListener('change', async () => {
  const file = artworkInput.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    art = prepareArtwork(image);
    await refreshShirt();
    setStatus('Print applied.');
  } catch {
    setStatus('Could not load that image.');
  } finally {
    URL.revokeObjectURL(url);
  }
});
$('#checker').addEventListener('click', () => { art = checkerArt(); artworkInput.value = ''; refreshShirt(); });
$('#noPrint').addEventListener('click', () => { art = null; artworkInput.value = ''; refreshShirt(); });

// ---------- MediaPipe tasks (all on-device) ----------
const tasks = { poseNew: null, poseOld: null, seg: null, delegates: {} };
let vision;
function fileset() {
  vision ??= (async () => {
    const module = await import(VISION + '/vision_bundle.mjs');
    return { module, files: await module.FilesetResolver.forVisionTasks(VISION + '/wasm') };
  })().catch(error => { vision = undefined; throw error; });
  return vision;
}
// First inference compiles GPU shaders (seconds on some devices); do it on a blank image while
// "Loading body tracking…" is showing instead of freezing the live preview.
const warmImage = Object.assign(document.createElement('canvas'), { width: 256, height: 256 });
function warmUp(run) {
  try { run(warmImage, performance.now()); } catch (error) { console.warn('warm-up', error); }
}
async function makePose(model, delegate) {
  const { module, files } = await fileset();
  try {
    const task = await module.PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: model, delegate }, runningMode: 'VIDEO', numPoses: 1,
    });
    warmUp((image, t) => task.detectForVideo(image, t));
    return { task, delegate };
  } catch (error) {
    if (delegate === 'GPU') return makePose(model, 'CPU');
    throw error;
  }
}
async function makeSegmenter(delegate) {
  const { module, files } = await fileset();
  try {
    const seg = await module.ImageSegmenter.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODELS.segmenter, delegate }, runningMode: 'VIDEO',
      outputCategoryMask: true, outputConfidenceMasks: false,
    });
    warmUp((image, t) => seg.segmentForVideo(image, t, () => {}));
    const labels = seg.getLabels().map(label => label.toLowerCase());
    const find = (word, fallback) => { const i = labels.findIndex(label => label.includes(word)); return i >= 0 ? i : fallback; };
    return { seg, delegate, hair: find('hair', 1), body: find('body', 2), face: find('face', 3) };
  } catch (error) {
    if (delegate === 'GPU') return makeSegmenter('CPU');
    throw error;
  }
}
let newTasksLoading, oldTaskLoading;
function loadNewTasks() {
  newTasksLoading ??= Promise.all([
    makePose(MODELS.poseFull, forceCPU ? 'CPU' : 'GPU').then(pose => { tasks.poseNew = pose; }),
    // iOS Safari: the multiclass segmenter has reported scrambled labels on the GPU delegate.
    makeSegmenter(forceCPU || isIOS ? 'CPU' : 'GPU').then(seg => { tasks.seg = seg; })
      .catch(error => { console.warn(error); setStatus('Arm occlusion is unavailable here; showing the fit without it.'); }),
  ]).catch(error => { newTasksLoading = undefined; throw error; });
  return newTasksLoading;
}
function loadOldTask() {
  oldTaskLoading ??= makePose(MODELS.poseLite, 'CPU').then(pose => { tasks.poseOld = pose; })
    .catch(error => { oldTaskLoading = undefined; throw error; });
  return oldTaskLoading;
}

// ---------- layout ----------
let stageSize = { w: 1, h: 1, dpr: 1 };
new ResizeObserver(() => {
  const rect = stage.getBoundingClientRect();
  const dpr = Math.min(2, devicePixelRatio || 1);
  stageSize = { w: rect.width, h: rect.height, dpr };
  renderer.resize(rect.width, rect.height, dpr);
  overlay.width = Math.round(rect.width * dpr);
  overlay.height = Math.round(rect.height * dpr);
}).observe(stage);
function fitStage() {
  if (video.videoWidth && video.videoHeight) stage.style.aspectRatio = video.videoWidth + ' / ' + video.videoHeight;
}
video.addEventListener('resize', fitStage);
video.addEventListener('loadedmetadata', fitStage);
function mapping() {
  const vw = video.videoWidth, vh = video.videoHeight, W = stageSize.w, H = stageSize.h;
  const scale = Math.max(W / vw, H / vh);
  const fullW = vw * scale, fullH = vh * scale;
  return { fullW, fullH, offX: (W - fullW) / 2, offY: (H - fullH) / 2, mirror: state.mirror, W, H };
}
const toScreen = (p, map) => [(map.mirror ? 1 - p.x : p.x) * map.fullW + map.offX, p.y * map.fullH + map.offY];
const toVideoUV = (p, map) => {
  const u = (p[0] - map.offX) / map.fullW;
  return [map.mirror ? 1 - u : u, (p[1] - map.offY) / map.fullH];
};

// ---------- tracking ----------
let filters = new Map();
function smooth(key, value, t, minCutoff = 1.0, beta = 0.015) {
  let filter = filters.get(key);
  if (!filter) filters.set(key, filter = new OneEuro(minCutoff, beta));
  return filter.filter(value, t);
}
function resetTracking() {
  filters = new Map();
  oldFit = null;
}
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const seg4 = (a, b) => [a[0], a[1], b[0], b[1]];
const NO_SEGMENT = [-1e4, -1e4, -1e4, -1e4];

function newFit(result, map, now) {
  const pts = result?.landmarks?.[0];
  const vis = i => pts?.[i]?.visibility ?? (pts?.[i] ? 1 : 0);
  if (!pts || vis(11) < 0.5 || vis(12) < 0.5) {
    filters = new Map();
    return null;
  }
  const t = now / 1000;
  const P = i => { const s = toScreen(pts[i], map); return [smooth(i + 'x', s[0], t), smooth(i + 'y', s[1], t)]; };
  const p11 = P(11), p12 = P(12);
  const leftIs11 = p11[0] <= p12[0];
  const [sl, sr] = leftIs11 ? [p11, p12] : [p12, p11];
  const idx = leftIs11 ? { e: [13, 14], w: [15, 16], f: [19, 20] } : { e: [14, 13], w: [16, 15], f: [20, 19] };
  const hips = vis(23) > 0.5 && vis(24) > 0.5 ? [P(23), P(24)] : null;
  const elbows = [0, 1].map(k => (vis(idx.e[k]) > 0.5 ? P(idx.e[k]) : null));
  let yaw = 0, turn = 0;
  const world = result.worldLandmarks?.[0];
  if (world?.[11] && world?.[12]) {
    // MediaPipe world z: smaller = closer to the camera. Positive yaw = screen-left side nearer.
    turn = Math.atan2(world[12].z - world[11].z, Math.max(1e-3, Math.abs(world[11].x - world[12].x)));
    if (!map.mirror) turn = -turn;
    turn = smooth('turn', clamp(turn, -0.75, 0.75), t, 0.8, 0.5);
    yaw = clamp(turn * 0.8, -FIT.maxYaw, FIT.maxYaw);
  }
  const frame = bodyFrame({ sl, sr, hips, elbows: { l: elbows[0], r: elbows[1] }, yaw, turn }, FIT);
  const span = frame.span;
  const shoulders = [sl, sr];
  const fore = [], foreOn = [], upper = [];
  for (const k of [0, 1]) {
    const elbow = elbows[k];
    upper.push(seg4(shoulders[k], elbow ?? [shoulders[k][0], shoulders[k][1] + 0.6 * span]));
    if (elbow && vis(idx.w[k]) > 0.5) {
      const wrist = P(idx.w[k]);
      const finger = vis(idx.f[k]) > 0.5 ? P(idx.f[k]) : null;
      const hand = finger
        ? [wrist[0] + (finger[0] - wrist[0]) * 1.3, wrist[1] + (finger[1] - wrist[1]) * 1.3]
        : [wrist[0] + (wrist[0] - elbow[0]) * 0.35, wrist[1] + (wrist[1] - elbow[1]) * 0.35];
      fore.push(seg4(elbow, hand));
      foreOn.push(1);
    } else {
      fore.push(NO_SEGMENT);
      foreOn.push(0);
    }
  }
  const collar = placeGarmentPixel(frame, ...SHIRT.collar);
  const head = vis(0) > 0.5 ? P(0) : [collar[0] - frame.uy[0] * 0.7 * span, collar[1] - frame.uy[1] * 0.7 * span];
  return {
    frame, collar,
    occluders: {
      fore, foreOn, foreR: [0.1 * span, 0.1 * span], upper, upperR: 0.17 * span,
      neck: seg4(collar, head), neckR: 0.2 * span,
    },
  };
}

let oldFit = null;
function updateOldFit(result, map) {
  const pts = result?.landmarks?.[0];
  if (!pts || [11, 12].some(i => (pts[i].visibility ?? 1) < 0.55)) {
    oldFit = null;
    return;
  }
  const a = toScreen(pts[11], map), b = toScreen(pts[12], map);
  const [sl, sr] = a[0] <= b[0] ? [a, b] : [b, a];
  const hips = [pts[23], pts[24]];
  const hipY = hips.every(p => (p.visibility ?? 1) > 0.55) ? (toScreen(hips[0], map)[1] + toScreen(hips[1], map)[1]) / 2 : null;
  const fit = rigidFit(sl, sr, hipY);
  if (oldFit) for (const key of Object.keys(fit)) fit[key] = oldFit[key] * 0.57 + fit[key] * 0.43;
  oldFit = fit;
}

let maskBuffer;
let maskReady = false;
function applyMask(width, height, categories, labels) {
  const n = width * height;
  if (!maskBuffer || maskBuffer.length !== n * 2) maskBuffer = new Uint8Array(n * 2);
  for (let i = 0; i < n; i++) {
    const c = categories[i];
    maskBuffer[i * 2] = c === labels.hair || c === labels.face ? 255 : 0;
    maskBuffer[i * 2 + 1] = c === labels.body ? 255 : 0;
  }
  renderer.uploadMask(width, height, maskBuffer);
  maskReady = true;
}
function runSegmentation() {
  const started = performance.now();
  if (api.overrideMask) {
    const m = api.overrideMask();
    applyMask(m.width, m.height, m.data, { hair: 1, body: 2, face: 3 });
  } else if (tasks.seg) {
    tasks.seg.seg.segmentForVideo(video, started, result => {
      const mask = result.categoryMask;
      if (mask) applyMask(mask.width, mask.height, mask.getAsUint8Array(), tasks.seg);
    });
  }
  return performance.now() - started;
}

// Print stretch: width/height of the print as drawn vs. flat (0 % = undistorted).
function printStretch(place) {
  if (!printRect) return null;
  const { x, y, w, h } = printRect;
  const tl = place(x, y), tr = place(x + w, y), bl = place(x, y + h), br = place(x + w, y + h);
  const ratio = (dist(tl, tr) + dist(bl, br)) / (dist(tl, bl) + dist(tr, br));
  return { stretch: ratio / (w / h) - 1, sides: dist(tl, bl) / dist(tr, br), quad: [tl, tr, br, bl] };
}

// ---------- frame loop ----------
let frameCount = 0, fpsWindowStart = performance.now(), fpsFrames = 0, lastOldDetect = -1, lastHud = 0, lastSegmentation = -1e9;
let lastShoulderPrompt = '';
let tasksReady = false;
function process(meta) {
  if (video.readyState < 2 || !video.videoWidth) return;
  const started = performance.now();
  const map = mapping();
  renderer.uploadVideo(video);

  const tracker = state.mode === 'new' ? tasks.poseNew : tasks.poseOld;
  let result = null;
  stats.poseMs = 0;
  if ((api.overridePose || tracker) && (state.mode === 'new' || started - lastOldDetect >= 48)) {
    const t = performance.now();
    result = api.overridePose ? api.overridePose(t) : tracker.task.detectForVideo(video, t);
    stats.poseMs = performance.now() - t;
    lastOldDetect = started;
  }
  stats.segMs = 0;
  // Segmentation is the heaviest model: cap it at ~10 per second; the mask is reused in between.
  if (state.mode === 'new' && state.occlusion && started - lastSegmentation >= 90) {
    lastSegmentation = started;
    stats.segMs = runSegmentation();
  }
  frameCount++;

  let scene = { map, shirt: null, occluders: null, debug: state.debug };
  let measure = null, fitInfo = null;
  if (state.mode === 'new') {
    fitInfo = result ? newFit(result, map, started) : api.last.fitInfo ?? null;
    if (result) api.last.fitInfo = fitInfo;
    if (fitInfo) {
      deformMesh(grid, fitInfo.frame, positions, shade);
      const torso = placeGarmentPixel(fitInfo.frame, 627, 620);
      scene.shirt = { which: 'new', positions, shade, light: state.light ? 0.4 : 0, opacity: 1, refUV: toVideoUV(torso, map) };
      if (state.occlusion) scene.occluders = { ...fitInfo.occluders, maskOn: maskReady };
      measure = printStretch((x, y) => placeGarmentPixel(fitInfo.frame, x, y));
    }
  } else {
    if (result) updateOldFit(result, map);
    if (oldFit) {
      rigidMesh(grid, oldFit, positions, shade);
      scene.shirt = { which: 'old', positions, shade, light: 0, opacity: 0.97, refUV: [0.5, 0.5] };
      measure = printStretch((x, y) => rigidPoint(oldFit, x / SHIRT.size, y / SHIRT.size));
    }
  }
  renderer.draw(scene);
  drawOverlay(fitInfo, measure);

  const tracking = Boolean((tracker && tasksReady) || api.overridePose);
  const prompt = tracking && !scene.shirt ? 'Keep both shoulders in view.' : '';
  if (prompt !== lastShoulderPrompt) { lastShoulderPrompt = prompt; setStatus(prompt); }

  const ended = performance.now();
  stats.drawMs = ended - started - stats.poseMs - stats.segMs;
  stats.latencyMs = meta?.captureTime ? ended - meta.captureTime : null;
  fpsFrames++;
  if (ended - fpsWindowStart >= 1000) {
    stats.fps = Math.round(fpsFrames * 1000 / (ended - fpsWindowStart));
    fpsFrames = 0;
    fpsWindowStart = ended;
  }
  api.last = { ...api.last, visible: Boolean(scene.shirt), measure, positions, collar: fitInfo?.collar ?? null,
    frame: fitInfo?.frame ?? null, oldFit, map, occluders: scene.occluders };
  if (state.debug && ended - lastHud > 250) { lastHud = ended; updateHud(measure, fitInfo); }
}

function drawOverlay(fitInfo, measure) {
  const g = overlayContext;
  g.setTransform(stageSize.dpr, 0, 0, stageSize.dpr, 0, 0);
  g.clearRect(0, 0, stageSize.w, stageSize.h);
  if (!state.debug) return;
  if (api.last.positions && (fitInfo || state.mode === 'old')) {
    g.strokeStyle = 'rgba(255,255,255,.28)';
    g.lineWidth = 1;
    const n = grid.n;
    g.beginPath();
    for (let j = 0; j <= n; j += 4) for (let i = 0; i <= n; i++) {
      const k = j * (n + 1) + i;
      i ? g.lineTo(positions[k * 2], positions[k * 2 + 1]) : g.moveTo(positions[k * 2], positions[k * 2 + 1]);
    }
    for (let i = 0; i <= n; i += 4) for (let j = 0; j <= n; j++) {
      const k = j * (n + 1) + i;
      j ? g.lineTo(positions[k * 2], positions[k * 2 + 1]) : g.moveTo(positions[k * 2], positions[k * 2 + 1]);
    }
    g.stroke();
  }
  if (measure) {
    g.strokeStyle = '#ffd23f';
    g.lineWidth = 2;
    g.beginPath();
    measure.quad.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
    g.closePath();
    g.stroke();
  }
  if (fitInfo) {
    const o = fitInfo.occluders;
    const capsule = (s, r, colour) => {
      if (s[0] < -1e3) return;
      g.strokeStyle = colour;
      g.lineWidth = r * 2;
      g.globalAlpha = 0.25;
      g.lineCap = 'round';
      g.beginPath(); g.moveTo(s[0], s[1]); g.lineTo(s[2], s[3]); g.stroke();
      g.globalAlpha = 1;
    };
    o.upper.forEach(s => capsule(s, o.upperR, '#ff5a5a'));
    capsule(o.neck, o.neckR, '#ff5a5a');
    o.fore.forEach((s, k) => o.foreOn[k] && capsule(s, o.foreR[k], '#5aff8c'));
    g.fillStyle = '#4fe0ff';
    g.beginPath(); g.arc(...fitInfo.collar, 5, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#ffffff';
    for (const p of [fitInfo.frame.sl, fitInfo.frame.sr]) { g.beginPath(); g.arc(...p, 4, 0, Math.PI * 2); g.fill(); }
  }
}

function updateHud(measure, fitInfo) {
  const f = fitInfo?.frame;
  const deg = r => (r * 180 / Math.PI).toFixed(0) + '°';
  const pct = v => (v >= 0 ? '+' : '') + (v * 100).toFixed(1) + ' %';
  hud.textContent = [
    `mode       ${state.mode === 'new' ? 'worn fit (new)' : "today's overlay"}`,
    `frame rate ${stats.fps} fps · pose ${stats.poseMs.toFixed(1)} ms · segmentation ${stats.segMs.toFixed(1)} ms (≤10/s) · draw ${stats.drawMs.toFixed(1)} ms`,
    `camera→screen ${stats.latencyMs === null ? 'n/a (needs a live camera in Chrome)' : stats.latencyMs.toFixed(0) + ' ms'}`,
    `models     pose ${(state.mode === 'new' ? tasks.poseNew : tasks.poseOld)?.delegate ?? 'loading'} · segmenter ${tasks.seg?.delegate ?? (state.mode === 'new' ? 'loading/off' : 'off')}${isIOS ? ' (iOS)' : ''}`,
    f ? `body       turn ${deg(f.turn)} · sleeves L ${deg(f.turnL)} R ${deg(f.turnR)} · shoulder span ${f.span.toFixed(0)} px` : 'body       no shoulders',
    measure ? `print      width/height vs flat ${pct(measure.stretch)} · expected from turn ${pct(Math.cos(f?.turn ?? 0) - 1)} · left/right height ${measure.sides.toFixed(2)}` : 'print      none (add a print or the checkerboard)',
  ].join('\n');
}

function schedule() {
  if (!state.running) return;
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(now => onFrame(now, null));
}
function onFrame(now, meta) {
  if (!state.running) return;
  try {
    process(meta);
  } catch (error) {
    console.error(error);
    setStatus('Tracking error: ' + error.message);
  }
  schedule();
}

// ---------- sources ----------
let lastStatus = '';
function setStatus(text) {
  if (text === lastStatus) return;
  lastStatus = text;
  statusText.textContent = text;
}
function setMirror(on) {
  state.mirror = on;
  mirrorBox.checked = on;
  video.classList.toggle('mirror', on);
  resetTracking();
}
function stopSource(message = '') {
  state.running = false;
  recorder?.state === 'recording' && recorder.stop();
  state.stream?.getTracks().forEach(track => track.stop());
  state.stream = null;
  video.pause();
  video.srcObject = null;
  if (state.clipUrl) {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(state.clipUrl);
    state.clipUrl = null;
  }
  resetTracking();
  maskReady = false;
  api.last = {};
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  stopButton.hidden = true;
  restartButton.hidden = true;
  startButton.hidden = false;
  hint.hidden = false;
  setStatus(message);
}
async function begin() {
  await video.play();
  fitStage();
  state.running = true;
  hint.hidden = true;
  startButton.hidden = true;
  stopButton.hidden = false;
  schedule();
  tasksReady = false;
  setStatus('Loading body tracking…');
  try {
    await shirtReady;
    await (state.mode === 'new' ? loadNewTasks() : loadOldTask());
    tasksReady = true;
    if (state.running) setStatus('');
  } catch {
    setStatus('Could not load body tracking. Check your internet connection.');
  }
}
async function startCamera() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setStatus('Live camera needs HTTPS (or localhost).');
    return;
  }
  stopSource();
  startButton.disabled = true;
  setStatus('Waiting for camera permission…');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    state.stream = stream;
    stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
      if (state.stream === stream) stopSource('The camera stopped. Start it again to continue.');
    }));
    video.srcObject = stream;
    setMirror(true);
    await begin();
  } catch (error) {
    stopSource(error.name === 'NotAllowedError' ? 'Camera access was blocked. Allow it for this site, then try again.'
      : error.name === 'NotFoundError' ? 'No camera was found.' : 'Could not start the camera. Close other apps using it and try again.');
  } finally {
    startButton.disabled = false;
  }
}
startButton.addEventListener('click', startCamera);
stopButton.addEventListener('click', () => stopSource('Camera off.'));
document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.stream) stopSource('The camera turned off while the page was hidden. Start it again to continue.');
});
window.addEventListener('pagehide', () => stopSource());

clipInput.addEventListener('change', async () => {
  const file = clipInput.files[0];
  if (!file) return;
  stopSource();
  state.clipUrl = URL.createObjectURL(file);
  video.src = state.clipUrl;
  video.loop = true;
  try {
    await begin();
    restartButton.hidden = false;
  } catch {
    stopSource('Could not play that clip.');
  }
});
restartButton.addEventListener('click', () => { video.currentTime = 0; resetTracking(); });

// ---------- compare, toggles ----------
function setMode(mode) {
  state.mode = mode;
  resetTracking();
  fitModeButton.setAttribute('aria-pressed', String(mode === 'old'));
  fitModeButton.textContent = mode === 'old' ? "Showing today's overlay" : "Compare with today's overlay";
  if (!state.running) return;
  tasksReady = false;
  lastShoulderPrompt = '';
  setStatus('Loading body tracking…');
  (mode === 'new' ? loadNewTasks() : loadOldTask()).then(() => { tasksReady = true; if (state.running) setStatus(''); })
    .catch(() => setStatus('Could not load body tracking. Check your internet connection.'));
}
fitModeButton.addEventListener('click', () => setMode(state.mode === 'new' ? 'old' : 'new'));
document.addEventListener('keydown', event => {
  if (event.key.toLowerCase() === 'c' && !event.target.closest('input, select, textarea')) setMode(state.mode === 'new' ? 'old' : 'new');
});
mirrorBox.addEventListener('change', () => setMirror(mirrorBox.checked));
occlusionBox.addEventListener('change', () => { state.occlusion = occlusionBox.checked; });
lightBox.addEventListener('change', () => { state.light = lightBox.checked; });
debugBox.checked = state.debug;
hud.hidden = !state.debug;
debugBox.addEventListener('change', () => { state.debug = debugBox.checked; hud.hidden = !state.debug; });

// ---------- record a test clip (stays on this device) ----------
let recorder;
recordButton.addEventListener('click', () => {
  if (recorder?.state === 'recording') {
    recorder.stop();
    return;
  }
  if (!state.stream || typeof MediaRecorder === 'undefined') {
    setStatus('Start the camera first. Recording needs MediaRecorder support.');
    return;
  }
  const type = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm']
    .find(t => MediaRecorder.isTypeSupported?.(t));
  const chunks = [];
  recorder = new MediaRecorder(state.stream, type ? { mimeType: type } : undefined);
  recorder.addEventListener('dataavailable', event => event.data.size && chunks.push(event.data));
  recorder.addEventListener('stop', () => {
    clearTimeout(recordTimer);
    clearInterval(recordTick);
    recordButton.textContent = 'Record 30 s test clip';
    if (!chunks.length) return;
    const blob = new Blob(chunks, { type: recorder.mimeType || type || 'video/webm' });
    if (clipLink.href) URL.revokeObjectURL(clipLink.href);
    clipLink.href = URL.createObjectURL(blob);
    clipLink.download = 'dischoart-test-clip.' + (blob.type.includes('mp4') ? 'mp4' : 'webm');
    clipLink.hidden = false;
    setStatus('Clip recorded. Save it, then replay it in both modes.');
  });
  recorder.start(1000);
  let left = 30;
  recordButton.textContent = `Recording… ${left} s (tap to stop)`;
  const recordTick = setInterval(() => { left--; recordButton.textContent = `Recording… ${left} s (tap to stop)`; }, 1000);
  const recordTimer = setTimeout(() => recorder.state === 'recording' && recorder.stop(), 30000);
  setStatus('Recording: stand still, tilt, turn, step closer, then cross each forearm over the print.');
});
