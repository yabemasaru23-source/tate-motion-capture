import {
  CONNECTIONS, DEMO_DURATION, demoPose, computeAngles, hipCenter, assignPeople,
  buildReference, parseReference, buildCSV,
} from './core.js';
import { buildBVH } from './bvh.js';

const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const COLORS = { body: '#22d3ee', hip: '#d4af37', right: '#c93838' };

const $ = id => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), stage = $('stage');
const ctx = overlay.getContext('2d');
const view3d = $('view3d'), ctx3 = view3d.getContext('2d');
const probe = document.createElement('canvas');
const probeCtx = probe.getContext('2d', { willReadFrequently: true });

const state = {
  source: null,          // 'file' | 'camera' | 'demo' | 'json'
  landmarker: null,
  loading: null,
  stamp: 0,              // MediaPipeに渡す時刻（必ず増える値）
  frames: [],            // [{ t, people }]
  live: null,            // いま画面に出ている姿勢
  lastHips: [null, null],
  history: [],           // 直近1秒の軌跡用
  recording: false,
  scanning: false,
  recordStart: 0,
  lastVideoTime: -1,
  dirty: false,
  clock: 0,              // デモとJSON再生の時刻
  playing: false,
  meta: { width: 1280, height: 720 },
  marker: null,          // 切っ先の色 {h, s, v}
  lastTips: [null, null],
  picking: false,
  yaw: 0.6,
  pitch: 0.15,
};

const fps = () => Math.min(60, Math.max(5, Number($('fps').value) || 30));
const person = () => Number($('person').value);
const numPeople = () => Number($('numPeople').value);
const hasVideo = () => state.source === 'file' || state.source === 'camera';
const size = () => hasVideo() && video.videoWidth
  ? { width: video.videoWidth, height: video.videoHeight }
  : state.meta;

let toastTimer;
function toast(message, isError = false) {
  const el = $('toast');
  el.textContent = message;
  el.className = isError ? 'error' : '';
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 9000 : 5000);
}

// ---------- 骨格AI ----------
function loadModel() {
  if (state.landmarker) return Promise.resolve(true);
  state.loading ??= (async () => {
    $('status').textContent = 'AIを読み込み中…';
    try {
      const { FilesetResolver, PoseLandmarker } = await import(`${CDN}/vision_bundle.mjs`);
      const vision = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
      const options = delegate => ({
        baseOptions: { modelAssetPath: MODEL, delegate },
        runningMode: 'VIDEO',
        numPoses: numPeople(),
      });
      try {
        state.landmarker = await PoseLandmarker.createFromOptions(vision, options('GPU'));
      } catch {
        state.landmarker = await PoseLandmarker.createFromOptions(vision, options('CPU'));
      }
      $('status').textContent = 'AI準備完了';
      return true;
    } catch (err) {
      console.error(err);
      state.loading = null;
      $('status').textContent = 'AIを読み込めませんでした';
      toast('骨格AIを読み込めませんでした。インターネット接続を確認してください。', true);
      return false;
    }
  })();
  return state.loading;
}

// いまの映像1コマを解析して、人ごとの姿勢を返す
function detect(stepMs) {
  state.stamp = Math.max(state.stamp + stepMs, performance.now());
  const result = state.landmarker.detectForVideo(video, state.stamp);
  const found = result.landmarks.map((lm, i) => ({ lm, wl: result.worldLandmarks[i], tip: null }));
  const people = assignPeople(found, state.lastHips, numPeople());
  people.forEach((p, i) => { if (p) state.lastHips[i] = hipCenter(p.lm); });
  if (state.marker) trackTip(people);
  return people;
}

// ---------- 切っ先（色つきテープ）の追跡 ----------
function rgbToHsv(r, g, b) {
  const max = Math.max(r, g, b), d = max - Math.min(r, g, b);
  let h = 0;
  if (d) {
    if (max === r) h = ((g - b) / d + 6) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
  }
  return { h: h * 60, s: max ? d / max : 0, v: max / 255 };
}

function grabFrame() {
  probe.width = 480;
  probe.height = Math.max(1, Math.round(480 * video.videoHeight / video.videoWidth));
  probeCtx.drawImage(video, 0, 0, probe.width, probe.height);
  return probeCtx.getImageData(0, 0, probe.width, probe.height);
}

function colorBlobs(image) {
  const { width: w, height: h, data } = image;
  const m = state.marker;
  const match = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const c = rgbToHsv(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
    const dh = Math.min(Math.abs(c.h - m.h), 360 - Math.abs(c.h - m.h));
    if (dh < 14 && c.s > m.s * 0.6 && c.v > m.v * 0.5) match[i] = 1;
  }
  const blobs = [];
  for (let start = 0; start < w * h; start++) {
    if (!match[start]) continue;
    let n = 0, sx = 0, sy = 0;
    const stack = [start];
    match[start] = 0;
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = (i / w) | 0;
      n++; sx += x; sy += y;
      for (const j of [x > 0 && i - 1, x < w - 1 && i + 1, y > 0 && i - w, y < h - 1 && i + w]) {
        if (j !== false && match[j]) { match[j] = 0; stack.push(j); }
      }
    }
    if (n >= 4) blobs.push({ x: sx / n / w, y: sy / n / h, n });
  }
  return blobs;
}

function trackTip(people) {
  const blobs = colorBlobs(grabFrame());
  people.forEach((p, i) => {
    if (!p) return;
    const last = state.lastTips[i];
    const hand = p.lm[16];
    // 直前の位置の近くを優先し、なければ手に近い大きな塊を選ぶ
    let best = null, bestScore = Infinity;
    for (const b of blobs) {
      const jump = last ? Math.hypot(b.x - last.x, b.y - last.y) : 0;
      const reach = Math.hypot(b.x - hand.x, b.y - hand.y);
      if (reach > 0.7) continue;
      const score = (last && jump < 0.3 ? jump : 0.3 + reach) - Math.min(b.n, 200) / 2000;
      if (score < bestScore) { bestScore = score; best = b; }
    }
    if (best) {
      p.tip = { x: best.x, y: best.y };
      state.lastTips[i] = p.tip;
      blobs.splice(blobs.indexOf(best), 1);
    }
  });
}

// ---------- 記録 ----------
function frameIndex(t) {
  let lo = 0, hi = state.frames.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (state.frames[m].t < t) lo = m + 1; else hi = m;
  }
  return lo;
}

// 同じ時刻のコマは上書きして、二重に増えないようにする
function store(t, people) {
  const q = Math.round(t * fps()) / fps();
  const i = frameIndex(q - 1e-6);
  const same = state.frames[i] && Math.abs(state.frames[i].t - q) < 1e-5;
  state.frames.splice(i, same ? 1 : 0, { t: q, people });
  $('frameCount').textContent = state.frames.length.toLocaleString();
}

function clearFrames() {
  state.frames = [];
  state.history = [];
  state.lastHips = [null, null];
  state.lastTips = [null, null];
  $('frameCount').textContent = '0';
}

// ---------- 画面表示 ----------
function show(t, people, addToHistory = true) {
  state.live = { t, people };
  if (addToHistory) {
    const last = state.history.at(-1);
    if (last && (t < last.t || t - last.t > 0.5)) state.history = [];
    if (!last || t !== last.t) state.history.push(state.live);
    while (state.history.length && t - state.history[0].t > 1) state.history.shift();
  }
  updateMeters();
  draw();
  draw3D();
}

function updateMeters() {
  const p = state.live?.people[person()];
  const { width, height } = size();
  const angles = p ? computeAngles(p.lm, width / height) : null;
  for (const dd of document.querySelectorAll('[data-angle]')) {
    const v = angles?.[dd.dataset.angle];
    dd.textContent = v == null ? '--' : dd.dataset.angle === 'hipHeightY' ? v.toFixed(3) : `${v}°`;
  }
  const prev = state.history.length > 1 ? state.history.at(-2) : null;
  const q = prev?.people[person()];
  for (const [id, i] of [['speedR', 16], ['speedL', 15]]) {
    const a = p?.wl?.[i], b = q?.wl?.[i];
    const dt = prev ? state.live.t - prev.t : 0;
    $(id).textContent = a && b && dt > 0
      ? `${(Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) / dt).toFixed(1)} m/秒`
      : '--';
  }
}

// 映像が実際に表示されている範囲（上下左右の黒帯を除く）
function contentRect() {
  const { width, height } = size();
  const scale = Math.min(overlay.width / width, overlay.height / height);
  const w = width * scale, h = height * scale;
  return { x: (overlay.width - w) / 2, y: (overlay.height - h) / 2, w, h };
}

function draw() {
  const rect = stage.getBoundingClientRect();
  if (overlay.width !== Math.round(rect.width) || overlay.height !== Math.round(rect.height)) {
    overlay.width = Math.round(rect.width);
    overlay.height = Math.round(rect.height);
  }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!state.live) return;

  const r = contentRect();
  const mirror = state.source === 'camera';
  const X = p => r.x + (mirror ? 1 - p.x : p.x) * r.w;
  const Y = p => r.y + p.y * r.h;
  const line = (points, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    points.forEach((p, i) => i ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)));
    ctx.stroke();
  };
  ctx.lineCap = ctx.lineJoin = 'round';

  state.live.people.forEach((p, n) => {
    if (!p) return;
    ctx.globalAlpha = n === person() ? 1 : 0.45;
    if ($('showTrails').checked) {
      for (const [i, color] of [[15, COLORS.body], [16, COLORS.right]]) {
        const trail = state.history.map(f => f.people[n]?.lm[i]).filter(Boolean);
        if (trail.length > 1) line(trail, color + '88', 2);
      }
    }
    const tips = state.history.map(f => f.people[n]?.tip).filter(Boolean);
    if (tips.length > 1) line(tips, '#ffffff', 3);
    if (p.tip) {
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(X(p.tip), Y(p.tip), 7, 0, Math.PI * 2);
      ctx.stroke();
    }
    for (const [a, b, kind] of CONNECTIONS) {
      if (p.lm[a] && p.lm[b]) line([p.lm[a], p.lm[b]], COLORS[kind], 3);
    }
    ctx.fillStyle = '#fff';
    for (const i of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      if (!p.lm[i]) continue;
      ctx.beginPath();
      ctx.arc(X(p.lm[i]), Y(p.lm[i]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
    if ($('showAngles').checked && n === person()) {
      const a = computeAngles(p.lm, size().width / size().height);
      ctx.font = 'bold 12px Consolas, monospace';
      for (const [i, value] of [[13, a.leftElbow], [14, a.rightElbow], [25, a.leftKnee], [26, a.rightKnee]]) {
        if (value == null || !p.lm[i]) continue;
        const text = `${value}°`, x = X(p.lm[i]) + 8, y = Y(p.lm[i]);
        ctx.fillStyle = 'rgba(0,0,0,.7)';
        ctx.fillRect(x - 3, y - 11, ctx.measureText(text).width + 6, 15);
        ctx.fillStyle = '#fff';
        ctx.fillText(text, x, y);
      }
    }
  });
  ctx.globalAlpha = 1;
}

function draw3D() {
  const w = view3d.width, h = view3d.height;
  ctx3.clearRect(0, 0, w, h);
  const cos = Math.cos(state.yaw), sin = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  const project = (x, y, z) => {
    const rx = x * cos - z * sin, rz = x * sin + z * cos;
    const ry = y * cp - rz * sp, depth = y * sp + rz * cp;
    const f = 4 / (4 + depth);
    return [w / 2 + rx * f * h * 0.42, h / 2 + ry * f * h * 0.42];
  };
  const seg = (a, b, color, width) => {
    ctx3.strokeStyle = color;
    ctx3.lineWidth = width;
    ctx3.beginPath();
    ctx3.moveTo(...project(...a));
    ctx3.lineTo(...project(...b));
    ctx3.stroke();
  };
  for (let i = -4; i <= 4; i++) {
    seg([i / 4, 0.9, -1], [i / 4, 0.9, 1], '#ffffff14', 1);
    seg([-1, 0.9, i / 4], [1, 0.9, i / 4], '#ffffff14', 1);
  }
  const p = state.live?.people[person()];
  if (!p?.wl) return;
  ctx3.lineCap = 'round';
  const at = i => [p.wl[i].x, p.wl[i].y, p.wl[i].z];
  for (const [a, b, kind] of CONNECTIONS) {
    if (p.wl[a] && p.wl[b]) seg(at(a), at(b), COLORS[kind], 4);
  }
}

// ---------- 読み込み ----------
function reset(source, name) {
  state.scanning = false;
  state.recording = false;
  state.playing = false;
  state.clock = 0;
  state.live = null;
  state.lastVideoTime = -1;
  video.srcObject?.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  video.pause();
  video.removeAttribute('src');
  video.load();
  video.classList.toggle('mirror', source === 'camera');
  clearFrames();
  state.source = source;
  state.meta = { width: 1280, height: 720 };
  $('sourceName').textContent = name;
  $('empty').hidden = source !== null;
  syncButtons();
  draw();
  draw3D();
}

async function loadFile(file) {
  if (!file.type.startsWith('video/')) return toast('動画ファイル（MP4やWebM）を選んでください。', true);
  reset('file', file.name);
  video.src = URL.createObjectURL(file);
  if (!await loadModel()) return;
  if (video.readyState < 2) await new Promise(res => video.addEventListener('loadeddata', res, { once: true }));
  // ブラウザで録画したWebMは長さが入っていないので、末尾まで飛ばして確定させる
  if (video.duration === Infinity) {
    await new Promise(res => {
      video.addEventListener('timeupdate', res, { once: true });
      video.currentTime = 1e10;
    });
    video.currentTime = 0;
  }
  video.playbackRate = Number($('speed').value);
  state.dirty = true;
  toast('読み込みました。「全編を解析」で最初から最後までコマごとに記録できます。');
}

async function startCamera() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
  } catch {
    return toast('カメラを使えませんでした。ブラウザのカメラ許可を確認してください。', true);
  }
  reset('camera', 'カメラ映像');
  video.srcObject = stream;
  await video.play();
  syncButtons();
  await loadModel();
}

function startDemo() {
  reset('demo', 'デモ：真っ向斬り（模擬の骨格）');
  state.playing = true;
  syncButtons();
}

async function loadJSON(file) {
  let parsed;
  try {
    parsed = parseReference(JSON.parse(await file.text()));
  } catch (err) {
    return toast(`お手本JSONを開けませんでした：${err.message}`, true);
  }
  reset('json', `お手本：${parsed.meta.kataName || file.name}`);
  state.meta = { width: parsed.meta.width, height: parsed.meta.height };
  state.frames = parsed.frames;
  $('frameCount').textContent = state.frames.length.toLocaleString();
  $('fps').value = parsed.meta.fps;
  $('person').value = '0';
  if (parsed.meta.kataName) $('kataName').value = parsed.meta.kataName;
  $('memo').value = parsed.meta.memo || '';
  seekTo(state.frames[0].t);
}

// ---------- 再生 ----------
const duration = () => {
  if (state.source === 'file') return video.duration || 0;
  if (state.source === 'demo') return DEMO_DURATION;
  if (state.source === 'json') return state.frames.at(-1)?.t || 0;
  return 0;
};

function seekTo(t) {
  t = Math.max(0, Math.min(duration(), t));
  if (state.source === 'file') {
    video.currentTime = t;
  } else if (state.source === 'demo') {
    state.clock = t;
    show(t, [demoPose(t)]);
  } else if (state.source === 'json') {
    state.clock = t;
    const f = state.frames[Math.min(state.frames.length - 1, frameIndex(t - 1e-6))];
    show(f.t, f.people);
  }
}

function togglePlay() {
  if (state.source === 'file') {
    video.paused ? video.play() : video.pause();
  } else if (state.source === 'demo' || state.source === 'json') {
    state.playing = !state.playing;
    syncButtons();
  }
}

function step(direction) {
  if (state.source === 'camera' || !state.source) return;
  state.playing = false;
  if (state.source === 'file') video.pause();
  const now = state.source === 'file' ? video.currentTime : state.clock;
  seekTo(now + direction / fps());
  syncButtons();
}

function syncButtons() {
  const playing = state.source === 'file' ? !video.paused : state.playing;
  const none = !state.source;
  $('playBtn').textContent = playing ? '❚❚ 一時停止' : '▶ 再生';
  for (const id of ['playBtn', 'backBtn', 'fwdBtn', 'seek']) $(id).disabled = none || state.source === 'camera' || state.scanning;
  $('recordBtn').disabled = none || state.source === 'json' || state.scanning;
  $('recordBtn').textContent = state.recording ? '記録停止' : '記録開始';
  $('scanBtn').disabled = !(state.source === 'file' || state.source === 'demo');
  $('scanBtn').textContent = state.scanning ? '解析を中止' : '全編を解析';
  $('markerBtn').disabled = !hasVideo() || state.scanning;
  $('rec').hidden = !state.recording;
}

function setRecording(on) {
  state.recording = on;
  if (on) state.recordStart = performance.now() - (state.frames.at(-1)?.t ?? 0) * 1000;
  syncButtons();
}

// ---------- 全編解析（1コマずつ止めて読むので、端末が遅くても抜けない） ----------
const seekVideo = t => new Promise(resolve => {
  if (Math.abs(video.currentTime - t) < 1e-4 && video.readyState >= 2) return resolve();
  video.addEventListener('seeked', resolve, { once: true });
  video.currentTime = t;
});

async function scan() {
  if (state.scanning) { state.scanning = false; return; }
  const source = state.source;
  if (source === 'demo') {
    clearFrames();
    for (let i = 0; i < DEMO_DURATION * fps(); i++) store(i / fps(), [demoPose(i / fps())]);
    return toast(`デモから ${state.frames.length} コマを記録しました。`);
  }
  if (!await loadModel()) return;
  if (!Number.isFinite(video.duration)) return toast('この動画は長さを読み取れないため、全編解析ができません。「記録開始」を押して再生してください。', true);

  setRecording(false);
  state.scanning = true;
  video.pause();
  clearFrames();
  syncButtons();
  const total = Math.max(1, Math.floor(video.duration * fps()));
  const bar = $('progress');
  bar.hidden = false;
  for (let i = 0; i < total && state.scanning && state.source === source; i++) {
    const t = i / fps();
    await seekVideo(t);
    if (!state.scanning || state.source !== source) break;
    const people = detect(1000 / fps());
    if (people.some(Boolean)) store(t, people);
    show(t, people);
    bar.value = (i + 1) / total;
    $('seek').value = t / video.duration;
    await new Promise(res => setTimeout(res));
  }
  const completed = state.scanning;
  state.scanning = false;
  bar.hidden = true;
  state.lastVideoTime = video.currentTime;
  syncButtons();
  if (state.source !== source) return;
  if (!state.frames.length) toast('人物を見つけられませんでした。全身が大きく映る動画で試してください。', true);
  else toast(`${completed ? '解析が終わりました' : '途中で止めました'}。${state.frames.length} コマを記録しました。`);
}

// ---------- 毎フレームの処理 ----------
let previous = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - previous) / 1000);
  previous = now;

  if (!state.scanning && hasVideo() && state.landmarker && video.readyState >= 2 && !video.seeking) {
    const t = state.source === 'camera' ? (now - state.recordStart) / 1000 : video.currentTime;
    if (state.dirty || video.currentTime !== state.lastVideoTime) {
      state.dirty = false;
      state.lastVideoTime = video.currentTime;
      const people = detect(1);
      if (state.recording && people.some(Boolean) && (state.source === 'camera' || !video.paused)) store(t, people);
      show(t, people);
    }
  } else if (state.playing && state.source === 'demo') {
    state.clock = (state.clock + dt * Number($('speed').value)) % DEMO_DURATION;
    const people = [demoPose(state.clock)];
    if (state.recording) store(state.clock, people);
    show(state.clock, people);
  } else if (state.playing && state.source === 'json') {
    const end = duration() || 1;
    seekTo((state.clock + dt * Number($('speed').value)) % end);
  }

  const total = duration();
  const current = state.source === 'file' ? video.currentTime : state.source === 'camera' ? 0 : state.clock;
  if (!state.scanning) $('seek').value = total ? current / total : 0;
  $('time').textContent = `${current.toFixed(2)} / ${total.toFixed(2)} 秒`;
  requestAnimationFrame(loop);
}

// ---------- 書き出し ----------
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const baseName = () => ($('kataName').value.trim() || 'tate-kata').replace(/[\\/:*?"<>|\s]+/g, '_');

function ready() {
  if (state.frames.some(f => f.people[person()])) return true;
  toast('先に「全編を解析」か「記録開始」で動きを記録してください。', true);
  return false;
}

const reference = () => JSON.stringify(buildReference(state.frames, person(), {
  kataName: $('kataName').value.trim() || '未設定の型',
  fps: fps(),
  format: $('format').value,
  memo: $('memo').value.trim(),
  ...size(),
}));

$('jsonBtn').onclick = () => { if (ready()) download(`${baseName()}_reference.json`, reference(), 'application/json'); };
$('copyBtn').onclick = async () => {
  if (!ready()) return;
  try {
    await navigator.clipboard.writeText(reference());
    toast('お手本JSONをコピーしました。');
  } catch {
    toast('コピーできませんでした。ダウンロードを使ってください。', true);
  }
};
$('csvBtn').onclick = () => {
  if (!ready()) return;
  const { width, height } = size();
  const csv = buildCSV(state.frames, width / height);
  // BOMを付けてExcelで文字化けしないようにする
  download(`${baseName()}_points.csv`, '﻿' + csv.points, 'text/csv');
  download(`${baseName()}_angles.csv`, '﻿' + csv.angles, 'text/csv');
};
$('bvhBtn').onclick = () => {
  if (!ready()) return;
  try {
    download(`${baseName()}.bvh`, buildBVH(state.frames, person(), { fps: fps(), ...size() }), 'text/plain');
  } catch (err) {
    toast(err.message, true);
  }
};

// ---------- 操作 ----------
$('fileInput').onchange = e => { if (e.target.files[0]) loadFile(e.target.files[0]); e.target.value = ''; };
$('jsonInput').onchange = e => { if (e.target.files[0]) loadJSON(e.target.files[0]); e.target.value = ''; };
$('cameraBtn').onclick = startCamera;
$('demoBtn').onclick = startDemo;
$('playBtn').onclick = togglePlay;
$('backBtn').onclick = () => step(-1);
$('fwdBtn').onclick = () => step(1);
$('seek').oninput = e => seekTo(Number(e.target.value) * duration());
$('speed').onchange = e => { video.playbackRate = Number(e.target.value); };
$('recordBtn').onclick = () => {
  setRecording(!state.recording);
  if (state.recording && state.source === 'file' && video.paused) video.play();
};
$('scanBtn').onclick = scan;
$('clearBtn').onclick = () => {
  if (state.scanning) return;
  if (state.source === 'json') reset(null, '未読み込み');
  else clearFrames();
};
$('numPeople').onchange = async () => {
  state.lastHips = [null, null];
  if (state.landmarker) await state.landmarker.setOptions({ numPoses: numPeople() });
  state.dirty = true;
};
for (const id of ['person', 'showAngles', 'showTrails']) {
  $(id).onchange = () => { updateMeters(); draw(); draw3D(); };
}

$('markerBtn').onclick = () => {
  state.picking = !state.picking;
  stage.classList.toggle('picking', state.picking);
  $('markerBtn').classList.toggle('active', state.picking);
  if (state.picking) {
    video.pause();
    toast('映像の中の、切っ先に巻いた色テープをクリックしてください。');
  }
};
$('markerOffBtn').onclick = () => {
  state.marker = null;
  state.lastTips = [null, null];
  $('swatch').hidden = $('markerOffBtn').hidden = true;
  state.dirty = true;
};
stage.onclick = e => {
  if (!state.picking || !video.videoWidth) return;
  const rect = stage.getBoundingClientRect(), r = contentRect();
  let x = (e.clientX - rect.left - r.x) / r.w;
  const y = (e.clientY - rect.top - r.y) / r.h;
  if (x < 0 || x > 1 || y < 0 || y > 1) return;
  if (state.source === 'camera') x = 1 - x;
  const image = grabFrame();
  const i = (Math.min(image.height - 1, Math.floor(y * image.height)) * image.width
    + Math.min(image.width - 1, Math.floor(x * image.width))) * 4;
  const [red, green, blue] = image.data.slice(i, i + 3);
  const color = rgbToHsv(red, green, blue);
  if (color.s < 0.35 || color.v < 0.25) return toast('白・黒・くすんだ色は追えません。蛍光色など鮮やかな色を選んでください。', true);
  state.marker = color;
  state.lastTips = [null, null];
  state.picking = false;
  stage.classList.remove('picking');
  $('markerBtn').classList.remove('active');
  $('swatch').style.background = `rgb(${red},${green},${blue})`;
  $('swatch').hidden = $('markerOffBtn').hidden = false;
  state.dirty = true;
  toast('この色を追いかけます。解析し直すと切っ先の軌跡が記録されます。');
};

for (const type of ['dragenter', 'dragover']) {
  stage.addEventListener(type, e => { e.preventDefault(); stage.classList.add('drop'); });
}
for (const type of ['dragleave', 'drop']) {
  stage.addEventListener(type, e => { e.preventDefault(); stage.classList.remove('drop'); });
}
stage.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (!file) return;
  file.name.endsWith('.json') ? loadJSON(file) : loadFile(file);
});

video.addEventListener('play', syncButtons);
video.addEventListener('pause', syncButtons);
video.addEventListener('ended', () => { if (state.recording) setRecording(false); });
video.addEventListener('seeked', () => { if (!state.scanning) { state.history = []; state.dirty = true; } });

let drag = null;
view3d.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY }; view3d.setPointerCapture(e.pointerId); };
view3d.onpointermove = e => {
  if (!drag) return;
  state.yaw += (e.clientX - drag.x) * 0.01;
  state.pitch = Math.max(-1.2, Math.min(1.2, state.pitch + (e.clientY - drag.y) * 0.01));
  drag = { x: e.clientX, y: e.clientY };
  draw3D();
};
view3d.onpointerup = view3d.onpointercancel = () => { drag = null; };
window.addEventListener('resize', draw);

syncButtons();
draw3D();
requestAnimationFrame(loop);
