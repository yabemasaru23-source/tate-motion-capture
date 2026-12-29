// 画面に依存しない計算（角度・人物の対応付け・お手本JSON・CSV・デモ骨格）

export const CONNECTIONS = [
  [11, 12, 'body'], [11, 23, 'body'], [12, 24, 'body'],
  [23, 24, 'hip'], [23, 25, 'hip'], [25, 27, 'hip'], [24, 26, 'hip'], [26, 28, 'hip'],
  [27, 31, 'hip'], [28, 32, 'hip'],
  [12, 14, 'right'], [14, 16, 'right'],
  [11, 13, 'body'], [13, 15, 'body'],
  [0, 11, 'body'], [0, 12, 'body'],
];

// 軽量版で書き出す主要関節（頭＋左右の肩・肘・手首・腰・膝・足首）
export const LITE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

const round = (v, d = 1) => Math.round(v * 10 ** d) / 10 ** d;

// b を頂点とする角度。横長の映像でも歪まないよう縦横比を掛けて測る
export function angleAt(a, b, c, aspect) {
  if (!a || !b || !c) return null;
  const x1 = (a.x - b.x) * aspect, y1 = a.y - b.y;
  const x2 = (c.x - b.x) * aspect, y2 = c.y - b.y;
  const m = Math.hypot(x1, y1) * Math.hypot(x2, y2);
  if (!m) return null;
  const cos = Math.max(-1, Math.min(1, (x1 * x2 + y1 * y2) / m));
  return round(Math.acos(cos) * 180 / Math.PI);
}

export function computeAngles(lm, aspect = 16 / 9) {
  let hipTilt = null, hipHeightY = null;
  if (lm[23] && lm[24]) {
    // 水平からの傾き（-90〜90度）。向きに関係なく、画面の右側が下がると正
    const [l, r] = lm[23].x <= lm[24].x ? [lm[23], lm[24]] : [lm[24], lm[23]];
    hipTilt = round(Math.atan2(r.y - l.y, (r.x - l.x) * aspect) * 180 / Math.PI);
    hipHeightY = round((lm[23].y + lm[24].y) / 2, 3);
  }
  return {
    rightElbow: angleAt(lm[12], lm[14], lm[16], aspect),
    leftElbow: angleAt(lm[11], lm[13], lm[15], aspect),
    rightShoulder: angleAt(lm[24], lm[12], lm[14], aspect),
    leftShoulder: angleAt(lm[23], lm[11], lm[13], aspect),
    rightKnee: angleAt(lm[24], lm[26], lm[28], aspect),
    leftKnee: angleAt(lm[23], lm[25], lm[27], aspect),
    hipTilt,
    hipHeightY,
  };
}

export function hipCenter(lm) {
  if (!lm[23] || !lm[24]) return null;
  return { x: (lm[23].x + lm[24].x) / 2, y: (lm[23].y + lm[24].y) / 2 };
}

// 検出順は毎コマ入れ替わるので、直前の腰の位置が近い人を同じ人として扱う（最大2人）
export function assignPeople(detected, lastHips, count) {
  const slots = Array(count).fill(null);
  const used = new Set();
  const pairs = [];
  detected.forEach((p, i) => {
    const h = hipCenter(p.lm);
    lastHips.forEach((last, s) => {
      if (s < count && last && h) pairs.push({ i, s, d: Math.hypot(h.x - last.x, h.y - last.y) });
    });
  });
  pairs.sort((a, b) => a.d - b.d);
  for (const { i, s } of pairs) {
    if (!slots[s] && !used.has(i)) { slots[s] = detected[i]; used.add(i); }
  }
  // 新しく現れた人は、空いている枠に画面の左から順に入れる
  detected
    .map((p, i) => ({ p, i, x: hipCenter(p.lm)?.x ?? 0 }))
    .filter(o => !used.has(o.i))
    .sort((a, b) => a.x - b.x)
    .forEach(o => {
      const s = slots.indexOf(null);
      if (s >= 0) slots[s] = o.p;
    });
  return slots;
}

const trimPoint = (p, id) => ({ id, x: round(p.x, 4), y: round(p.y, 4), z: round(p.z || 0, 4) });

// frames: [{ t, people: [{ lm, wl, tip } | null] }]
export function buildReference(frames, person, meta) {
  const ids = meta.format === 'lite' ? LITE_INDICES : Array.from({ length: 33 }, (_, i) => i);
  const aspect = meta.width / meta.height;
  const out = [];
  for (const f of frames) {
    const p = f.people[person];
    if (!p) continue;
    const entry = {
      timestamp: round(f.t, 3),
      angles: computeAngles(p.lm, aspect),
      landmarks: ids.filter(i => p.lm[i]).map(i => trimPoint(p.lm[i], i)),
    };
    if (p.wl && meta.format !== 'lite') entry.world = p.wl.map((q, i) => trimPoint(q, i));
    if (p.tip) entry.bladeTip = { x: round(p.tip.x, 4), y: round(p.tip.y, 4) };
    out.push(entry);
  }
  return {
    meta: { tool: 'Tate Motion Extractor', ...meta, person: person + 1, frameCount: out.length, exportedAt: new Date().toISOString() },
    frames: out,
  };
}

// 以前のツールで書き出したJSON（world や縦横の情報がないもの）も読める
export function parseReference(data) {
  if (!data || !Array.isArray(data.frames) || !data.frames.length) {
    throw new Error('frames が入っていないJSONです');
  }
  const toArray = list => {
    const arr = Array(33).fill(null);
    for (const p of list) if (p.id >= 0 && p.id < 33) arr[p.id] = { x: p.x, y: p.y, z: p.z || 0 };
    return arr;
  };
  const meta = data.meta || {};
  return {
    meta: { ...meta, width: meta.width || 1280, height: meta.height || 720, fps: meta.fps || 30 },
    frames: data.frames.map(f => ({
      t: f.timestamp,
      people: [{
        lm: toArray(f.landmarks || []),
        wl: f.world ? toArray(f.world) : null,
        tip: f.bladeTip || null,
      }],
    })),
  };
}

export function buildCSV(frames, aspect) {
  const rows = [['time', 'person', 'point', 'x', 'y', 'z', 'world_x', 'world_y', 'world_z'].join(',')];
  const angleRows = [];
  for (const f of frames) {
    f.people.forEach((p, n) => {
      if (!p) return;
      p.lm.forEach((q, i) => {
        if (!q) return;
        const w = p.wl?.[i];
        rows.push([round(f.t, 3), n + 1, i, round(q.x, 5), round(q.y, 5), round(q.z || 0, 5),
          w ? round(w.x, 5) : '', w ? round(w.y, 5) : '', w ? round(w.z, 5) : ''].join(','));
      });
      if (p.tip) rows.push([round(f.t, 3), n + 1, 'bladeTip', round(p.tip.x, 5), round(p.tip.y, 5), '', '', '', ''].join(','));
      angleRows.push([round(f.t, 3), n + 1, ...Object.values(computeAngles(p.lm, aspect)).map(v => v ?? '')].join(','));
    });
  }
  const header = ['time', 'person', ...Object.keys(computeAngles([], 1))].join(',');
  return { points: rows.join('\n') + '\n', angles: [header, ...angleRows].join('\n') + '\n' };
}

// 動画がなくても操作を試せる「真っ向斬り」の模擬骨格（カメラに正対。本人の左は画面の右）
export const DEMO_DURATION = 4;

export function demoPose(t) {
  const phase = (t % DEMO_DURATION) / DEMO_DURATION;
  const raise = Math.sin(Math.max(0, Math.min(1, (phase - 0.1) / 0.35)) * Math.PI);
  const strike = phase > 0.45 ? Math.min(1, (phase - 0.45) / 0.25) : 0;
  const hipY = 0.56 + strike * 0.06;
  const sy = hipY - 0.21 - raise * 0.02;
  const lift = -0.22 * raise + 0.14 * strike;
  const wx = 0.5, wy = sy + 0.02 + lift;

  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: sy - 0.1, z: 0 }));
  const set = (i, x, y, z = 0) => { lm[i] = { x, y, z }; };
  set(0, 0.5, sy - 0.1);
  set(11, 0.545, sy); set(12, 0.455, sy);
  set(13, 0.565, sy + 0.09 + lift * 0.6, -0.04); set(14, 0.435, sy + 0.08 + lift * 0.6, -0.04);
  set(15, wx + 0.008, wy + 0.02, -0.09); set(16, wx - 0.008, wy, -0.09);
  set(23, 0.528, hipY); set(24, 0.472, hipY);
  set(25, 0.545 + strike * 0.02, hipY + 0.15); set(26, 0.455 - strike * 0.02, hipY + 0.14);
  set(27, 0.555 + strike * 0.02, 0.88); set(28, 0.445 - strike * 0.03, 0.88);
  set(31, 0.565, 0.9, -0.06); set(32, 0.435, 0.9, -0.06);

  // 身長およそ1.7mになる倍率で、腰を原点にした座標に直す
  const s = 2.6, aspect = 16 / 9;
  const wl = lm.map(p => ({ x: (p.x - 0.5) * aspect * s, y: (p.y - hipY) * s, z: p.z * aspect * s }));
  return { lm, wl, tip: { x: wx - 0.004, y: wy - 0.17 + strike * 0.3 } };
}
