// 骨格の位置データを BVH（Blender などで読めるモーション形式）に変換する。
// 位置から回転を割り出すため、手首や上腕の「ひねり」は再現できない。

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = a => Math.hypot(a[0], a[1], a[2]);
const norm = a => { const l = len(a); return l > 1e-9 ? mul(a, 1 / l) : [0, 1, 0]; };
const mid = (a, b) => mul(add(a, b), 0.5);
const median = list => { const s = [...list].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : 0; };

const IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const transpose = m => [0, 1, 2].map(i => [0, 1, 2].map(j => m[j][i]));
const matMul = (a, b) => [0, 1, 2].map(i => [0, 1, 2].map(j => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]));

// from の向きを to の向きへ最短で回す行列
function swing(from, to) {
  const a = norm(from), b = norm(to);
  const v = cross(a, b), c = dot(a, b);
  if (c < -0.999999) {
    const axis = norm(Math.abs(a[0]) < 0.9 ? cross(a, [1, 0, 0]) : cross(a, [0, 1, 0]));
    return [0, 1, 2].map(i => [0, 1, 2].map(j => 2 * axis[i] * axis[j] - (i === j ? 1 : 0)));
  }
  const k = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]];
  const k2 = matMul(k, k);
  return [0, 1, 2].map(i => [0, 1, 2].map(j => IDENTITY[i][j] + k[i][j] + k2[i][j] / (1 + c)));
}

// 左右の軸と上方向から胴体の向きを作る
function frame(across, up) {
  const y = norm(up);
  const x = norm(sub(across, mul(y, dot(across, y))));
  const z = cross(x, y);
  return [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
}

// R = Rz * Rx * Ry を分解（度）
export function eulerZXY(m) {
  const x = Math.asin(Math.max(-1, Math.min(1, m[2][1])));
  let y, z;
  if (Math.abs(m[2][1]) < 0.999999) {
    y = Math.atan2(-m[2][0], m[2][2]);
    z = Math.atan2(-m[0][1], m[1][1]);
  } else {
    y = 0;
    z = Math.atan2(m[1][0], m[0][0]);
  }
  return [z, x, y].map(r => r * 180 / Math.PI);
}

const joint = (name, key, children = []) => ({ name, key, children });
const end = key => ({ name: null, key, children: [] });

// 親子関係。key は positions() の座標名
const SKELETON = joint('Hips', 'hips', [
  joint('Spine', 'hips2', [
    joint('Chest', 'chest', [
      joint('Neck', 'neck', [end('head')]),
      joint('LeftArm', 'lShoulder', [joint('LeftForeArm', 'lElbow', [joint('LeftHand', 'lWrist', [end('lIndex')])])]),
      joint('RightArm', 'rShoulder', [joint('RightForeArm', 'rElbow', [joint('RightHand', 'rWrist', [end('rIndex')])])]),
    ]),
  ]),
  joint('LeftUpLeg', 'lHip', [joint('LeftLeg', 'lKnee', [joint('LeftFoot', 'lAnkle', [end('lToe')])])]),
  joint('RightUpLeg', 'rHip', [joint('RightLeg', 'rKnee', [joint('RightFoot', 'rAnkle', [end('rToe')])])]),
]);

// MediaPipeの座標（下が+y、手前が-z）を BVH の座標（上が+y、手前が+z、単位cm）へ
function positions(wl) {
  const p = i => wl[i] ? [wl[i].x * 100, -wl[i].y * 100, -wl[i].z * 100] : [0, 0, 0];
  const hips = mid(p(23), p(24)), neck = mid(p(11), p(12));
  return {
    hips, hips2: mid(hips, neck), chest: mid(hips, neck), neck, head: p(0),
    lShoulder: p(11), rShoulder: p(12), lElbow: p(13), rElbow: p(14),
    lWrist: p(15), rWrist: p(16), lIndex: p(19), rIndex: p(20),
    lHip: p(23), rHip: p(24), lKnee: p(25), rKnee: p(26),
    lAnkle: p(27), rAnkle: p(28), lToe: p(31), rToe: p(32),
  };
}

// 立ち姿（Tポーズ）での骨の向き
function restDirection(key) {
  if (/^(lShoulder|lElbow|lWrist|lIndex|lHip)$/.test(key)) return [1, 0, 0];
  if (/^(rShoulder|rElbow|rWrist|rIndex|rHip)$/.test(key)) return [-1, 0, 0];
  if (/Knee|Ankle/.test(key)) return [0, -1, 0];
  if (/Toe/.test(key)) return [0, 0, 1];
  return [0, 1, 0];
}

export function buildBVH(frames, person, { fps, width, height }) {
  const found = frames.filter(f => f.people[person]?.wl);
  if (!found.length) throw new Error('立体座標つきのコマがありません。動画を解析し直してください');

  const series = found.map(f => ({ t: f.t, pos: positions(f.people[person].wl), lm: f.people[person].lm }));

  // 骨の長さは全コマの中央値。肩幅と腰幅は左右の軸、ほかは立ち姿の向きに置く
  const offsets = new Map();
  (function measure(node) {
    for (const c of node.children) {
      const length = median(series.map(s => len(sub(s.pos[c.key], s.pos[node.key]))));
      let off = mul(restDirection(c.key), length);
      if (/Shoulder$/.test(c.key)) {
        const half = median(series.map(s => len(sub(s.pos.lShoulder, s.pos.rShoulder)))) / 2;
        off = [c.key[0] === 'l' ? half : -half, 0, 0];
      }
      offsets.set(c, off);
      measure(c);
    }
  })(SKELETON);

  // 画面上の移動を実寸に直す倍率（胴の長さを基準にする。奥行き方向の移動は推定しない）
  const imageTorso = s => {
    const [a, b, c, d] = [s.lm[11], s.lm[12], s.lm[23], s.lm[24]];
    return Math.hypot((a.x + b.x - c.x - d.x) / 2 * width, (a.y + b.y - c.y - d.y) / 2 * height);
  };
  const scale = median(series.filter(s => imageTorso(s) > 1).map(s => len(sub(s.pos.neck, s.pos.hips)) / imageTorso(s)));
  const ground = Math.max(...series.map(s => Math.max(s.lm[27]?.y ?? 0, s.lm[28]?.y ?? 0))) * height;
  const originX = (series[0].lm[23].x + series[0].lm[24].x) / 2 * width;

  function solve(node, pos, parentGlobal, out) {
    let global = parentGlobal;
    if (node.name === 'Hips') global = frame(sub(pos.lHip, pos.rHip), sub(pos.neck, pos.hips));
    else if (node.name === 'Chest') global = frame(sub(pos.lShoulder, pos.rShoulder), sub(pos.neck, pos.chest));
    else if (node.children.length === 1) {
      const c = node.children[0];
      // 親の向きを引き継いだうえで、次の関節へ向けて曲げる
      const rest = [0, 1, 2].map(i => dot(parentGlobal[i], offsets.get(c)));
      global = matMul(swing(rest, sub(pos[c.key], pos[node.key])), parentGlobal);
    }
    out.push(...eulerZXY(matMul(transpose(parentGlobal), global)));
    for (const c of node.children) if (c.name) solve(c, pos, global, out);
  }

  const lines = ['HIERARCHY'];
  const vec = v => v.map(n => n.toFixed(4)).join(' ');
  (function write(node, offset, depth) {
    const pad = '  '.repeat(depth);
    if (!node.name) {
      lines.push(`${pad}End Site`, `${pad}{`, `${pad}  OFFSET ${vec(offset)}`, `${pad}}`);
      return;
    }
    lines.push(`${pad}${depth ? 'JOINT' : 'ROOT'} ${node.name}`, `${pad}{`, `${pad}  OFFSET ${vec(offset)}`,
      depth ? `${pad}  CHANNELS 3 Zrotation Xrotation Yrotation`
        : `${pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation`);
    for (const c of node.children) write(c, offsets.get(c), depth + 1);
    lines.push(`${pad}}`);
  })(SKELETON, [0, 0, 0], 0);

  const motion = [];
  const first = Math.round(series[0].t * fps), last = Math.round(series.at(-1).t * fps);
  let cursor = 0;
  for (let i = first; i <= last; i++) {
    // 人物を見失ったコマは直前の姿勢を保つ（時間がずれないようにする）
    while (cursor + 1 < series.length && Math.round(series[cursor + 1].t * fps) <= i) cursor++;
    const s = series[cursor];
    const u = (s.lm[23].x + s.lm[24].x) / 2 * width, v = (s.lm[23].y + s.lm[24].y) / 2 * height;
    const values = [(u - originX) * scale, (ground - v) * scale, 0];
    solve(SKELETON, s.pos, IDENTITY, values);
    motion.push(values.map(n => n.toFixed(4)).join(' '));
  }

  lines.push('MOTION', `Frames: ${motion.length}`, `Frame Time: ${(1 / fps).toFixed(6)}`, ...motion);
  return lines.join('\n') + '\n';
}
