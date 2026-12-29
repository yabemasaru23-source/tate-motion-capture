import test from 'node:test';
import assert from 'node:assert/strict';
import { demoPose, computeAngles, assignPeople, buildReference, parseReference, buildCSV } from '../js/core.js';
import { buildBVH } from '../js/bvh.js';

const frames = Array.from({ length: 120 }, (_, i) => ({ t: i / 30, people: [demoPose(i / 30)] }));

test('角度は縦横比を考慮する', () => {
  const lm = [];
  lm[12] = { x: 0.5, y: 0.4 }; lm[14] = { x: 0.5, y: 0.5 }; lm[16] = { x: 0.6, y: 0.5 };
  assert.equal(computeAngles(lm, 16 / 9).rightElbow, 90);
});

test('腰の傾きは正対でも背中向きでも水平が0度', () => {
  const lm = [];
  lm[23] = { x: 0.55, y: 0.5 }; lm[24] = { x: 0.45, y: 0.5 };
  assert.equal(computeAngles(lm).hipTilt, 0);
});

test('検出順が入れ替わっても同じ人は同じ枠', () => {
  const at = x => ({ lm: Object.assign([], { 23: { x, y: 0.5 }, 24: { x, y: 0.5 } }) });
  const a = at(0.2), b = at(0.8);
  assert.deepEqual(assignPeople([b, a], [{ x: 0.21, y: 0.5 }, { x: 0.79, y: 0.5 }], 2), [a, b]);
});

test('お手本JSONは書き出して読み直せる（以前の形式のキーを保つ）', () => {
  const meta = { kataName: '真っ向斬り', fps: 30, format: 'full', memo: '', width: 1280, height: 720 };
  const data = buildReference(frames, 0, meta);
  assert.equal(data.meta.frameCount, 120);
  assert.deepEqual(Object.keys(data.frames[0]).slice(0, 3), ['timestamp', 'angles', 'landmarks']);
  assert.equal(data.frames[0].landmarks.length, 33);
  assert.equal(parseReference(JSON.parse(JSON.stringify(data))).frames.length, 120);
  assert.equal(buildReference(frames, 0, { ...meta, format: 'lite' }).frames[0].landmarks.length, 13);
});

test('CSVは全コマ分の行がある', () => {
  const csv = buildCSV(frames, 16 / 9);
  assert.equal(csv.angles.trim().split('\n').length, 121);
});

// BVHを読み直して関節の位置を組み立て、元の動きと同じ向きになるか確かめる
function readBVH(text) {
  const [head, motion] = text.split('MOTION\n');
  const stack = [], nodes = [];
  let pending = null;
  for (const line of head.split('\n').map(s => s.trim())) {
    const [word, ...rest] = line.split(' ');
    if (word === 'ROOT' || word === 'JOINT' || line === 'End Site') {
      pending = { name: word === 'End' ? `${stack.at(-1).name}End` : rest[0], parent: stack.at(-1), end: word === 'End' };
      nodes.push(pending);
    } else if (word === '{') stack.push(pending);
    else if (word === '}') stack.pop();
    else if (word === 'OFFSET') stack.at(-1).offset = rest.map(Number);
  }
  const rows = motion.trim().split('\n').slice(2).map(l => l.split(' ').map(Number));
  return { nodes, rows };
}

const rot = (axis, deg) => {
  const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180);
  if (axis === 'x') return [[1, 0, 0], [0, c, -s], [0, s, c]];
  if (axis === 'y') return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
};
const mm = (a, b) => a.map(r => [0, 1, 2].map(j => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]));
const mv = (m, v) => m.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

function pose(nodes, row) {
  let k = 3;
  for (const n of nodes) {
    const G = n.parent?.G ?? [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    n.pos = n.parent ? mv(G, n.offset).map((v, i) => v + n.parent.pos[i]) : row.slice(0, 3);
    if (!n.end) {
      const [z, x, y] = row.slice(k, k += 3);
      n.G = mm(G, mm(rot('z', z), mm(rot('x', x), rot('y', y))));
    }
  }
  assert.equal(k, row.length);
  return Object.fromEntries(nodes.map(n => [n.name, n.pos]));
}

test('BVHの腕と脚の向きが元の骨格と一致する', () => {
  const { nodes, rows } = readBVH(buildBVH(frames, 0, { fps: 30, width: 1280, height: 720 }));
  assert.equal(rows.length, 120);
  const unit = v => v.map(n => n / Math.hypot(...v));
  const bones = [['LeftArm', 'LeftForeArm', 11, 13], ['RightForeArm', 'RightHand', 14, 16],
    ['LeftUpLeg', 'LeftLeg', 23, 25], ['RightLeg', 'RightFoot', 26, 28]];
  for (const i of [0, 30, 60, 90, 119]) {
    const p = pose(nodes, rows[i]);
    const wl = frames[i].people[0].wl;
    for (const [from, to, a, b] of bones) {
      const got = unit(p[to].map((v, k) => v - p[from][k]));
      const want = unit([wl[b].x - wl[a].x, -(wl[b].y - wl[a].y), -(wl[b].z - wl[a].z)]);
      got.forEach((v, k) => assert.ok(Math.abs(v - want[k]) < 1e-3, `${from} ${i}コマ目 ${got} ≠ ${want}`));
    }
  }
});
