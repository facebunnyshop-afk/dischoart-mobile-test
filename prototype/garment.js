// Shirt geometry and the 2D mesh that bends the shirt photo onto a tracked body.
// All garment coordinates are pixels in assets/shirt.png (1254 x 1254), measured from its alpha outline.

export const SHIRT = {
  size: 1254,
  seamL: [273, 130], seamR: [981, 130],        // top of the shoulder seams
  armpitL: [268, 600], armpitR: [952, 600],    // where sleeve meets body
  sleeveHemL: [169, 522], sleeveHemR: [1085, 522], // centre of each sleeve opening
  hemY: 1220,                                   // bottom hem
  collar: [625, 135],                           // front of the neck opening (sits at the neck base)
  neck: { cx: 625, cy: 40, rx: 140, ry: 95 },   // opening inside the front collar rib, cut away
};

// Fit tuning, in shoulder spans (distance between the two shoulder joints MediaPipe reports).
export const FIT = {
  shoulderWidth: 1.14,  // seam-to-seam width of the shirt
  shoulderLift: 0.10,   // seams sit this far above the joints
  sleeveFollow: 0.85,   // how much of the upper-arm angle the sleeves take
  turnCurve: 1.0,       // torso roundness used when you turn
  maxYaw: 0.6,          // radians
};

export const GRID = 40;
const MID_X = (SHIRT.seamL[0] + SHIRT.seamR[0]) / 2;
const SPAN = SHIRT.seamR[0] - SHIRT.seamL[0];
const TOP = SHIRT.seamL[1];
const LENGTH = SHIRT.hemY - TOP;

export function smoothstep(e0, e1, x) {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

// Garment pixel -> normalised garment coords: a = across (seams at ±0.5), b = down (seam line 0, hem 1).
export function toAB(x, y) {
  return [(x - MID_X) / SPAN, (y - TOP) / LENGTH];
}

function sleeveWeight(x, y, side) {
  const [sx, sy] = side < 0 ? SHIRT.seamL : SHIRT.seamR;
  const [ax, ay] = side < 0 ? SHIRT.armpitL : SHIRT.armpitR;
  const seamX = sx + (ax - sx) * (y - sy) / (ay - sy);
  const outward = side < 0 ? seamX - x : x - seamX;
  return smoothstep(-15, 45, outward) * (1 - smoothstep(ay, ay + 60, y));
}

export function buildGrid(n = GRID) {
  const count = (n + 1) * (n + 1);
  const uv = new Float32Array(count * 2);
  const a = new Float32Array(count), b = new Float32Array(count);
  const wl = new Float32Array(count), wr = new Float32Array(count);
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const k = j * (n + 1) + i;
      const x = i / n * SHIRT.size, y = j / n * SHIRT.size;
      uv[k * 2] = i / n; uv[k * 2 + 1] = j / n;
      [a[k], b[k]] = toAB(x, y);
      wl[k] = sleeveWeight(x, y, -1);
      wr[k] = sleeveWeight(x, y, 1);
    }
  }
  const index = new Uint16Array(n * n * 6);
  let p = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const k = j * (n + 1) + i;
      index.set([k, k + 1, k + n + 1, k + 1, k + n + 2, k + n + 1], p);
      p += 6;
    }
  }
  return { n, count, uv, a, b, wl, wr, index };
}

// Body frame from screen-space landmarks.
// p = { sl, sr, hips: [h1, h2] | null, elbows: { l, r }, yaw, turn }; sl / sr = shoulders on the left / right
// of the screen; yaw = curvature turn (radians, + = screen-left side nearer); turn = estimated real body turn.
// The shirt keeps its own length-to-width ratio (a garment doesn't stretch to the torso), so the print keeps
// its proportions. Hips only set the lean. When you turn, the shoulders look narrower on screen but the
// shirt keeps its real length: length comes from the un-foreshortened width (span / cos(turn)).
export function bodyFrame(p, fit = FIT) {
  const dx = p.sr[0] - p.sl[0], dy = p.sr[1] - p.sl[1];
  const span = Math.max(1, Math.hypot(dx, dy));
  const ux = [dx / span, dy / span];
  const uy = [-ux[1], ux[0]];
  const mid = [(p.sl[0] + p.sr[0]) / 2, (p.sl[1] + p.sr[1]) / 2];
  const top = [mid[0] - uy[0] * fit.shoulderLift * span, mid[1] - uy[1] * fit.shoulderLift * span];
  let down = uy;
  if (p.hips) {
    const hip = [(p.hips[0][0] + p.hips[1][0]) / 2, (p.hips[0][1] + p.hips[1][1]) / 2];
    const v = [hip[0] - mid[0], hip[1] - mid[1]];
    const len = Math.hypot(v[0], v[1]);
    // Accept the hip direction only when it is roughly below the shoulders (max ~35° lean).
    if (len > 0.3 * span && (v[0] * uy[0] + v[1] * uy[1]) / len > Math.cos(0.6)) down = [v[0] / len, v[1] / len];
  }
  const W = span * fit.shoulderWidth;
  const turn = Math.min(0.75, Math.abs(p.turn ?? (p.yaw || 0) / 0.8));
  const length = W / Math.cos(turn) * (LENGTH / SPAN);
  const phi = Math.max(-fit.maxYaw, Math.min(fit.maxYaw, p.yaw || 0));
  const k = fit.turnCurve;
  const s1 = Math.sin(0.5 * k + phi), s0 = Math.sin(-0.5 * k + phi);
  const frame = {
    span, ux, uy, top, mid, V: [down[0] * length, down[1] * length], W,
    phi, turn, k, c: (s1 + s0) / 2, d: s1 - s0,
    slopeR: k * Math.cos(0.5 * k + phi) / (s1 - s0), slopeL: k * Math.cos(-0.5 * k + phi) / (s1 - s0),
    sl: p.sl, sr: p.sr,
  };
  frame.turnL = sleeveTurn(frame, -1, p.elbows?.l, fit);
  frame.turnR = sleeveTurn(frame, 1, p.elbows?.r, fit);
  return frame;
}

// Across-the-chest position on a gently curved torso; turning compresses the far side.
function across(f, a) {
  if (a > 0.5) return 0.5 + (a - 0.5) * f.slopeR;
  if (a < -0.5) return -0.5 + (a + 0.5) * f.slopeL;
  return (Math.sin(a * f.k + f.phi) - f.c) / f.d;
}

function bodyPoint(f, a, b) {
  const g = across(f, a);
  return [f.top[0] + f.V[0] * b + f.ux[0] * f.W * g, f.top[1] + f.V[1] * b + f.ux[1] * f.W * g];
}

function sleeveTurn(f, side, elbow, fit) {
  if (!elbow) return 0;
  const pivot = side < 0 ? f.sl : f.sr;
  const hem = bodyPoint(f, ...toAB(...(side < 0 ? SHIRT.sleeveHemL : SHIRT.sleeveHemR)));
  const rest = Math.atan2(hem[1] - pivot[1], hem[0] - pivot[0]);
  const arm = Math.atan2(elbow[1] - pivot[1], elbow[0] - pivot[0]);
  let delta = arm - rest;
  while (delta > Math.PI) delta -= 2 * Math.PI;
  while (delta < -Math.PI) delta += 2 * Math.PI;
  return Math.max(-1.6, Math.min(1.6, delta * fit.sleeveFollow));
}

function rotateAbout(p, pivot, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  const x = p[0] - pivot[0], y = p[1] - pivot[1];
  return [pivot[0] + x * c - y * s, pivot[1] + x * s + y * c];
}

function shadeAt(f, a) {
  const clamped = Math.max(-0.6, Math.min(0.6, a));
  return 0.72 + 0.28 * Math.cos(1.5 * clamped + 1.2 * f.phi);
}

// One garment point -> screen, including sleeve rotation. Used for the mesh and for metrics.
export function placeAB(f, a, b, wl = 0, wr = 0) {
  const body = bodyPoint(f, a, b);
  if (wl > 0) {
    const r = rotateAbout(body, f.sl, f.turnL);
    return [body[0] + (r[0] - body[0]) * wl, body[1] + (r[1] - body[1]) * wl];
  }
  if (wr > 0) {
    const r = rotateAbout(body, f.sr, f.turnR);
    return [body[0] + (r[0] - body[0]) * wr, body[1] + (r[1] - body[1]) * wr];
  }
  return body;
}

export function placeGarmentPixel(f, x, y) {
  const [a, b] = toAB(x, y);
  return placeAB(f, a, b, sleeveWeight(x, y, -1), sleeveWeight(x, y, 1));
}

export function deformMesh(grid, f, positions, shade) {
  for (let k = 0; k < grid.count; k++) {
    const p = placeAB(f, grid.a[k], grid.b[k], grid.wl[k], grid.wr[k]);
    positions[k * 2] = p[0];
    positions[k * 2 + 1] = p[1];
    shade[k] = shadeAt(f, grid.a[k]);
  }
}

// Today's overlay, reproduced exactly: one rigid box from fitShirt() in boutique-photo-template.html.
export function rigidFit(sl, sr, hipY) {
  const span = Math.hypot(sr[0] - sl[0], sr[1] - sl[1]);
  const y = (sl[1] + sr[1]) / 2;
  const torso = hipY === null ? span * 1.12 : hipY - y;
  return {
    x: (sl[0] + sr[0]) / 2, y, w: span * 1.62,
    h: Math.max(span * 1.35, Math.min(span * 2.1, torso * 1.42)),
    angle: Math.atan2(sr[1] - sl[1], sr[0] - sl[0]),
  };
}

export function rigidPoint(fit, u, v) {
  const ox = fit.w / 2, oy = fit.h * 0.19;
  const px = u * fit.w - ox, py = v * fit.h - oy;
  const c = Math.cos(fit.angle), s = Math.sin(fit.angle);
  return [fit.x + px * c - py * s, fit.y + px * s + py * c];
}

export function rigidMesh(grid, fit, positions, shade) {
  for (let k = 0; k < grid.count; k++) {
    const p = rigidPoint(fit, grid.uv[k * 2], grid.uv[k * 2 + 1]);
    positions[k * 2] = p[0];
    positions[k * 2 + 1] = p[1];
    shade[k] = 1;
  }
}

// One-Euro filter: smooth when still, quick when moving (Casiez et al. 2012).
export class OneEuro {
  constructor(minCutoff = 1, beta = 0.015, dCutoff = 1) {
    Object.assign(this, { minCutoff, beta, dCutoff });
  }
  static alpha(dt, cutoff) {
    return 1 / (1 + 1 / (2 * Math.PI * cutoff) / dt);
  }
  filter(x, t) {
    if (this.t === undefined) {
      Object.assign(this, { t, x, dx: 0 });
      return x;
    }
    const dt = Math.max(1e-3, t - this.t);
    this.t = t;
    this.dx += OneEuro.alpha(dt, this.dCutoff) * ((x - this.x) / dt - this.dx);
    this.x += OneEuro.alpha(dt, this.minCutoff + this.beta * Math.abs(this.dx)) * (x - this.x);
    return this.x;
  }
}
