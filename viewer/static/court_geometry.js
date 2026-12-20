/* ── Court geometry (mirrors src/tracking/court_setups.py) ──────────
   Solved in the browser so the guide lines follow the drag without a
   round-trip; the server recomputes the same matrix when saving. */
const COURT_HALF_W = 4.5, COURT_HALF_L = 9, COURT_ATTACK_LINE = 3;
const COURT_WORLD_CORNERS = [
  [-COURT_HALF_W, -COURT_HALF_L], [COURT_HALF_W, -COURT_HALF_L],
  [COURT_HALF_W, COURT_HALF_L], [-COURT_HALF_W, COURT_HALF_L],
];

function solveLinearSystem(matrix, rhs) {
  const n = rhs.length;
  const a = matrix.map((row, i) => row.concat([rhs[i]]));
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-12) return null;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = a[row][col] / a[col][col];
      for (let k = col; k <= n; k++) a[row][k] -= factor * a[col][k];
    }
  }
  return a.map((row, i) => row[n] / row[i]);
}

function courtHomography(corners) {
  return homographyFromPairs(COURT_WORLD_CORNERS, corners);
}

function homographyFromPairs(world, corners) {
  if (!Array.isArray(corners) || corners.length !== 4) return null;
  const rows = [], rhs = [];
  for (let i = 0; i < 4; i++) {
    const [wx, wy] = world[i];
    const ix = Number(corners[i][0]), iy = Number(corners[i][1]);
    if (!Number.isFinite(ix) || !Number.isFinite(iy)) return null;
    rows.push([wx, wy, 1, 0, 0, 0, -ix * wx, -ix * wy]); rhs.push(ix);
    rows.push([0, 0, 0, wx, wy, 1, -iy * wx, -iy * wy]); rhs.push(iy);
  }
  const solution = solveLinearSystem(rows, rhs);
  if (!solution) return null;
  const h = solution.concat([1]);
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
}

function courtGuideLines(corners) {
  const H = courtHomography(corners);
  if (!H) return null;
  const project = (wx, wy) => {
    const w = H[2][0] * wx + H[2][1] * wy + H[2][2];
    if (Math.abs(w) < 1e-9) return null;
    return [
      (H[0][0] * wx + H[0][1] * wy + H[0][2]) / w,
      (H[1][0] * wx + H[1][1] * wy + H[1][2]) / w,
    ];
  };
  const segments = {
    center_line: [project(-COURT_HALF_W, 0), project(COURT_HALF_W, 0)],
    attack_line_near: [project(-COURT_HALF_W, -COURT_ATTACK_LINE), project(COURT_HALF_W, -COURT_ATTACK_LINE)],
    attack_line_far: [project(-COURT_HALF_W, COURT_ATTACK_LINE), project(COURT_HALF_W, COURT_ATTACK_LINE)],
  };
  for (const segment of Object.values(segments)) {
    if (!segment[0] || !segment[1]) return null;
  }
  return segments;
}

function courtCornersAreConvex(corners) {
  if (!Array.isArray(corners) || corners.length !== 4) return false;
  const signs = [];
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = corners[i], [bx, by] = corners[(i + 1) % 4], [cx, cy] = corners[(i + 2) % 4];
    signs.push((bx - ax) * (cy - by) - (by - ay) * (cx - bx));
  }
  return signs.every(s => s > 0) || signs.every(s => s < 0);
}


function clipSegmentToFrame(p, q, width, height, margin = 24) {
  // Liang–Barsky against the frame inset by a margin, so a handle always
  // stays grabbable inside the picture.
  const minX = margin, maxX = width - margin;
  const minY = margin, maxY = height - margin;
  let t0 = 0, t1 = 1;
  const dx = q[0] - p[0], dy = q[1] - p[1];
  const tests = [[-dx, p[0] - minX], [dx, maxX - p[0]], [-dy, p[1] - minY], [dy, maxY - p[1]]];
  for (const [pk, qk] of tests) {
    if (Math.abs(pk) < 1e-9) {
      if (qk < 0) return null;
      continue;
    }
    const r = qk / pk;
    if (pk < 0) { if (r > t1) return null; if (r > t0) t0 = r; }
    else { if (r < t0) return null; if (r < t1) t1 = r; }
  }
  return [
    [p[0] + t0 * dx, p[1] + t0 * dy],
    [p[0] + t1 * dx, p[1] + t1 * dy],
  ];
}

function courtEdgeAnchors(corners, width, height) {
  // Two handles per edge, placed where that edge is actually on screen.
  return corners.map((corner, index) => {
    const next = corners[(index + 1) % 4];
    const visible = clipSegmentToFrame(corner, next, width, height) || [corner, next];
    const lerp = t => [
      visible[0][0] + (visible[1][0] - visible[0][0]) * t,
      visible[0][1] + (visible[1][1] - visible[0][1]) * t,
    ];
    return [lerp(0.25), lerp(0.75)];
  });
}

function lineIntersection(a1, a2, b1, b2) {
  const d1x = a2[0] - a1[0], d1y = a2[1] - a1[1];
  const d2x = b2[0] - b1[0], d2y = b2[1] - b1[1];
  const denominator = d1x * d2y - d1y * d2x;
  if (Math.abs(denominator) < 1e-9) return null;  // parallel edges
  const t = ((b1[0] - a1[0]) * d2y - (b1[1] - a1[1]) * d2x) / denominator;
  return [a1[0] + t * d1x, a1[1] + t * d1y];
}

function cornersFromEdgeAnchors(anchors, fallback) {
  return fallback.map((corner, index) => {
    const previous = anchors[(index + 3) % 4];
    const current = anchors[index];
    const point = lineIntersection(previous[0], previous[1], current[0], current[1]);
    return point && point.every(Number.isFinite) ? point : corner;
  });
}

/* ── Completing the court from three sides ──────────────────────────
   Three lines give 6 constraints and a homography has 8 unknowns, so the
   court size alone cannot place the fourth side. Square pixels and an optical
   centre in the middle of the frame leave exactly one unknown: the focal
   length in pixels, taken from another calibration or the lens. The result
   is an estimate: cropping and stabilisation shift the optical centre. One
   more line at a known depth replaces it (solveCourtFromReference).

   `anchors` holds two points per edge; `missing` is the edge to compute.
   Returns null when these lines cannot be a court at this focal length. */
function solveCourtFromThreeSides(anchors, missing, focal, width, height) {
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const ray = ([x, y]) => [(x - width / 2) / focal, (y - height / 2) / focal, 1];
  const lineOf = ([p, q]) => cross(ray(p), ray(q));
  const meet = (a, b) => {
    const p = cross(a, b);
    return Math.abs(p[2]) < 1e-12 ? null : [p[0] / p[2], p[1] / p[2], 1];
  };

  const base = (missing + 2) % 4, first = (base + 3) % 4, second = (base + 1) % 4;
  const baseLength = base % 2 ? 2 * COURT_HALF_L : 2 * COURT_HALF_W;
  const depthLength = base % 2 ? 2 * COURT_HALF_W : 2 * COURT_HALF_L;
  const baseLine = lineOf(anchors[base]);
  const A = meet(baseLine, lineOf(anchors[first])), B = meet(baseLine, lineOf(anchors[second]));
  if (!A || !B) return null;
  // Both sides run along one world direction: their meeting point is its image.
  let V = cross(lineOf(anchors[first]), lineOf(anchors[second]));
  const size = Math.hypot(...V);
  if (!(size > 1e-15)) return null;
  V = V.map(v => v / size);
  // The base is perpendicular to that direction: gives B's depth relative to A.
  const ratio = dot(A, V) / dot(B, V);
  if (!(ratio > 0) || !Number.isFinite(ratio)) return null;
  const along = [0, 1, 2].map(i => (ratio * B[i] - A[i]) / baseLength);
  // A metre is equally long in both directions: gives the depth scale.
  const metre = Math.hypot(...along);
  if (!(metre > 1e-12)) return null;
  // The court extends towards the side handles, not behind the base line.
  let towards = 0;
  for (const [corner, edge] of [[A, first], [B, second]]) {
    const [p, q] = anchors[edge].map(ray);
    for (const i of [0, 1]) {
      towards += (V[i] - corner[i] * V[2]) * ((p[i] + q[i]) / 2 - corner[i]);
    }
  }
  const deep = V.map(v => v * metre * Math.sign(towards));
  // Image of the floor point `x` metres along the base, `depth` metres from it.
  const point = (x, depth) => {
    const p = [0, 1, 2].map(i => A[i] + along[i] * x + deep[i] * depth);
    return p[2] > 1e-4
      ? [p[0] / p[2] * focal + width / 2, p[1] / p[2] * focal + height / 2] : null;
  };
  const corners = [];
  corners[base] = point(0, 0);
  corners[second] = point(baseLength, 0);
  corners[missing] = point(baseLength, depthLength);
  corners[first] = point(0, depthLength);
  if (corners.some(p => !p || !p.every(Number.isFinite)) || !courtCornersAreConvex(corners)) return null;
  return { corners, point, baseLength, depthLength };
}

// Exact court from three sides and one more line across it, `depth` metres from
// the base and seen through the two points `ends`. Needs no camera model.
function solveCourtFromReference(anchors, missing, depth, ends) {
  const base = (missing + 2) % 4, first = (base + 3) % 4, second = (base + 1) % 4;
  const baseLength = base % 2 ? 2 * COURT_HALF_L : 2 * COURT_HALF_W;
  const depthLength = base % 2 ? 2 * COURT_HALF_W : 2 * COURT_HALF_L;
  const seen = [[base, first], [base, second], [null, second], [null, first]].map(([a, b]) =>
    lineIntersection(...(a === null ? ends : anchors[a]), ...anchors[b]));
  if (seen.some(p => !p) || !courtCornersAreConvex(seen)) return null;
  const m = homographyFromPairs([[0, 0], [baseLength, 0], [baseLength, depth], [0, depth]], seen);
  if (!m) return null;
  const point = (x, y) => {
    const w = m[2][0] * x + m[2][1] * y + m[2][2];
    return w > 1e-6 ? [(m[0][0] * x + m[0][1] * y + m[0][2]) / w,
      (m[1][0] * x + m[1][1] * y + m[1][2]) / w] : null;
  };
  const corners = [];
  corners[base] = seen[0];
  corners[second] = seen[1];
  corners[missing] = point(baseLength, depthLength);
  corners[first] = point(0, depthLength);
  if (corners.some(p => !p || !p.every(Number.isFinite)) || !courtCornersAreConvex(corners)) return null;
  return { corners, point, baseLength, depthLength };
}

// Focal length that brings floor points closest to where they are seen.
// `targets`: [{ x, depth, at: [px, py] }]. Returns null if nothing fits.
function fitCourtFocal(anchors, missing, width, height, targets) {
  const error = logFocal => {
    const court = solveCourtFromThreeSides(anchors, missing, Math.exp(logFocal), width, height);
    if (!court) return Infinity;
    return targets.reduce((sum, { x, depth, at }) => {
      const p = court.point(x, depth);
      return sum + (p ? (p[0] - at[0]) ** 2 + (p[1] - at[1]) ** 2 : Infinity);
    }, 0);
  };
  const low = Math.log(width * 0.15), high = Math.log(width * 6), steps = 150;
  const step = (high - low) / steps;
  let best = null, bestError = Infinity;
  for (let i = 0; i <= steps; i++) {
    const e = error(low + i * step);
    if (e < bestError) { bestError = e; best = low + i * step; }
  }
  if (best === null) return null;
  let a = best - step, b = best + step;
  for (let i = 0; i < 40; i++) {
    const m1 = a + (b - a) / 3, m2 = b - (b - a) / 3;
    if (error(m1) < error(m2)) b = m2; else a = m1;
  }
  const refined = (a + b) / 2;
  return Math.exp(error(refined) < bestError ? refined : best);
}
