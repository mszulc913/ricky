const ITERATIONS = 600;
const WARM_ITERATIONS = 150;
const EXAGGERATED_ITERATIONS = 200;
const EXAGGERATION = 12;
const REPORT_EVERY = 25;
const PERPLEXITY_STEPS = 50;
const WARM_SHARE = 0.5;

self.onmessage = (event) => {
  const { vectors, dimensions, initial } = event.data;
  const count = vectors.length / dimensions;
  if (count < 2) {
    self.postMessage({ done: true, positions: new Float64Array(count * 2) });
    return;
  }
  const rows = unitRows(vectors, count, dimensions);
  const affinities = neighborAffinities(rows, count, dimensions);
  const warm = initial && knownShare(initial) >= WARM_SHARE;
  const positions = warm ? warmPositions(initial, rows, count, dimensions) : startPositions(count);
  const iterations = warm ? WARM_ITERATIONS : ITERATIONS;
  const velocity = new Float64Array(count * 2);
  const gains = new Float64Array(count * 2).fill(1);
  const learningRate = Math.max(count / EXAGGERATION / 4, 50);
  for (let step = 0; step < iterations; step += 1) {
    const exaggerated = !warm && step < EXAGGERATED_ITERATIONS;
    const gradient = gradientAt(positions, affinities, count, exaggerated ? EXAGGERATION : 1);
    const momentum = exaggerated ? 0.5 : 0.8;
    for (let index = 0; index < count * 2; index += 1) {
      const sameSign = Math.sign(gradient[index]) === Math.sign(velocity[index]);
      gains[index] = Math.max(sameSign ? gains[index] * 0.8 : gains[index] + 0.2, 0.01);
      velocity[index] = momentum * velocity[index] - learningRate * gains[index] * gradient[index];
      positions[index] += velocity[index];
    }
    if (step % REPORT_EVERY === 0) self.postMessage({ done: false, step, positions: positions.slice() });
  }
  self.postMessage({ done: true, step: iterations, positions });
};

function knownShare(initial) {
  let known = 0;
  for (let index = 0; index < initial.length; index += 2) if (!Number.isNaN(initial[index])) known += 1;
  return known / (initial.length / 2);
}

function warmPositions(initial, rows, count, dimensions) {
  const positions = Float64Array.from(initial);
  const known = [];
  for (let index = 0; index < count; index += 1) if (!Number.isNaN(initial[index * 2])) known.push(index);
  const jitter = startPositions(count);
  for (let index = 0; index < count; index += 1) {
    if (!Number.isNaN(initial[index * 2])) continue;
    let nearest = known[0];
    let best = -Infinity;
    for (const other of known) {
      let dot = 0;
      for (let column = 0; column < dimensions; column += 1) dot += rows[index * dimensions + column] * rows[other * dimensions + column];
      if (dot > best) {
        best = dot;
        nearest = other;
      }
    }
    positions[index * 2] = initial[nearest * 2] + jitter[index * 2];
    positions[index * 2 + 1] = initial[nearest * 2 + 1] + jitter[index * 2 + 1];
  }
  return positions;
}

function unitRows(vectors, count, dimensions) {
  const rows = new Float64Array(count * dimensions);
  for (let row = 0; row < count; row += 1) {
    let norm = 0;
    for (let column = 0; column < dimensions; column += 1) norm += vectors[row * dimensions + column] ** 2;
    norm = Math.sqrt(norm) || 1;
    for (let column = 0; column < dimensions; column += 1) {
      rows[row * dimensions + column] = vectors[row * dimensions + column] / norm;
    }
  }
  return rows;
}

function neighborAffinities(rows, count, dimensions) {
  const perplexity = Math.min(30, (count - 1) / 3);
  const neighbors = Math.min(count - 1, Math.floor(3 * perplexity));
  const distances = new Float64Array(count * count);
  for (let a = 0; a < count; a += 1) {
    for (let b = a + 1; b < count; b += 1) {
      let dot = 0;
      for (let column = 0; column < dimensions; column += 1) dot += rows[a * dimensions + column] * rows[b * dimensions + column];
      const distance = Math.max(2 - 2 * dot, 0);
      distances[a * count + b] = distance;
      distances[b * count + a] = distance;
    }
  }
  const joint = new Map();
  for (let row = 0; row < count; row += 1) {
    const nearest = nearestOf(distances, row, count, neighbors);
    const weights = rowWeights(nearest.map((column) => distances[row * count + column]), Math.log(perplexity));
    nearest.forEach((column, index) => {
      const pair = row < column ? row * count + column : column * count + row;
      joint.set(pair, (joint.get(pair) || 0) + weights[index] / (2 * count));
    });
  }
  const pairs = new Int32Array(joint.size * 2);
  const values = new Float64Array(joint.size);
  let index = 0;
  joint.forEach((value, pair) => {
    pairs[index * 2] = Math.floor(pair / count);
    pairs[index * 2 + 1] = pair % count;
    values[index] = value;
    index += 1;
  });
  return { pairs, values };
}

function nearestOf(distances, row, count, neighbors) {
  const columns = [];
  for (let column = 0; column < count; column += 1) if (column !== row) columns.push(column);
  columns.sort((a, b) => distances[row * count + a] - distances[row * count + b]);
  return columns.slice(0, neighbors);
}

function rowWeights(distances, targetEntropy) {
  let beta = 1;
  let low = -Infinity;
  let high = Infinity;
  let weights = distances.map(() => 1 / distances.length);
  for (let attempt = 0; attempt < PERPLEXITY_STEPS; attempt += 1) {
    const raw = distances.map((distance) => Math.exp(-distance * beta));
    const sum = raw.reduce((total, value) => total + value, 0) || 1e-12;
    const weighted = raw.reduce((total, value, index) => total + value * distances[index], 0);
    weights = raw.map((value) => value / sum);
    const difference = Math.log(sum) + (beta * weighted) / sum - targetEntropy;
    if (Math.abs(difference) < 1e-5) break;
    if (difference > 0) {
      low = beta;
      beta = high === Infinity ? beta * 2 : (beta + high) / 2;
    } else {
      high = beta;
      beta = low === -Infinity ? beta / 2 : (beta + low) / 2;
    }
  }
  return weights;
}

function startPositions(count) {
  let seed = 42;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296 - 0.5;
  };
  return Float64Array.from({ length: count * 2 }, () => random() * 1e-2);
}

function gradientAt(positions, affinities, count, exaggeration) {
  const repulsion = new Float64Array(count * 2);
  let total = 0;
  for (let a = 0; a < count; a += 1) {
    const ax = positions[a * 2];
    const ay = positions[a * 2 + 1];
    for (let b = a + 1; b < count; b += 1) {
      const dx = ax - positions[b * 2];
      const dy = ay - positions[b * 2 + 1];
      const value = 1 / (1 + dx * dx + dy * dy);
      total += 2 * value;
      const push = value * value;
      repulsion[a * 2] += push * dx;
      repulsion[a * 2 + 1] += push * dy;
      repulsion[b * 2] -= push * dx;
      repulsion[b * 2 + 1] -= push * dy;
    }
  }
  const gradient = new Float64Array(count * 2);
  for (let index = 0; index < count * 2; index += 1) gradient[index] = (-4 * repulsion[index]) / total;
  const { pairs, values } = affinities;
  for (let index = 0; index < values.length; index += 1) {
    const a = pairs[index * 2];
    const b = pairs[index * 2 + 1];
    const dx = positions[a * 2] - positions[b * 2];
    const dy = positions[a * 2 + 1] - positions[b * 2 + 1];
    const pull = (4 * exaggeration * values[index]) / (1 + dx * dx + dy * dy);
    gradient[a * 2] += pull * dx;
    gradient[a * 2 + 1] += pull * dy;
    gradient[b * 2] -= pull * dx;
    gradient[b * 2 + 1] -= pull * dy;
  }
  return gradient;
}
