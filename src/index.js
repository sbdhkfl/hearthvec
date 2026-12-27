/**
 * HearthVec — a small, dependency-free hybrid vector index for local RAG.
 *
 * Where FAISS focuses on ANN algorithms in C++, HearthVec optimizes the
 * local-first developer workflow: one JSON index file, hybrid vector + BM25
 * retrieval, metadata filters, int8 storage, MMR diversity and explainable
 * per-result scores.
 */

export function tokenize(text) {
  return String(text ?? '').toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
}

function fnv1a(str, seed = 0x811c9dc5) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function norm(a) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * a[i];
  return Math.sqrt(sum);
}

export function cosine(a, b) {
  const na = norm(a);
  const nb = norm(b);
  if (na === 0 || nb === 0) return 0;
  return dot(a, b) / (na * nb);
}

function normalize(vec) {
  const n = norm(vec);
  if (n === 0) return vec;
  for (let i = 0; i < vec.length; i++) vec[i] /= n;
  return vec;
}

/**
 * Deterministic hashed bag-of-words embedding. Good enough for offline demos,
 * tests and keyword-adjacent retrieval; plug real embeddings into `vector`.
 */
export function embedText(text, dim = 128) {
  if (!Number.isInteger(dim) || dim <= 0) throw new Error('dim must be a positive integer');
  const vec = new Float64Array(dim);
  const counts = new Map();
  for (const tok of tokenize(text)) counts.set(tok, (counts.get(tok) || 0) + 1);
  for (const [tok, count] of counts) {
    const h = fnv1a(tok);
    const sign = fnv1a(`${tok}#s`) & 1 ? 1 : -1;
    vec[h % dim] += sign * (1 + Math.log(count));
  }
  return normalize(vec);
}

export function chunkText(text, { maxWords = 80, overlapWords = 12 } = {}) {
  const words = String(text ?? '').trim().split(/\s+/).filter(Boolean);
  if (!Number.isInteger(maxWords) || maxWords <= 0) throw new Error('maxWords must be a positive integer');
  if (!Number.isInteger(overlapWords) || overlapWords < 0 || overlapWords >= maxWords) throw new Error('overlapWords must be >= 0 and < maxWords');
  const chunks = [];
  if (words.length === 0) return chunks;
  const step = maxWords - overlapWords;
  for (let start = 0; start < words.length; start += step) {
    const end = Math.min(words.length, start + maxWords);
    chunks.push({ index: chunks.length, text: words.slice(start, end).join(' '), startWord: start, endWord: end });
    if (end >= words.length) break;
  }
  return chunks;
}

function quantizeVector(vec) {
  let maxAbs = 0;
  for (let i = 0; i < vec.length; i++) maxAbs = Math.max(maxAbs, Math.abs(vec[i]));
  const scale = maxAbs === 0 ? 1 : maxAbs / 127;
  const q = new Int8Array(vec.length);
  for (let i = 0; i < vec.length; i++) q[i] = Math.max(-127, Math.min(127, Math.round(vec[i] / scale)));
  return { q, scale };
}

function dequantize(q, scale) {
  const vec = new Float64Array(q.length);
  for (let i = 0; i < q.length; i++) vec[i] = q[i] * scale;
  return vec;
}

export class VectorIndex {
  constructor({ dim = 128, metric = 'cosine', quantize = false } = {}) {
    if (!Number.isInteger(dim) || dim <= 0) throw new Error('dim must be a positive integer');
    if (!['cosine', 'dot'].includes(metric)) throw new Error('metric must be cosine or dot');
    this.dim = dim;
    this.metric = metric;
    this.quantize = Boolean(quantize);
    this.items = [];
    this.byId = new Map();
  }

  get size() { return this.items.length; }

  #prepareVector(input) {
    const arr = input instanceof Float64Array || input instanceof Float32Array || Array.isArray(input) ? Float64Array.from(input) : null;
    if (!arr) throw new Error('vector must be an array of numbers');
    if (arr.length !== this.dim) throw new Error(`vector has dimension ${arr.length}, index expects ${this.dim}`);
    for (const v of arr) if (!Number.isFinite(v)) throw new Error('vector contains a non-finite value');
    return this.metric === 'cosine' ? normalize(arr) : arr;
  }

  add({ id, text = '', vector = null, metadata = {} } = {}) {
    const itemId = id === undefined || id === null ? `doc-${this.items.length + 1}` : String(id);
    if (!Number.isInteger(this.dim)) throw new Error('invalid index');
    let vec = vector ?? embedText(text, this.dim);
    vec = this.#prepareVector(vec);
    if (this.quantize) {
      const { q, scale } = quantizeVector(vec);
      const item = { id: itemId, text: String(text), metadata: metadata || {}, q, scale };
      const existing = this.byId.get(itemId);
      if (existing) { const idx = this.items.indexOf(existing); this.items[idx] = item; }
      else this.items.push(item);
      this.byId.set(itemId, item);
      return this;
    }
    const item = { id: itemId, text: String(text), metadata: metadata || {}, vector: vec };
    const existing = this.byId.get(itemId);
    if (existing) { const idx = this.items.indexOf(existing); this.items[idx] = item; }
    else this.items.push(item);
    this.byId.set(itemId, item);
    return this;
  }

  addMany(entries) {
    for (const entry of entries || []) this.add(entry);
    return this;
  }

  remove(id) {
    const item = this.byId.get(String(id));
    if (!item) return false;
    this.items.splice(this.items.indexOf(item), 1);
    this.byId.delete(String(id));
    return true;
  }

  vectorOf(item) {
    if (item.vector) return item.vector;
    return dequantize(item.q, item.scale);
  }

  get sizeBytesEstimate() {
    let bytes = 0;
    for (const item of this.items) {
      bytes += this.quantize ? item.q.length + 8 : (item.vector?.length || 0) * 8;
      bytes += item.text.length * 2;
    }
    return bytes;
  }

  #matchesFilter(item, filter) {
    if (!filter) return true;
    for (const [key, expected] of Object.entries(filter)) {
      const actual = item.metadata?.[key];
      if (Array.isArray(expected)) {
        if (!expected.includes(actual)) return false;
      } else if (typeof expected === 'function') {
        if (!expected(actual, item)) return false;
      } else if (actual !== expected) return false;
    }
    return true;
  }

  #vectorScore(queryVec, item) {
    const v = this.vectorOf(item);
    return this.metric === 'cosine' ? cosine(queryVec, v) : dot(queryVec, v);
  }

  bm25Scores(query, filter) {
    const qTokens = [...new Set(tokenize(query))];
    const scores = new Map();
    if (qTokens.length === 0 || this.items.length === 0) return scores;
    const docs = this.items.map((item) => ({ item, tokens: tokenize(item.text) }));
    const N = docs.length;
    const avgdl = docs.reduce((sum, d) => sum + d.tokens.length, 0) / N || 1;
    const df = new Map();
    for (const tok of qTokens) {
      let count = 0;
      for (const d of docs) if (d.tokens.includes(tok)) count++;
      df.set(tok, count);
    }
    const k1 = 1.5;
    const b = 0.75;
    for (const { item, tokens } of docs) {
      if (!this.#matchesFilter(item, filter)) continue;
      let score = 0;
      const dl = tokens.length;
      for (const tok of qTokens) {
        const tf = tokens.reduce((n, t) => n + (t === tok ? 1 : 0), 0);
        if (tf === 0) continue;
        const n = df.get(tok);
        const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
        score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * dl) / avgdl)));
      }
      if (score > 0) scores.set(item.id, score);
    }
    return scores;
  }

  searchVector(query, { k = 5, filter = null } = {}) {
    if (!Number.isInteger(k) || k <= 0) throw new Error('k must be a positive integer');
    const queryVec = typeof query === 'string' ? embedText(query, this.dim) : this.#prepareVector(query);
    const scored = [];
    for (const item of this.items) {
      if (!this.#matchesFilter(item, filter)) continue;
      scored.push({ item, score: this.#vectorScore(queryVec, item) });
    }
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, k).map(({ item, score }) => ({
      id: item.id, score, vectorScore: score, keywordScore: 0, text: item.text, metadata: item.metadata,
    }));
  }

  searchKeyword(query, { k = 5, filter = null } = {}) {
    if (!Number.isInteger(k) || k <= 0) throw new Error('k must be a positive integer');
    const scores = this.bm25Scores(query, filter);
    return [...scores.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, k)
      .map(([id, score]) => {
        const item = this.byId.get(id);
        return { id, score, vectorScore: 0, keywordScore: score, text: item.text, metadata: item.metadata };
      });
  }

  search(query, { k = 5, mode = 'hybrid', alpha = 0.5, filter = null, mmr = false, mmrLambda = 0.7 } = {}) {
    if (!['vector', 'keyword', 'hybrid'].includes(mode)) throw new Error('mode must be vector, keyword, or hybrid');
    if (!Number.isInteger(k) || k <= 0) throw new Error('k must be a positive integer');
    if (!(alpha >= 0 && alpha <= 1)) throw new Error('alpha must be between 0 and 1');
    if (mmr && !(mmrLambda >= 0 && mmrLambda <= 1)) throw new Error('mmrLambda must be between 0 and 1');
    if (mode === 'keyword') return this.searchKeyword(typeof query === 'string' ? query : query.text || '', { k, filter });
    if (mode === 'vector') return this.searchVector(query, { k, filter });

    const text = typeof query === 'string' ? query : query.text || '';
    const queryVec = typeof query === 'string' ? embedText(query, this.dim) : (query.vector ? this.#prepareVector(query.vector) : embedText(text, this.dim));
    const candidates = [];
    for (const item of this.items) {
      if (!this.#matchesFilter(item, filter)) continue;
      candidates.push({ item, vectorScore: this.#vectorScore(queryVec, item) });
    }
    const kw = this.bm25Scores(text, filter);
    const vecVals = candidates.map((c) => c.vectorScore);
    const kwVals = candidates.map((c) => kw.get(c.item.id) || 0);
    const minmax = (vals, v) => {
      const mn = Math.min(...vals);
      const mx = Math.max(...vals);
      if (mx === mn) return mx > 0 ? 1 : 0;
      return (v - mn) / (mx - mn);
    };
    const fused = candidates.map((c) => {
      const ks = kw.get(c.item.id) || 0;
      const score = alpha * minmax(vecVals, c.vectorScore) + (1 - alpha) * minmax(kwVals, ks);
      return { item: c.item, score, vectorScore: c.vectorScore, keywordScore: ks };
    });
    fused.sort((a, b) => b.score - a.score);
    let selected = fused.slice(0, k);
    if (mmr) {
      const pool = fused.slice(0, Math.max(k * 4, k));
      const picked = [];
      const remaining = [...pool];
      while (picked.length < k && remaining.length > 0) {
        let bestIdx = 0;
        let bestVal = -Infinity;
        for (let i = 0; i < remaining.length; i++) {
          const cand = remaining[i];
          const maxSim = picked.length === 0 ? 0 : Math.max(...picked.map((p) => cosine(this.vectorOf(cand.item), this.vectorOf(p.item))));
          const val = mmrLambda * cand.score - (1 - mmrLambda) * maxSim;
          if (val > bestVal) { bestVal = val; bestIdx = i; }
        }
        picked.push(remaining.splice(bestIdx, 1)[0]);
      }
      selected = picked;
    }
    return selected.map(({ item, score, vectorScore, keywordScore }) => ({
      id: item.id, score, vectorScore, keywordScore, text: item.text, metadata: item.metadata,
    }));
  }

  stats() {
    return {
      size: this.items.length,
      dim: this.dim,
      metric: this.metric,
      quantized: this.quantize,
      bytesEstimate: this.sizeBytesEstimate,
      vocabTerms: new Set(this.items.flatMap((i) => tokenize(i.text))).size,
    };
  }

  toJSON() {
    return {
      format: 'hearthvec',
      version: 1,
      dim: this.dim,
      metric: this.metric,
      quantize: this.quantize,
      items: this.items.map((item) => {
        const base = { id: item.id, text: item.text, metadata: item.metadata };
        if (this.quantize) return { ...base, q: Array.from(item.q), scale: item.scale };
        return { ...base, vector: Array.from(item.vector) };
      }),
    };
  }

  static fromJSON(data) {
    if (!data || data.format !== 'hearthvec' || data.version !== 1) throw new Error('Unsupported hearthvec index file');
    const idx = new VectorIndex({ dim: data.dim, metric: data.metric, quantize: Boolean(data.quantize) });
    for (const item of data.items || []) {
      if (idx.quantize) {
        const q = Int8Array.from(item.q);
        const entry = { id: item.id, text: item.text, metadata: item.metadata || {}, q, scale: item.scale };
        const existing = idx.byId.get(String(entry.id));
        if (existing) idx.items[idx.items.indexOf(existing)] = entry;
        else idx.items.push(entry);
        idx.byId.set(String(entry.id), entry);
      } else {
        idx.add({ id: item.id, text: item.text, metadata: item.metadata, vector: item.vector });
      }
    }
    return idx;
  }
}
