import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { tokenize, embedText, dot, norm, cosine, chunkText, VectorIndex } from '../src/index.js';

const here = dirname(fileURLToPath(import.meta.url));
const cli = join(here, '..', 'bin', 'hearthvec.js');

test('tokenize and hashed embeddings are deterministic and normalized', () => {
  assert.deepEqual(tokenize('Hello, WORLD! 42 café'), ['hello', 'world', '42', 'café']);
  const a = embedText('machine learning is fun', 64);
  const b = embedText('machine learning is fun', 64);
  assert.deepEqual(Array.from(a), Array.from(b));
  assert.equal(a.length, 64);
  assert.ok(Math.abs(norm(a) - 1) < 1e-9);
  const c = embedText('gardening tips for tomatoes', 64);
  assert.ok(cosine(a, b) > cosine(a, c));
  const zero = embedText('', 16);
  assert.equal(norm(zero), 0);
});

test('dot and cosine primitives', () => {
  assert.equal(dot([1, 2, 3], [4, 5, 6]), 32);
  assert.ok(Math.abs(cosine([1, 0], [1, 0]) - 1) < 1e-12);
  assert.equal(cosine([1, 0], [0, 1]), 0);
  assert.equal(cosine([1, 0], [-1, 0]), -1);
  assert.equal(cosine([0, 0], [1, 2]), 0);
});

test('add, update, remove, get and metadata filters', () => {
  const idx = new VectorIndex({ dim: 2, metric: 'cosine' });
  idx.add({ id: 'a', vector: [1, 0], text: 'alpha', metadata: { type: 'note' } });
  idx.add({ id: 'b', vector: [0, 1], text: 'beta', metadata: { type: 'task' } });
  idx.add({ id: 'c', vector: [1, 1], text: 'gamma', metadata: { type: 'note' } });
  assert.equal(idx.size, 3);
  const top = idx.searchVector([1, 0], { k: 2 });
  assert.equal(top[0].id, 'a');
  assert.equal(top[1].id, 'c');
  assert.deepEqual(idx.searchVector([1, 0], { k: 5, filter: { type: 'task' } }).map((r) => r.id), ['b']);
  assert.deepEqual(idx.searchVector([1, 0], { k: 5, filter: { type: ['task', 'note'] } }).length, 3);
  assert.deepEqual(idx.searchVector([1, 0], { k: 5, filter: { type: (v) => v === 'note' } }).length, 2);

  idx.add({ id: 'a', vector: [0, 1], text: 'updated alpha', metadata: { type: 'note' } });
  assert.equal(idx.size, 3);
  assert.equal(idx.searchVector([0, 1], { k: 1 })[0].id, 'a');
  assert.equal(idx.remove('c'), true);
  assert.equal(idx.remove('c'), false);
  assert.equal(idx.size, 2);
  assert.throws(() => idx.add({ id: 'x', vector: [1, 2, 3] }), /dimension/);
  assert.throws(() => idx.add({ id: 'x', vector: [1, NaN] }), /non-finite/);
  assert.throws(() => idx.searchVector([1, 0], { k: 0 }), /positive integer/);
});

test('metric dot searches by inner product', () => {
  const idx = new VectorIndex({ dim: 2, metric: 'dot' });
  idx.add({ id: 'small', vector: [1, 0] });
  idx.add({ id: 'large', vector: [5, 0] });
  assert.equal(idx.searchVector([1, 0], { k: 1 })[0].id, 'large');
  assert.equal(idx.searchVector([1, 0], { k: 1 })[0].score, 5);
});

test('int8 quantization reduces storage and preserves top ranking', () => {
  const dim = 32;
  const docs = [
    { id: 'cats', text: 'cats purr and chase mice' },
    { id: 'dogs', text: 'dogs bark and fetch balls' },
    { id: 'cars', text: 'cars drive fast on roads' },
    { id: 'cooking', text: 'cooking pasta with tomato sauce' },
  ];
  const flat = new VectorIndex({ dim });
  const quant = new VectorIndex({ dim, quantize: true });
  for (const d of docs) { flat.add(d); quant.add(d); }
  const flatRes = flat.searchVector('cats chase mice', { k: 1 })[0];
  const qRes = quant.searchVector('cats chase mice', { k: 1 })[0];
  assert.equal(qRes.id, flatRes.id);
  assert.equal(quant.stats().quantized, true);
  assert.ok(quant.stats().bytesEstimate < flat.stats().bytesEstimate);
  const json = quant.toJSON();
  assert.ok(Array.isArray(json.items[0].q));
  assert.equal(json.items[0].vector, undefined);
  const restored = VectorIndex.fromJSON(json);
  assert.equal(restored.searchVector('cats chase mice', { k: 1 })[0].id, 'cats');
});

test('BM25 keyword search favors matching documents', () => {
  const idx = new VectorIndex({ dim: 8 });
  idx.add({ id: 'injection', text: 'prompt injection attack tries to hijack the system prompt' });
  idx.add({ id: 'weather', text: 'the weather today is sunny with a light breeze' });
  idx.add({ id: 'security', text: 'security review of prompt handling and injection defenses' });
  const res = idx.searchKeyword('prompt injection', { k: 2 });
  assert.equal(res.length, 2);
  assert.equal(new Set(res.map((r) => r.id)).size, 2);
  assert.ok(res.every((r) => r.keywordScore > 0));
  assert.equal(idx.searchKeyword('nonexistentterm', { k: 3 }).length, 0);
});

test('hybrid search blends vector and keyword scores with alpha', () => {
  const idx = new VectorIndex({ dim: 64 });
  idx.add({ id: 'a', text: 'retrieval augmented generation with vector search' });
  idx.add({ id: 'b', text: 'vector search index tuning and quantization' });
  idx.add({ id: 'c', text: 'banana bread recipe with walnuts' });
  const kw = idx.search('banana bread', { k: 1, mode: 'keyword' });
  assert.equal(kw[0].id, 'c');
  const hybrid = idx.search('banana bread', { k: 3, mode: 'hybrid', alpha: 0.2 });
  assert.equal(hybrid[0].id, 'c');
  assert.ok(hybrid[0].score > 0);
  const vecOnly = idx.search('banana bread', { k: 3, mode: 'hybrid', alpha: 1 });
  const pureVec = idx.search('banana bread', { k: 3, mode: 'vector' });
  assert.deepEqual(vecOnly.map((r) => r.id), pureVec.map((r) => r.id));
  assert.throws(() => idx.search('x', { mode: 'bad' }), /mode/);
  assert.throws(() => idx.search('x', { alpha: 2 }), /alpha/);
});

test('MMR reranking prefers diverse results', () => {
  const idx = new VectorIndex({ dim: 2 });
  idx.add({ id: 'q1', vector: [1, 0], text: 'query match one' });
  idx.add({ id: 'q2', vector: [0.99, 0.01], text: 'query match two duplicate' });
  idx.add({ id: 'other', vector: [0, 1], text: 'query match orthogonal' });
  const plain = idx.search([1, 0], { k: 2, mode: 'vector' });
  assert.deepEqual(plain.map((r) => r.id), ['q1', 'q2']);
  const diverse = idx.search({ vector: [1, 0], text: 'query match' }, { k: 2, mode: 'hybrid', alpha: 1, mmr: true, mmrLambda: 0.3 });
  assert.equal(diverse[0].id, 'q1');
  assert.equal(diverse[1].id, 'other');
});

test('JSON persistence roundtrip preserves items and search', () => {
  const idx = new VectorIndex({ dim: 16 });
  idx.add({ id: '1', text: 'first document about apples', metadata: { source: 'a' } });
  idx.add({ id: '2', text: 'second document about oranges', metadata: { source: 'b' } });
  const json = idx.toJSON();
  assert.equal(json.format, 'hearthvec');
  assert.equal(json.version, 1);
  const restored = VectorIndex.fromJSON(JSON.parse(JSON.stringify(json)));
  assert.equal(restored.size, 2);
  assert.deepEqual(restored.searchVector('apples', { k: 1 })[0].id, idx.searchVector('apples', { k: 1 })[0].id);
  const axis = Array.from({ length: 16 }, (_, i) => (i === 0 ? 1 : 0));
  assert.equal(restored.searchVector(axis, { k: 1, filter: { source: 'b' } })[0].metadata.source, 'b');
  assert.throws(() => VectorIndex.fromJSON({ format: 'nope' }), /Unsupported/);
});

test('chunkText splits with overlap and validates options', () => {
  const words = Array.from({ length: 10 }, (_, i) => `w${i + 1}`).join(' ');
  const chunks = chunkText(words, { maxWords: 4, overlapWords: 1 });
  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].text, 'w1 w2 w3 w4');
  assert.equal(chunks[1].text, 'w4 w5 w6 w7');
  assert.equal(chunks[2].endWord, 10);
  assert.equal(chunks[2].text, 'w7 w8 w9 w10');
  assert.equal(chunkText('').length, 0);
  assert.equal(chunkText('one two', { maxWords: 10, overlapWords: 2 }).length, 1);
  assert.throws(() => chunkText('x', { maxWords: 2, overlapWords: 2 }), /overlapWords/);
  assert.throws(() => chunkText('x', { maxWords: 0 }), /maxWords/);
});

test('CLI index, query, inspect and search', () => {
  const dir = mkdtempSync(join(tmpdir(), 'hearthvec-'));
  try {
    const docs = join(dir, 'docs.json');
    const idxFile = join(dir, 'index.json');
    writeFileSync(docs, JSON.stringify([
      { id: 'cats', text: 'cats purr and chase mice', metadata: { topic: 'pets' } },
      { id: 'dogs', text: 'dogs bark and fetch balls', metadata: { topic: 'pets' } },
      { id: 'engines', text: 'engines convert fuel into motion', metadata: { topic: 'machines' } },
    ]));
    const build = spawnSync(process.execPath, [cli, 'index', '--input', docs, '--out', idxFile, '--quantize'], { encoding: 'utf8' });
    assert.equal(build.status, 0, build.stderr);
    assert.match(build.stdout, /3 items/);
    const query = spawnSync(process.execPath, [cli, 'query', '--index', idxFile, '--q', 'dogs fetch balls', '--k', '1', '--json'], { encoding: 'utf8' });
    assert.equal(query.status, 0, query.stderr);
    assert.equal(JSON.parse(query.stdout).results[0].id, 'dogs');
    const filtered = spawnSync(process.execPath, [cli, 'query', '--index', idxFile, '--q', 'motion fuel', '--filter', '{"topic":"machines"}', '--json'], { encoding: 'utf8' });
    assert.equal(filtered.status, 0, filtered.stderr);
    assert.equal(JSON.parse(filtered.stdout).results.every((r) => r.metadata.topic === 'machines'), true);
    const inspect = spawnSync(process.execPath, [cli, 'inspect', idxFile, '--json'], { encoding: 'utf8' });
    assert.equal(inspect.status, 0, inspect.stderr);
    assert.equal(JSON.parse(inspect.stdout).quantized, true);
    const oneShot = spawnSync(process.execPath, [cli, 'search', '--docs', docs, '--q', 'cats', '--mode', 'keyword', '--json'], { encoding: 'utf8' });
    assert.equal(oneShot.status, 0, oneShot.stderr);
    assert.equal(JSON.parse(oneShot.stdout).results[0].id, 'cats');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
