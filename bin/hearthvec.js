#!/usr/bin/env node
import { readFileSync, writeFileSync } from 'node:fs';
import { VectorIndex, chunkText } from '../src/index.js';

const argv = process.argv.slice(2);
const command = argv[0] && !argv[0].startsWith('-') ? argv[0] : 'help';
const rest = command === 'help' ? argv : argv.slice(1);

function flag(name, fallback) {
  const i = rest.indexOf(`--${name}`);
  if (i === -1) return fallback;
  const v = rest[i + 1];
  return v === undefined || v.startsWith('--') ? true : v;
}
const has = (name) => rest.includes(`--${name}`);
function fail(msg) { console.error(`hearthvec: ${msg}`); process.exit(1); }

function loadDocs(path) {
  let data;
  try { data = JSON.parse(readFileSync(path, 'utf8')); } catch (e) { fail(`cannot read docs JSON: ${e.message}`); }
  const docs = Array.isArray(data) ? data : Array.isArray(data.docs) ? data.docs : null;
  if (!docs) fail('docs JSON must be an array or {"docs": [...]}');
  return docs;
}

function loadIndex(path) {
  let data;
  try { data = JSON.parse(readFileSync(path, 'utf8')); } catch (e) { fail(`cannot read index JSON: ${e.message}`); }
  try { return VectorIndex.fromJSON(data); } catch (e) { fail(e.message); }
}

function buildIndex(docs, opts = {}) {
  const dim = opts.dim ?? 128;
  const chunk = opts.chunk ? Number(opts.chunk) : null;
  if (chunk !== null && (!Number.isInteger(chunk) || chunk <= 0)) fail('--chunk expects a positive word count');
  const idx = new VectorIndex({ dim, metric: opts.metric || 'cosine', quantize: Boolean(opts.quantize) });
  let n = 0;
  for (const doc of docs) {
    if (doc && typeof doc !== 'object') fail('each doc must be an object with text');
    const id = doc.id ?? `doc-${n + 1}`;
    const text = doc.text ?? '';
    if (chunk) {
      const chunks = chunkText(text, { maxWords: chunk, overlapWords: Math.min(12, Math.floor(chunk / 4)) });
      chunks.forEach((c, i) => {
        idx.add({ id: chunks.length > 1 ? `${id}#${i}` : id, text: c.text, metadata: { ...(doc.metadata || {}), docId: id, chunk: i } });
      });
    } else {
      idx.add({ id, text, metadata: doc.metadata || {} });
    }
    n++;
  }
  return idx;
}

function parseQueryOptions() {
  const k = Number(flag('k', 5));
  if (!Number.isInteger(k) || k <= 0) fail('--k expects a positive integer');
  const alpha = Number(flag('alpha', 0.5));
  if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) fail('--alpha expects a number between 0 and 1');
  const mode = flag('mode', 'hybrid');
  if (!['vector', 'keyword', 'hybrid'].includes(mode)) fail('--mode expects vector, keyword, or hybrid');
  let filter = null;
  const f = flag('filter');
  if (typeof f === 'string') {
    try { filter = JSON.parse(f); } catch { fail('--filter expects JSON like {"type":"note"}'); }
  }
  return { k, alpha, mode, filter, mmr: has('mmr'), mmrLambda: Number(flag('mmr-lambda', 0.7)) };
}

function printResults(results, q) {
  console.log(`\nQuery: ${JSON.stringify(q)}  (${results.length} result${results.length === 1 ? '' : 's'})`);
  results.forEach((r, i) => {
    const bits = [`score ${r.score.toFixed(4)}`];
    if (r.vectorScore) bits.push(`vector ${r.vectorScore.toFixed(3)}`);
    if (r.keywordScore) bits.push(`bm25 ${r.keywordScore.toFixed(3)}`);
    console.log(`${String(i + 1).padStart(2)}. ${r.id}  [${bits.join(' · ')}]`);
    const preview = r.text.length > 150 ? `${r.text.slice(0, 150)}…` : r.text;
    console.log(`    ${preview}`);
  });
  console.log('');
}

function usage() {
  console.log(`hearthvec — local-first hybrid vector search

Usage:
  hearthvec index --input docs.json --out index.json [--dim 128] [--quantize] [--chunk 80] [--metric cosine|dot]
  hearthvec query --index index.json --q "text" [--k 5] [--mode hybrid|vector|keyword] [--alpha 0.5] [--mmr] [--filter '{"type":"note"}'] [--json]
  hearthvec search --docs docs.json --q "text" [--k 5] [--mode ...] [--alpha 0.5] [--quantize] [--dim 128] [--json]
  hearthvec inspect index.json
  hearthvec chunk --input file.txt --words 80 [--overlap 12]

docs.json format: [{"id": "a", "text": "...", "metadata": {"type": "note"}}]
`);
}

if (command === 'index') {
  const input = flag('input');
  const out = flag('out');
  if (typeof input !== 'string' || typeof out !== 'string') fail('index requires --input docs.json --out index.json');
  const docs = loadDocs(input);
  const idx = buildIndex(docs, { dim: Number(flag('dim', 128)), quantize: has('quantize'), metric: flag('metric', 'cosine'), chunk: flag('chunk') });
  writeFileSync(out, JSON.stringify(idx.toJSON()));
  console.log(`wrote ${out}: ${idx.size} items, dim ${idx.dim}${idx.quantize ? ', int8 quantized' : ''}`);
  process.exit(0);
}

if (command === 'query') {
  const idxPath = flag('index');
  const q = flag('q');
  if (typeof idxPath !== 'string' || typeof q !== 'string') fail('query requires --index index.json --q "text"');
  const idx = loadIndex(idxPath);
  const opts = parseQueryOptions();
  let results;
  try { results = idx.search(q, opts); } catch (e) { fail(e.message); }
  if (has('json')) console.log(JSON.stringify({ query: q, mode: opts.mode, results }, null, 2));
  else printResults(results, q);
  process.exit(0);
}

if (command === 'search') {
  const docsPath = flag('docs');
  const q = flag('q');
  if (typeof docsPath !== 'string' || typeof q !== 'string') fail('search requires --docs docs.json --q "text"');
  const idx = buildIndex(loadDocs(docsPath), { dim: Number(flag('dim', 128)), quantize: has('quantize'), metric: flag('metric', 'cosine'), chunk: flag('chunk') });
  const opts = parseQueryOptions();
  let results;
  try { results = idx.search(q, opts); } catch (e) { fail(e.message); }
  if (has('json')) console.log(JSON.stringify({ query: q, mode: opts.mode, results }, null, 2));
  else printResults(results, q);
  process.exit(0);
}

if (command === 'inspect') {
  const idxPath = rest.find((a) => !a.startsWith('--'));
  if (!idxPath) fail('inspect requires an index JSON path');
  const idx = loadIndex(idxPath);
  const stats = idx.stats();
  if (has('json')) console.log(JSON.stringify(stats, null, 2));
  else {
    console.log(`items: ${stats.size}`);
    console.log(`dimension: ${stats.dim}`);
    console.log(`metric: ${stats.metric}`);
    console.log(`quantized: ${stats.quantized}`);
    console.log(`vocabulary: ${stats.vocabTerms} terms`);
    console.log(`estimated bytes: ${stats.bytesEstimate}`);
  }
  process.exit(0);
}

if (command === 'chunk') {
  const input = flag('input');
  if (typeof input !== 'string') fail('chunk requires --input file.txt');
  let text;
  try { text = readFileSync(input, 'utf8'); } catch (e) { fail(`cannot read ${input}: ${e.message}`); }
  const chunks = chunkText(text, { maxWords: Number(flag('words', 80)), overlapWords: Number(flag('overlap', 12)) });
  if (has('json')) console.log(JSON.stringify(chunks, null, 2));
  else chunks.forEach((c) => console.log(`--- chunk ${c.index} (words ${c.startWord}-${c.endWord})\n${c.text}\n`));
  process.exit(0);
}

if (command === 'help' || argv[0] === '--help' || argv[0] === '-h' || argv.length === 0) {
  usage();
  process.exit(0);
}
fail(`unknown command "${command}". Run "hearthvec --help".`);
