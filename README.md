# HearthVec

**Local-first hybrid vector + keyword search in one zero-dependency JavaScript file.** Built for people who want FAISS-style retrieval without a Python/C++ stack: deterministic text embeddings, BM25, hybrid blending, metadata filters, MMR diversity, and a serializable (optionally quantized) index.

[![CI](https://github.com/sbdhkfl/hearthvec/actions/workflows/ci.yml/badge.svg)](https://github.com/sbdhkfl/hearthvec/actions/workflows/ci.yml)
[![Pages](https://github.com/sbdhkfl/hearthvec/actions/workflows/pages.yml/badge.svg)](https://github.com/sbdhkfl/hearthvec/actions/workflows/pages.yml)
[![Live playground](https://img.shields.io/badge/demo-live-ef4444)](https://sbdhkfl.github.io/hearthvec/)

> Part of the **Mag 7 series** — one improved or goal-aligned open-source project per Magnificent Seven company.

---

## Why this exists (Mag 7 analysis: Meta)

Meta's most-watched open-source work is **open AI infrastructure** — models, retrieval, vision, and safety tooling:

| Repository | Stars | What it is | Meta's goal it serves |
| --- | ---: | --- | --- |
| [`facebookresearch/faiss`](https://github.com/facebookresearch/faiss) | ~42.2k | Library for efficient similarity search and clustering of dense vectors | Open retrieval infrastructure |
| [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) | ~55.3k | Promptable image segmentation | Open vision foundation models |
| [`facebookresearch/detectron2`](https://github.com/facebookresearch/detectron2) | ~35.0k | Object detection/segmentation platform | Open vision tooling |
| [`meta-llama/llama`](https://github.com/meta-llama/llama) | ~59.7k | Llama model family | Open-weight LLMs |
| [`meta-llama/PurpleLlama`](https://github.com/meta-llama/PurpleLlama) | ~4.5k | LLM safety evaluation tools | Responsible AI |

**The gap:** `faiss` is brilliant at dense vector search, but it's a C++/Python dependency with no text layer, no BM25, no metadata filtering or MMR out of the box, and no browser story. Meanwhile RAG tutorials glue together FAISS + an embedding API + a separate keyword index + rerankers. HearthVec collapses the **entire local retrieval loop** — hashed text embedding, hybrid scoring, filtering, MMR, quantization and JSON index serialization — into one auditable, dependency-free module that runs in Node ≥20 and in any browser, with **zero external API calls**.

**Also great for Meta's goal:** HearthVec ships with a deterministic `embedText()` so demos, offline tests and air-gapped prototypes work immediately; production users can `add()` real vectors from any embedding provider.

## What it does

- **Deterministic text embeddings** — `embedText(text, dim=128)` hashed bag-of-words, L2-normalized, stable across platforms
- **Vector search** — cosine or dot metric; optional int8 quantization (`--quantize`, `quantize: true`) with per-vector scale in the serialized index
- **Keyword search** — BM25 with document-frequency stats
- **Hybrid search** — min-max normalized blend `alpha * vector + (1 - alpha) * keyword` (query as string or `{ text, vector }`)
- **MMR reranking** — trade relevance for diversity (`--mmr`, `mmrLambda` default 0.7) over the top `max(4k, k)` candidates
- **Metadata filters** — exact values, arrays (membership) or predicate functions; works for vector, keyword and hybrid search
- **Index lifecycle** — `add`, `addMany`, `remove`, `vectorOf`, `size`, `sizeBytesEstimate`, `stats`, `toJSON`, `fromJSON`
- **Chunking** — word-based `chunkText` with overlap
- **CLI** — `index`, `query`, `search`, `inspect`, `chunk`
- **Browser playground** — hybrid search over six built-in docs: <https://sbdhkfl.github.io/hearthvec/>

## Quick start

`docs.json` is an array of `{ "id", "text", "metadata" }`:

```json
[
  { "id": "battery", "text": "Tesla batteries use NMC chemistry with liquid cooling", "metadata": { "type": "note", "tag": ["energy"] } },
  { "id": "america", "text": "Tesla was founded in 2003 in San Carlos, California", "metadata": { "type": "note" } },
  { "id": "ai", "text": "Tesla vehicles run a vision-only neural network on FSD hardware", "metadata": { "type": "paper" } }
]
```

```bash
git clone https://github.com/sbdhkfl/hearthvec
cd hearthvec

node bin/hearthvec.js index --input docs.json --out index.json --quantize
node bin/hearthvec.js query --index index.json --q "liquid cooling battery" --k 2 --mmr
node bin/hearthvec.js query --index index.json --q "california" --mode keyword --filter '{"type":"note"}'
node bin/hearthvec.js search --docs docs.json --q "vision neural network" --mode hybrid --alpha 0.5 --json
node bin/hearthvec.js inspect index.json
node bin/hearthvec.js chunk --input big.txt --words 80 --overlap 12
```

## Library

```js
import {
  VectorIndex, embedText, chunkText, tokenize, cosine, dot, norm,
} from 'hearthvec';

const index = new VectorIndex({ dim: 128, metric: 'cosine', quantize: true });
index.add({ id: 'battery', text: 'Tesla batteries use NMC chemistry with liquid cooling', metadata: { type: 'note' } });
index.add({ id: 'ai', text: 'Tesla vehicles run a vision-only neural network', metadata: { type: 'paper' } });

const hits = index.search('battery cooling', { k: 5, mode: 'hybrid', alpha: 0.5, filter: { type: 'note' }, mmr: true });
const restored = VectorIndex.fromJSON(JSON.parse(JSON.stringify(index.toJSON())));
```

Exports: `tokenize`, `dot`, `norm`, `cosine`, `embedText`, `chunkText`, `VectorIndex`.

Search modes: `hybrid` (default), `vector`, `keyword`. Query may be a string or `{ text, vector }` if you bring your own embedding.

## How it compares

| | HearthVec | `faiss` | typical RAG stack |
| --- | --- | --- | --- |
| Language / deps | JS, 0 deps | C++/Python | Python + many |
| Runs in browser | ✅ | ❌ | ❌ |
| Built-in deterministic text embedder | ✅ | ❌ | ❌ |
| BM25 keyword + hybrid blend | ✅ | ❌ | glue code |
| Metadata filters | ✅ | partial (ID selector) | glue code |
| MMR diversity | ✅ | ❌ | reranker |
| Quantized JSON index | ✅ | binary formats | varies |
| Offline, no API keys | ✅ | ✅ | ❌ |

## Tests

```bash
npm test
# 11 tests passing (node:test)
```

Tests cover tokenization, embedding determinism/unit norm, cosine/dot math, add/addMany/remove, vector vs keyword vs hybrid ordering, metadata filters (exact, array, function), MMR behavior, quantization round-trip, `toJSON`/`fromJSON` restore, chunking, stats and the CLI (`index`, `query`, `search`, `inspect`, `chunk`).

## Honest limitations

- The built-in `embedText` is a **hashed bag-of-words** embedder: it captures lexical similarity, not deep semantics. Two paraphrases with no shared words won't match through the vector channel. For real semantic retrieval, pass your own embeddings to `add({ vector })` and `search({ vector })`.
- Search is an **exact in-memory linear scan** — ideal for thousands to tens of thousands of chunks, not millions. For large corpora, use HearthVec for prototyping or combine with an ANN index.
- Quantization is per-vector symmetric int8; expect small ranking shifts on near-ties.
- `remove()` rebuilds internal maps/stats lazily on the next search; it is O(n) and intended for moderate corpus sizes.
- No disk persistence beyond `toJSON()` → your own file/`localStorage`; no concurrent writers.

## License

MIT © 2026 sbdhkfl. Not affiliated with Meta. "Meta", "Llama" and "FAISS" are names/trademarks of their respective owners.
