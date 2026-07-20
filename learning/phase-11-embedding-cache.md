# Phase 11 — Embedding Cache (2p)

**Goal:** stop re-computing the same embedding vectors on every single startup.

**Result:** knowledge base startup went from **103.02s → 0.036s** (~2,900x faster).

---

## 1. The problem, stated precisely

Before this phase, `bootstrap.py` did this on every run:

```python
facts_registry.build_embeddings(embeddings_client)      # 12 HTTP calls to Ollama
procedures_registry.build_embeddings(embeddings_client) # 14 HTTP calls to Ollama
```

26 network round-trips, every time, to compute vectors that **were identical
to last run's vectors**. Nothing about `knowledge/facts/facts.json` changed
between runs, so nothing about its embeddings could change either.

The key insight that makes caching correct here:

> **Embedding is a pure function.** The same text, through the same model,
> always produces the same vector. There is no randomness, no timestamp, no
> per-call state.

Anything that is a pure function of its inputs can be cached safely and
indefinitely — you only need to be sure the cache key captures *all* the
inputs. Here the inputs are exactly two: the **text** and the **model name**.

## 2. The design — a dumb key/value store

New file: [`embedding_cache.py`](../embedding_cache.py).

I deliberately kept it ignorant of everything else in the project. It does not
know what a fact is, what a procedure is, or that a `Retriever` exists. It only
knows: *"give me a model and a text, I'll give you back a vector or `None`."*

That matters because it makes the cache reusable for **query** embeddings too —
when you ask the same question in two different sessions, the second one costs
nothing. If I had built the cache into `KnowledgeRegistry` instead, it would
only ever have served knowledge base entries.

### The cache key

```python
@staticmethod
def make_key(model, text):
    raw = f"{model}\0{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
```

Three things to understand here:

**Why hash at all instead of using the text as the key?** Two reasons: JSON
object keys have to be strings (a 4KB procedure chunk as a key is unwieldy and
bloats the file), and a fixed-length 64-character key keeps lookups uniform.

**Why include the model name?** Because `bge-m3` and some future
`nomic-embed-text` produce completely different vectors for the same sentence,
and they aren't even the same length (1024 vs 768 dimensions). If the model
name weren't in the key, switching `EMBEDDINGS_MODEL` in `config.py` would
silently serve you the *old* model's vectors, and cosine similarity would
either crash or return nonsense. With the model in the key, changing models
just produces cache misses — which is exactly the correct behavior.

**Why the `\0` separator?** Without it, `("bge", "m3-hello")` and
`("bge-m3", "hello")` would both concatenate to `"bge-m3-hello"` and collide.
A null byte can't appear in either input, so it's an unambiguous boundary.
This is a small thing, but it's the kind of detail a code reviewer looks for.

### Cache invalidation — the part people usually get wrong

There is **no explicit invalidation logic** in this cache, and that's on
purpose. Look at what happens when you edit a recipe:

```
"Roast at 200°C"  →  key a3f8b2...  →  cached vector
"Roast at 220°C"  →  key 9c1e77...  →  MISS, computed fresh
```

Changing the text changes the hash, which changes the key, which is
automatically a miss. **A stale vector can never be served for edited
content**, because edited content is a different key entirely. The old entry
just sits there unused (harmless — it's a few KB), and gets naturally reused
if you ever revert the edit.

This is called *content-addressed* caching, and it's why you don't need
timestamps, file-modification checks, or a "clear cache" button.

Verified:

```
same text  -> same key:  True
edited text -> new key:  True
other model -> new key:  True
```

## 3. Wiring it in

**[`config.py`](../config.py)** — two new settings:

```python
EMBEDDINGS_CACHE_ENABLED = True
EMBEDDINGS_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".cache", "embeddings.json"
)
```

The path is built from `__file__` rather than being a relative string, so the
cache lands next to the source no matter which directory you run `python
main.py` from.

**[`embeddings_client.py`](../embeddings_client.py)** — `EmbeddingsClient` grew
an `__init__` that takes an optional cache, and `get_embedding` now checks it
first:

```python
def get_embedding(self, text):
    cached = self.cache.get(EMBEDDINGS_MODEL, text)
    if cached is not None:
        return cached          # <- never touches the network
    ...                        # existing HTTP call
    self.cache.put(EMBEDDINGS_MODEL, text, vector)
    return vector
```

Note `if cached is not None` rather than `if cached:`. An empty list is a
falsy value, so `if cached:` would treat a (hypothetical) empty vector as a
miss. Being explicit about `None` means "absent" is the only thing that counts
as a miss.

The `cache` parameter is injectable (`EmbeddingsClient(cache=...)`) — that's
how the degradation test below forces real network calls without touching the
real cache file. Same dependency-injection pattern `Agent` already uses.

**[`bootstrap.py`](../bootstrap.py)** — one `save()` call *after* both
registries are embedded, not after each vector. 26 vectors, one file write.

**[`main.py`](../main.py)** — a second `save()` on exit, so question
embeddings computed during the session persist too, and the startup banner now
reports the split:

```
Knowledge base ready: 12 facts, 14 procedure chunks embedded
(26 from cache, 0 newly computed).
```

**[`.gitignore`](../.gitignore)** — `.cache/` added. The file is 360KB of
machine-generated floats that is always rebuildable from source. Committing it
would be committing a build artifact.

## 4. Writing the file safely

```python
temp_path = f"{self.path}.tmp"
with open(temp_path, "w", encoding="utf-8") as f:
    json.dump(self.entries, f)
os.replace(temp_path, self.path)
```

Why not just write directly to `embeddings.json`? Because `open(path, "w")`
**truncates the file to zero bytes immediately**, before writing anything. If
the process is killed (or the disk fills) during a 360KB write, you're left
with a half-written file that fails to parse on the next run.

Writing to a temp file and then calling `os.replace` — which is atomic on both
Windows and POSIX — means the real cache file is only ever the old complete
version or the new complete version. Never a broken in-between.

There's also a `_dirty` flag: `save()` returns immediately if nothing new was
added, so a warm startup doesn't pointlessly rewrite an unchanged 360KB file.

## 5. Two bugs this phase exposed (and fixed)

Building this surfaced real problems that had nothing to do with caching. This
is normal and worth noticing — measuring a thing tends to reveal how it breaks.

### Bug 1: the 30-second timeout was too short for a cold model

The very first run **crashed** with `EmbeddingsUnavailableError: Ollama
embeddings request timed out.` The cause: Ollama has to load `bge-m3` (~1.1GB)
into RAM on the first request after starting, which took longer than the
30-second `REQUEST_TIMEOUT_SECONDS`.

Raised to 180s, with a comment explaining that this ceiling only ever applies
to that single cold-start call — once warm, requests take milliseconds.

### Bug 2: `bootstrap` crashed the whole app if Ollama died

Every other part of this project degrades gracefully (see Phase 9), but
`build_embeddings` had no error handling at all — an unreachable Ollama took
down startup with a stack trace.

Fixed in [`knowledge/registry.py`](../knowledge/registry.py):

```python
for entry in self.entries:
    try:
        entry["embedding"] = embeddings_client.get_embedding(entry["text"])
    except EmbeddingsUnavailableError as exc:
        logger.warning(...)
        break
```

`break`, not `continue` — if the service is down, the remaining 25 entries are
going to fail identically, and hammering a dead service 25 more times just
makes startup slow *and* broken instead of just degraded.

Entries that never got embedded simply have no `"embedding"` key, so
`semantic_search` was updated to skip them:

```python
for entry in entries
if entry.get("embedding")
```

The elegance here: a fully-unindexed knowledge base returns zero results,
which flows straight into the **"no matching recipe or fact was found"**
fallback that already existed from Phase 9. No new user-facing behavior had to
be written — the degraded path reuses a path that was already correct.

## 6. How it was verified

**Cold vs warm timing:**

| Run | Time | Hits | Misses |
|---|---|---|---|
| Cold (empty cache) | 103.02s | 0 | 26 |
| Warm (cache on disk) | **0.036s** | 26 | 0 |

**Correctness — vectors are genuinely reusable, not just fast:**
sanity-checked that a cached vector is still 1024-dimensional, then ran real
retrieval queries end-to-end off a warm cache:

```
'how do I roast a chicken?'  -> roast_chicken#1 (0.772), #0 (0.709), #2 (0.693)
'what is a bechamel sauce?'  -> mother_sauces#1 (0.649), #3 (0.516), #2 (0.509)
'who won the world cup?'     -> NOTHING (fallback triggers correctly)
```

Identical rankings to pre-cache behavior — the cache is transparent, which is
the whole point.

**Degradation:** pointed the client at a dead port with the cache disabled;
the registry still loaded all 12 facts, logged one warning, embedded zero, and
did not crash.

## 7. What you can play with

- Delete `.cache/embeddings.json` and run again — you'll watch it pay the full
  cold cost once, then be instant forever after.
- Set `EMBEDDINGS_CACHE_ENABLED = False` to compare behavior directly.
- Edit one line in `knowledge/procedures/roast_chicken.md` and re-run: the
  banner will show 25 hits and 1 miss. **Only the chunk you touched is
  re-embedded.** That's content-addressing doing its job — and it's most of
  the way to "Incremental Re-indexing" for free.

## What's next

Phase 12: **Structured Logging + Performance Metrics**. Right now the only way
I could tell you startup took 103 seconds was by wrapping it in a manual
`time.perf_counter()` in a throwaway script. The next phase makes that kind of
measurement a permanent, built-in property of the system — per-stage timings
for retrieval, LLM calls, and tool execution, emitted as structured JSON lines
that can actually be analyzed.
