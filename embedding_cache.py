"""
Persistent embedding cache.

Embedding the same text with the same model always produces the same
vector, so re-computing it on every startup is pure waste - the knowledge
base only changes when someone edits a file under knowledge/.

This module stores computed vectors in a plain JSON file on disk, keyed by
a hash of (model name + exact text). Any change to either the text or the
configured model produces a different key, so a stale vector can never be
served for edited content - a new key simply misses the cache and gets
computed fresh.

The cache is deliberately a dumb, self-contained key/value store: it knows
nothing about facts, procedures, or registries. That keeps it reusable for
query embeddings too, not just knowledge base entries.
"""

import hashlib
import json
import logging
import os

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """A JSON-file-backed {hash: vector} store, loaded once and flushed on save()."""

    def __init__(self, path, enabled=True):
        self.path = path
        self.enabled = enabled
        self.entries = {}
        # Tracks whether anything new was added since the last save, so
        # save() can skip rewriting a multi-megabyte file when nothing
        # actually changed (the common case once the KB is stable).
        self._dirty = False
        self.hits = 0
        self.misses = 0

        if self.enabled:
            self._load()

    def _load(self):
        """Read the cache file, tolerating every way it can be unusable.

        A missing file is the normal first-run case. A corrupt or
        unreadable one is treated identically: log it and start empty.
        A cache is an optimization - it must never be able to stop the
        application from starting.
        """
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.info("No embedding cache at %s yet - starting empty.", self.path)
            return
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unusable embedding cache %s: %s", self.path, exc)
            return

        if isinstance(data, dict):
            self.entries = data
            logger.info("Loaded %d cached embeddings from %s", len(data), self.path)
        else:
            logger.warning("Embedding cache %s has an unexpected shape - ignoring.", self.path)

    @staticmethod
    def make_key(model, text):
        """Hash (model, text) into a short, stable cache key.

        The null byte separator prevents two different (model, text) pairs
        from ever concatenating into the same string.
        """
        raw = f"{model}\0{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, model, text):
        """Return a cached vector for this (model, text), or None on a miss."""
        if not self.enabled:
            return None

        vector = self.entries.get(self.make_key(model, text))
        if vector is None:
            self.misses += 1
        else:
            self.hits += 1
        return vector

    def put(self, model, text, vector):
        if not self.enabled:
            return

        self.entries[self.make_key(model, text)] = vector
        self._dirty = True

    def save(self):
        """Flush new entries to disk, atomically.

        Written to a temporary file first and then moved into place, so an
        interruption mid-write leaves the previous good cache intact rather
        than a half-written file that would fail to parse next run.
        """
        if not self.enabled or not self._dirty:
            return

        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        temp_path = f"{self.path}.tmp"
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.entries, f)
            os.replace(temp_path, self.path)
        except OSError as exc:
            logger.warning("Could not write embedding cache to %s: %s", self.path, exc)
            return

        self._dirty = False
        logger.info("Saved %d embeddings to %s", len(self.entries), self.path)

    def get_summary(self):
        """Hit/miss counters for this run - useful to prove the cache works."""
        lookups = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "cached_vectors": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / lookups) if lookups else 0.0,
        }
