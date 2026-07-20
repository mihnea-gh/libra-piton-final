import requests

from config import EMBEDDINGS_MODEL, EMBEDDINGS_ENDPOINT
from errors import EmbeddingsUnavailableError

REQUEST_TIMEOUT_SECONDS = 30


class EmbeddingsClient:
    def get_embedding(self, text: str) -> list[float]:
        try:
            response = requests.post(
                EMBEDDINGS_ENDPOINT,
                json={
                    "model": EMBEDDINGS_MODEL,
                    "input": text
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.Timeout as exc:
            raise EmbeddingsUnavailableError(
                "Ollama embeddings request timed out."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise EmbeddingsUnavailableError(
                "Could not connect to Ollama - is it running (`ollama serve`)?"
            ) from exc

        if not response.ok:
            raise EmbeddingsUnavailableError(
                f"Ollama embeddings request failed (status {response.status_code}): "
                f"{response.text}"
            )

        return response.json()["embeddings"][0]

    def cosine_similarity(self, vec1: list[float], vec2: list[float]) -> float:
        """
        Computes the cosine similarity between two embedding vectors.

        Returns a float in the range [-1, 1]:
        1.0 - vectors are semantically identical
        0.0 - vectors are unrelated
        -1.0 - vectors are semantically opposite

        General interpretation:
        > 0.9      very similar
        0.7 - 0.9  similar
        0.5 - 0.7  somewhat related
        < 0.5      likely unrelated

        """
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = sum(a ** 2 for a in vec1) ** 0.5
        magnitude2 = sum(b ** 2 for b in vec2) ** 0.5
        return dot_product / (magnitude1 * magnitude2)
    
    def semantic_search(
        self, user_question: str, entries: list[dict], top_k: int = 3
    ) -> list[dict]:
        """
        Ranks knowledge base entries by semantic similarity to a question.

        `entries` is any list of dicts shaped like registry entries, each
        carrying an "embedding" vector (see KnowledgeRegistry.build_embeddings)
        - it works identically over Facts or Procedures, since neither this
        method nor cosine_similarity knows or cares which one it's looking at.

        Returns the top_k entries (each with a "score" key added), sorted by
        descending similarity. This method only ranks - deciding what counts
        as "relevant enough" to actually use is left to the caller.
        """
        question_embedding = self.get_embedding(user_question)

        scored_entries = [
            {**entry, "score": self.cosine_similarity(question_embedding, entry["embedding"])}
            for entry in entries
        ]
        scored_entries.sort(key=lambda entry: entry["score"], reverse=True)

        return scored_entries[:top_k]
