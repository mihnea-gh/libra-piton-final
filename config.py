"""
Application configuration.

This module contains all configurable settings used by the AI agent.

Two separate providers are used on purpose:
- Chat/completions go to Groq (cloud, fast Llama 70B inference).
- Embeddings go to a local Ollama instance (no per-token cost, keeps
  the knowledge base indexing free to re-run as often as needed).

Future exercises may extend this file with:
- Prompt templates
- Logging configuration
"""

# --- Groq chat model -------------------------------------------------------
# Paste your Groq API key below. Get one at https://console.groq.com/keys
# NOTE: this is a real secret sitting in plain text by design (a deliberate,
# simpler alternative to a .env file for this project) - don't commit this
# file or share it with the real key filled in.
GROQ_API_KEY = ""
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_CHAT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

# --- Ollama embeddings model -------------------------------------------------
EMBEDDINGS_MODEL = "bge-m3:latest"
EMBEDDINGS_ENDPOINT = "http://localhost:11434/api/embed"

# --- Cost estimation ---------------------------------------------------------
# Static pricing table, since Groq's API responses include token counts but
# not their dollar cost. Verify current rates at https://groq.com/pricing
# before relying on these numbers for anything beyond a rough estimate.
GROQ_PRICING = {
    "llama-3.3-70b-versatile": {
        "input_per_million_tokens": 0.59,
        "output_per_million_tokens": 0.79,
    }
}

# --- Retrieval -------------------------------------------------------------
# How many candidate knowledge base entries semantic_search returns before
# filtering, and how similar (cosine similarity, 0-1) an entry must be to the
# user's question to actually be considered relevant enough to inject.
RETRIEVAL_TOP_K = 3
MIN_SIMILARITY_THRESHOLD = 0.5

# --- Context recycling -------------------------------------------------------
# Self-imposed conversation history budget, in (estimated) tokens. This is
# deliberately much smaller than llama-3.3-70b-versatile's actual context
# window (128k tokens) - it exists to keep per-request cost and latency
# bounded regardless of how long a conversation runs, not because the model
# would otherwise overflow.
CONTEXT_TOKEN_LIMIT = 6000

# --- Fallback strategy -------------------------------------------------------
# Shown to the user, in Chef Basil's own voice, whenever the Groq API call
# itself fails (network error, bad key, rate limit, server error) - never a
# raw stack trace. The real exception is still logged to the console for
# debugging; this is only what the user sees.
FALLBACK_LLM_ERROR = (
    "Whoops, my kitchen line to the recipe brain seems to be down right now "
    "- I can't reach my usual know-how at the moment. Please try asking "
    "again in a moment!"
)
