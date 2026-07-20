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

import os

# --- Groq chat model -------------------------------------------------------
# The API key is read from the GROQ_API_KEY environment variable and is
# deliberately NOT stored in this file.
#
# This file is tracked by git, and a secret written here gets committed and
# pushed the moment anyone runs `git add .` - at which point the key is
# public and must be treated as compromised. An environment variable lives
# outside the repository, so that cannot happen by accident.
#
# Set it before running (see README.md):
#   PowerShell:  $env:GROQ_API_KEY = "gsk_..."
#   bash/zsh:    export GROQ_API_KEY="gsk_..."
#
# Or, more conveniently, put it in a `.env` file next to this one:
#   GROQ_API_KEY=gsk_...
# `.env` is listed in .gitignore, so it cannot be committed. Never write the
# key directly into this file - not even as a default - because this file is
# tracked, and a default is just as public as any other value once pushed.
#
# Get a key at https://console.groq.com/keys


def _load_dotenv(path=None):
    """Read simple KEY=value lines from a .env file, if one exists.

    Deliberately tiny and dependency-free: it handles `KEY=value`,
    `export KEY=value`, blank lines, `#` comments, and surrounding quotes.
    Anything more exotic is out of scope - the goal is a convenient place
    to keep a secret that git ignores, not a configuration language.

    Values already present in the real environment win, so exporting the
    variable still overrides the file.
    """
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    values = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.removeprefix("export ").strip()
                values[key] = value.strip().strip("\"'")
    except OSError:
        # No .env is the normal case when using real environment variables.
        pass
    return values


_dotenv = _load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or _dotenv.get("GROQ_API_KEY", "")
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_CHAT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

MISSING_API_KEY_MESSAGE = (
    "GROQ_API_KEY is not set.\n\n"
    "  PowerShell:  $env:GROQ_API_KEY = \"gsk_...\"\n"
    "  bash/zsh:    export GROQ_API_KEY=\"gsk_...\"\n\n"
    "Get a key at https://console.groq.com/keys - see README.md for details."
)


def check_api_key():
    """Return True if a key is configured, printing guidance if it isn't.

    Checked once at startup so a missing key produces a readable
    explanation immediately, rather than a confusing HTTP 401 several
    seconds later, after the knowledge base has finished loading.
    """
    if GROQ_API_KEY:
        return True
    print(MISSING_API_KEY_MESSAGE)
    return False

# --- Ollama embeddings model -------------------------------------------------
EMBEDDINGS_MODEL = "bge-m3:latest"
EMBEDDINGS_ENDPOINT = "http://localhost:11434/api/embed"

# --- Embedding cache ---------------------------------------------------------
# Embedding is deterministic: the same text through the same model always
# returns the same vector. Caching them on disk means the knowledge base is
# only ever embedded once, instead of on every single startup. Delete this
# file (or set ENABLED to False) to force a full re-embed.
EMBEDDINGS_CACHE_ENABLED = True
EMBEDDINGS_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".cache", "embeddings.json"
)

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

# --- LLM retries -------------------------------------------------------------
# Rate limits and server errors are usually transient, so one or two quick
# retries turn many failed turns into successful ones. The wait ceiling exists
# because a user staring at a spinner is worse than an honest "try again
# later" - if the quota resets in 10 minutes, don't block for 10 minutes.
LLM_MAX_RETRIES = 2
LLM_MAX_RETRY_WAIT_SECONDS = 8

# --- Tool execution ----------------------------------------------------------
# How many rounds of "model asks for tools -> tools run -> model sees results"
# a single user message may trigger. This bound is what turns a potentially
# infinite agent loop into one that always terminates: each round costs an API
# call, so an unbounded loop could spend money forever if the model got stuck
# requesting tools in a cycle. Five is comfortably above what any realistic
# question here needs (the deepest genuine chain is search -> scale, i.e. 2).
MAX_TOOL_ITERATIONS = 5

# When the model requests several tools at once, run them concurrently.
# Worth it because tool time is dominated by waiting on I/O (the knowledge
# base search calls Ollama), and threads overlap waiting perfectly well.
TOOL_PARALLEL_ENABLED = True
MAX_TOOL_WORKERS = 4

# --- Sessions ----------------------------------------------------------------
# One JSON file per saved conversation. Kept next to the source (not in a
# temp dir) so conversations survive reboots and are easy to find by hand.
SESSIONS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "sessions"
)

# --- Web server ---------------------------------------------------------------
# 127.0.0.1, not 0.0.0.0, on purpose: the API has no authentication and the
# Groq key is spent by anyone who can reach it, so it must stay reachable only
# from this machine. Binding to 0.0.0.0 would expose it to the whole network.
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000

# --- Observability -----------------------------------------------------------
# Two levels on purpose: the console shows only what a human needs to see
# mid-conversation (warnings and errors), while the file records everything
# at INFO as structured JSON for later analysis. Raise LOG_CONSOLE_LEVEL to
# "ERROR" for a quieter session, or lower it to "INFO" to watch every stage
# happen live.
LOGGING_ENABLED = True
LOG_CONSOLE_LEVEL = "WARNING"
LOG_FILE_LEVEL = "INFO"
LOG_FILE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs", "agent.jsonl"
)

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

# Shown when the provider is rate limiting us. Kept separate from the generic
# outage message because the advice is genuinely different: this isn't broken,
# it's throttled, and the user needs to know roughly how long to wait rather
# than being told to "try again in a moment" when the quota resets in an hour.
FALLBACK_RATE_LIMIT = (
    "Phew - I've been cooking a bit too fast and hit my usage limit with the "
    "recipe brain.{wait} Nothing is broken; I just need to let the stove cool "
    "down before the next order."
)

# Used when the model keeps asking for tools past MAX_TOOL_ITERATIONS. Rather
# than looping forever or dumping a raw error, the agent asks once more with
# the tools withheld, which forces a plain-language answer from whatever it
# has gathered so far. This message is only reached if even that fails.
FALLBACK_TOOL_LOOP = (
    "I got a bit tangled up going back and forth in the pantry there and "
    "couldn't finish that properly. Could you try asking me in a simpler way?"
)
