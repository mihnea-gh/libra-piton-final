"""
Prompt knowledge base.

Prompts are the third kind of knowledge base content (alongside facts and
procedures), but they behave differently: they are static text used to
assemble the system prompt directly, never chunked, embedded, or retrieved.
"""

import os

_PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")
PERSONA_PATH = os.path.join(_PROMPTS_DIR, "persona.md")


def load_persona() -> str:
    with open(PERSONA_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()
