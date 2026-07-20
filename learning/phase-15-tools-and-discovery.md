# Phase 15 — Extra Tools (3p) + Dynamic Tool Discovery (3p)

**Goal:** three genuinely useful tools, and an architecture where adding a
fourth means creating a file and nothing else.

**Bonus:** live testing exposed a real model misbehaviour — Llama emitting tool
calls as *plain text* — which is now handled by a recovery fallback.

---

## 1. Which work belongs in a tool?

The useful test isn't "can the model do this?" — it's **"is the model reliably
right, and can you tell when it isn't?"**

Unit conversion is the clearest case. A model asked to convert 2 cups to
millilitres will answer instantly and be *approximately* right — 470, 473, 475.
It won't tell you which. Exact arithmetic with a verifiable answer is exactly
what should be pushed out of the model and into code:

- **deterministic** — same input, same output, every time
- **auditable** — the conversion factor is a number in a file you can check
- **cheap** — 0.0ms of local math instead of tokens spent "reasoning"

So the three new tools are all things that are *arithmetic or lookup*, and the
model keeps the judgement.

### Tool 1 — `convert_units` ([source](../tools/unit_converter_tool.py))

Mass, volume, and temperature conversions.

The core design choice is **a canonical base unit per dimension**:

```python
_MASS_TO_GRAMS = {"mg": 0.001, "g": 1.0, "kg": 1000.0, "oz": 28.349523125, ...}
```

Converting is then always "to base, then out of base":
`value * table[source] / table[target]`. The alternative — a table of every
possible pair — needs *n²* entries and grows quadratically. With a base unit,
adding a new unit is **one line**, and it immediately converts to and from every
existing unit. That's a lot of extensibility for one design decision.

The tool also **refuses** an entire category of request:

```python
raise ValueError(
    "Cannot convert volume to mass ... Converting volume to weight needs "
    "the ingredient's density, which differs per ingredient."
)
```

A cup of flour is ~120g; a cup of honey is ~340g. There is no correct
cups→grams factor without knowing the ingredient. **Refusing with a reason
beats inventing a plausible number** — and because `Agent` feeds tool
exceptions back to the model as tool results, that explanation reaches the
model, which can then ask the user which ingredient it is.

Verified:

```
2 cup = 473.18 ml          350 f = 176.67 c        1 lb = 453.59 g
3 tbsp = 9 tsp             1.5 kg = 3.31 lb
rejected: Cannot convert volume to mass (cup -> g)...
rejected: Unknown unit 'smoot'.
rejected: 'abc' is not a number.
```

### Tool 2 — `scale_recipe` ([source](../tools/recipe_scaler_tool.py))

Rescales an ingredient list between serving counts. Uses `fractions.Fraction`
rather than floats, so `1/3 × 3` is exactly `1` and not `0.9999999999999999`,
and so results can be rendered back as kitchen-friendly fractions (`3/4 cup`
reads better than `0.75 cup`).

Lines with no leading number pass through untouched and marked:

```
salt and pepper to taste (unchanged)
```

Dropping them would silently delete an ingredient — a bad failure mode for
something the user will cook from.

The output also carries a caveat the tool itself can't handle:

> *seasoning, and especially cooking times and pan sizes, do not scale
> linearly*

The tool does the arithmetic; the note makes sure the *limits* of that
arithmetic reach the user rather than being quietly implied.

### Tool 3 — `search_knowledge_base` ([source](../tools/kb_search_tool.py))

This one is conceptually the most interesting, because the app **already** does
retrieval automatically on every turn. Why add a tool for it?

Because automatic retrieval always searches using **the user's raw message**,
and that has a specific blind spot:

> *"What's the exact ratio for the white one made with milk?"*

Searching that literal string is poor — "the white one" means nothing to an
embedding model. But the *model* knows, from the conversation, that this means
béchamel. Given a search tool, it can search for what it actually needs rather
than for what was literally typed.

The two mechanisms are complementary:

| | Automatic retrieval | `search_knowledge_base` tool |
|---|---|---|
| When | Every turn, always | Only when the model chooses |
| Query | User's raw message | Model's own phrasing |
| Cost | Free (already happening) | An extra LLM round trip |
| Best at | Direct questions | Follow-ups, context-dependent references |

Verified live with exactly that scenario — a two-turn conversation where turn 2
says "the white one made with milk". The log confirms the tool fired
(`tool_name: search_knowledge_base`, 2589.6 ms — that duration is the Ollama
embedding call), and the answer came back correctly about béchamel.

## 2. Dynamic tool discovery

Before this phase, `tools/tools.py` held a hand-written list. Two places to
update per tool means one of them eventually gets forgotten.

[`tools/registry.py`](../tools/registry.py) replaces it:

```python
for module_info in pkgutil.iter_modules(package.__path__):
    module = importlib.import_module(f"{__package__}.{name}")
    found = _tools_from_module(module, services)
```

`pkgutil.iter_modules` lists the modules in a package; `importlib` imports them
by name at runtime. Adding a tool is now **creating a file**. There is no list.

### The problem that shaped the design: tools with dependencies

Two of the tools are self-contained — they can be built at import time. But
`search_knowledge_base` needs a live `Retriever`, which doesn't exist until
`main()` has built the knowledge base. A discovery mechanism that only looks
for module-level `Tool` objects **cannot express that tool at all**.

So discovery supports two publication styles:

```python
def _tools_from_module(module, services):
    if hasattr(module, "build_tool"):
        tool = module.build_tool(services)
        return [tool] if tool is not None else []
    return [v for v in vars(module).values() if isinstance(v, Tool)]
```

1. A module-level `Tool` instance — simple tools.
2. A `build_tool(services)` **factory** — tools needing application state.

And `services` is just a dict, passed in from `main.py`:

```python
tools = discover_tools(services={"retriever": retriever})
```

That dict is the dependency-injection seam. A future tool needing, say, the
session store adds one key here — the discovery layer itself never changes.
This is the "Scalability & Extensibility" criterion made concrete rather than
asserted.

**A factory may also return `None`** — meaning *"my dependency isn't available,
don't register me."* Verified:

```
discovery without services: ['convert_units', 'lucky_number', 'scale_recipe']
discovery with a retriever: [... , 'search_knowledge_base']
```

The KB tool simply doesn't exist when there's no retriever, rather than existing
and failing on every call. **Absent beats broken.**

### Three details that keep discovery honest

```python
except Exception as exc:
    logger.error("Skipping tool module '%s': %s", name, exc)
    continue
```
One broken tool file costs you that tool, not the entire assistant.

```python
if tool.name in discovered:
    logger.warning("Duplicate tool name '%s' ... keeping the first.")
```
`Agent` builds a `{name: tool}` dict, so duplicate names would silently
shadow each other. Made loud instead.

```python
tools = [discovered[name] for name in sorted(discovered)]
```
`iter_modules` ordering isn't guaranteed stable. Sorting keeps the tool list —
and therefore the prompt — identical between runs, which matters for both
reproducibility and prompt caching.

## 3. The bug that live testing found

Testing `scale_recipe` end-to-end produced this as the assistant's *answer*:

```
AI: <function*scale_recipe{"from_servings": 4, "ingredients": "200 g flour\n...", "to_servings": 6}</function>
```

The metrics confirmed the diagnosis instantly: **`tool_execution` was absent
from the stats table.** No tool ran. The model had *described* a tool call in
its message text instead of using the API's structured `tool_calls` field, and
the user got raw markup as their answer.

Running it three more times showed it's both **frequent and inconsistent**:

```
<function*scale_recipe{...}</function>
<function(scale_recipe '{...}</function>
<function_scale_recipe {...}</function>
```

Three different syntaxes, none of them a documented format. This is a known
Llama-3.x quirk — the model imitating the *shape* of a function call rather
than using the mechanism.

### The fix: [`tool_call_recovery.py`](../tool_call_recovery.py)

Detect the pattern, extract the intended call, and return it in exactly the
shape the API would have produced — so `Agent` handles recovered and genuine
calls identically:

```python
if not tool_calls:
    recovered = recover_tool_calls(message.get("content"), set(self.tools))
    if recovered:
        tool_calls = recovered
        message = {"role": "assistant", "content": None, "tool_calls": recovered}
```

Note it runs **only when there were no structured tool calls**. Correct
behaviour stays the normal path; this is strictly a fallback.

Three things make it safe rather than a source of new bugs:

**It only recovers *known* tool names.** A message that merely discusses
functions, or names a tool that doesn't exist, is left alone as ordinary text.
This single guard is what stops the parser misfiring on prose.

**Braces are matched by counting depth, not by regex.** The obvious
`\{.*?\}` stops at the first `}` and would truncate any nested object.
`_extract_json_object` counts depth *and* tracks whether it's inside a JSON
string, so a `}` inside a string value can't throw off the count.

**Invalid JSON is refused, not guessed at.** Better to show the user odd text
than to invoke a tool with arguments that were never understood.

The regex needed one fix after the first live round. I had written the
separator class as `[^A-Za-z0-9_]*` — excluding `_` — so `<function_scale_recipe`
parsed the name as `_scale_recipe`, which matched no known tool. Underscore is
now treated as a separator too.

Parser cases, all verified:

| Input | Result |
|---|---|
| `<function*scale_recipe{...}` | recovered |
| `<function(scale_recipe '{...}` | recovered |
| `<function=convert_units>{...}` | recovered |
| `<function_scale_recipe {...}` | recovered |
| `<function scale_recipe {...}` | recovered |
| `"I could use a function to help you."` | no recovery (correct) |
| unknown tool name | no recovery (correct) |
| malformed JSON | no recovery (correct) |
| nested `{...}` objects | recovered intact |
| `}` inside a JSON string | recovered intact |

Live, after the fix — **3 out of 3 runs recovered**:

```
WARNING: Recovered 1 tool call(s) the model emitted as text
AI: To scale this recipe from 4 to 6 servings, you'll need: ...
```

It logs a `WARNING`, not silence. The workaround runs, but you can still see in
`logs/agent.jsonl` how often the model is misbehaving — a workaround that hides
the problem it works around is how you end up not knowing your model degraded.

**The general lesson:** an LLM API's contract is *probabilistic*. It usually
returns what the docs say. Code that only handles the documented shape works
until the day it doesn't — and here "the day it doesn't" was roughly every
other request.

## 4. How it was verified

- **Discovery**: with and without services; opt-out confirmed; duplicate-name
  and broken-module paths exercised.
- **`convert_units`**: 5 correct conversions, 3 rejections with clear messages.
- **`scale_recipe`**: parser checked against 8 quantity formats.
- **Live**: `Convert 350F to celsius and also 2 cups to ml` → **two** tool calls
  in one turn → *"176.67°C and approximately 473 ml."*
- **Live**: the two-turn béchamel conversation → `search_knowledge_base` fired
  with the model's own query.
- **Live**: recovery fallback, 3/3.

## 5. A bug the scaler test caught first

Before the live tests, the scaler mangled two of six lines:

```
1/2 cup milk    ->  1 1/2 /2 cup milk     (wrong)
0.75 l stock    ->  0 l stock             (wrong)
```

Cause: the original regex tried `(?P<whole>\d+)?` first, so `1/2` matched the
`1` as a whole number and stranded `/2` in the ingredient name; `0.75` matched
the `0` and dropped the rest. **Regex alternation is first-match-wins**, so the
alternatives have to be ordered longest-form-first:

```python
r"\d+\s+\d+\s*/\s*\d+"   # mixed number: "1 1/2"
r"|\d+\s*/\s*\d+"        # fraction:     "1/2"
r"|\d*\.\d+"             # decimal:      "0.75"
r"|\d+"                  # integer:      "200"
```

Now correct across all forms, including `.5` and `2 / 3` with spaces.

## 6. What you can play with

- **Add a tool**: drop a file in `tools/` with a function and a `Tool(...)`.
  Restart. It appears in the `Tools loaded:` banner. No list to update.
- Break one deliberately (`raise ImportError` at the top) — everything else
  still loads.
- Give two tools the same `name` and watch the duplicate warning.
- `grep tool_calls_recovered logs/agent.jsonl` to see how often the model
  misbehaves in your own sessions.

## What's next

Phase 16: **Multi-step Tool Reasoning + Parallel Tool Execution**. The agent
currently allows exactly *one* round of tool calls per turn — so a question
needing the output of tool A to decide the input to tool B cannot be answered.
Next phase replaces the single round with a bounded loop, and runs tools within
a round concurrently.
