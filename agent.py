"""Core agent orchestration.
The agent coordinates communication between
the conversation context and the language model."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from config import (
    FALLBACK_LLM_ERROR,
    FALLBACK_RATE_LIMIT,
    FALLBACK_TOOL_LOOP,
    MAX_TOOL_ITERATIONS,
    MAX_TOOL_WORKERS,
    TOOL_PARALLEL_ENABLED,
)
from errors import LLMUnavailableError, RateLimitError, ToolCallValidationError
from observability import PerformanceMetrics
from token_tracker import TokenUsageTracker
from tool_call_recovery import recover_tool_calls

logger = logging.getLogger(__name__)


class Agent:
    """Orchestrates one conversation turn: retrieval, the LLM call(s),
    tool execution, and token tracking, all in terms of the injected
    llm_client/context/tools/retriever/token_tracker collaborators."""

    def __init__(
        self,
        llm_client,
        context,
        tools=None,
        retriever=None,
        token_tracker=None,
        metrics=None,
    ):
        self.llm_client = llm_client
        self.context = context
        self.tools = {tool.name: tool for tool in tools} if tools else {}
        self.retriever = retriever
        self.token_tracker = token_tracker or TokenUsageTracker()
        self.metrics = metrics or PerformanceMetrics()

    def _call_llm(self, stage, iteration=None, **kwargs):
        """Make one timed, logged LLM call and record its token usage.

        Every LLM call in a turn - each round of the tool loop, plus the
        final tools-withheld call - needs identical timing, logging, and
        token bookkeeping, so it lives here once and can't drift apart
        between call sites.

        `iteration` is logged rather than forwarded to the API; **kwargs is
        reserved for real request options such as `tools`.
        """
        with self.metrics.measure(stage, iteration=iteration):
            response = self.llm_client.generate_response(
                self.context.get_history(), **kwargs
            )

        usage = response.get("usage") or {}
        self.token_tracker.record(usage)
        logger.info(
            "llm call complete (%s)",
            stage,
            extra={
                "event": "llm_call",
                "stage": stage,
                "iteration": iteration,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            },
        )
        return response

    def _execute_tool_call(self, tool_call):
        """Run one tool call and return its result as a tool message.

        Never raises: every failure mode - unknown tool, unparseable
        arguments, an exception inside the tool - is turned into a tool
        result describing what went wrong. The model reads that like any
        other result and can correct itself (retry with a valid unit, say)
        or explain the problem to the user. An exception escaping here would
        instead kill the whole turn over one bad call.
        """
        tool_name = tool_call["function"]["name"]
        tool_id = tool_call["id"]

        def as_message(content):
            return {"role": "tool", "tool_call_id": tool_id, "content": str(content)}

        tool = self.tools.get(tool_name)
        if not tool:
            logger.warning(
                "Model requested unknown tool '%s'",
                tool_name,
                extra={"event": "tool_not_found", "tool_name": tool_name},
            )
            return as_message(f"Tool '{tool_name}' not found")

        try:
            # Groq (OpenAI-compatible) returns arguments as a JSON string,
            # not a dict, so it must be parsed before being unpacked.
            arguments = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError as exc:
            logger.error(
                "Tool '%s' had unparseable arguments: %s",
                tool_name,
                exc,
                extra={"event": "tool_bad_arguments", "tool_name": tool_name},
            )
            return as_message(f"Tool '{tool_name}' was called with invalid JSON arguments: {exc}")

        logger.info(
            "tool call: %s(%s)",
            tool_name,
            ", ".join(f"{k}={v!r}" for k, v in arguments.items()),
            extra={
                "event": "tool_call",
                "tool_name": tool_name,
                "arguments": arguments,
            },
        )

        try:
            with self.metrics.measure("tool_execution", tool_name=tool_name):
                result = tool.callback(**arguments)
        except TypeError as exc:
            # Raised when the model invents an argument name or omits a
            # required one - worth distinguishing, since the fix is for the
            # model to re-read the tool's schema and call it correctly.
            logger.error(
                "Tool '%s' called with wrong arguments: %s",
                tool_name,
                exc,
                extra={"event": "tool_bad_arguments", "tool_name": tool_name},
            )
            return as_message(f"Tool '{tool_name}' was called incorrectly: {exc}")
        except Exception as exc:
            # A single misbehaving tool shouldn't be able to crash the whole
            # conversation - report the failure back to the model as a tool
            # result, same as any other answer.
            logger.error(
                "Tool '%s' raised an error: %s",
                tool_name,
                exc,
                extra={"event": "tool_failed", "tool_name": tool_name},
            )
            return as_message(f"Tool '{tool_name}' failed: {exc}")

        # Results can be long (a whole recipe chunk), so the readable log
        # line is truncated while the structured field keeps the full text
        # for anyone reconstructing the turn from logs/agent.jsonl.
        text = str(result)
        logger.info(
            "tool result: %s -> %s",
            tool_name,
            text[:200] + ("..." if len(text) > 200 else ""),
            extra={"event": "tool_result", "tool_name": tool_name, "result": text},
        )
        return as_message(result)

    def _handle_tool_calls(self, tool_calls):
        """Run every tool call the model requested, concurrently when useful.

        Tools requested in the same round are independent by construction -
        the model chose them all before seeing any of their results - so
        running them at the same time is safe. It's also worthwhile: tool
        time here is dominated by waiting on I/O (searching the knowledge
        base calls Ollama), and threads overlap waiting well even though
        Python's GIL prevents them overlapping computation.

        Results are returned in the original request order regardless of
        which finished first, because each tool message must line up with
        the tool_call_id it answers.
        """
        if len(tool_calls) < 2 or not TOOL_PARALLEL_ENABLED:
            # A thread pool for a single call is pure overhead.
            return [self._execute_tool_call(tc) for tc in tool_calls]

        workers = min(len(tool_calls), MAX_TOOL_WORKERS)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # .map preserves input order in its output.
            return list(pool.map(self._execute_tool_call, tool_calls))

    def process_message(self, user_message):
        with self.metrics.measure("turn_total"):
            answer = self._process_message(user_message)

        # Logged here, at the single exit point, rather than next to the
        # successful return inside the loop. Every path out of a turn - a
        # normal answer, a rate-limit fallback, an exhausted tool budget -
        # passes through this line, so the log can never end up with a
        # question that has no recorded answer.
        logger.info(
            "assistant answer: %s",
            answer,
            extra={"event": "assistant_message", "text": answer},
        )
        return answer

    def _process_message(self, user_message):
        # The question is logged before anything is done with it, so the log
        # shows what was asked even if the turn later fails completely.
        logger.info(
            "user question: %s",
            user_message,
            extra={"event": "user_message", "text": user_message},
        )

        if self.retriever:
            with self.metrics.measure("retrieval"):
                retrieved_entries = self.retriever.search(user_message)
            logger.info(
                "retrieved %d entries",
                len(retrieved_entries),
                extra={
                    "event": "retrieval",
                    "result_count": len(retrieved_entries),
                    # Logging ids and scores (not the full chunk text) keeps
                    # the log line small while still making it possible to
                    # answer "why did it answer that?" after the fact.
                    "top_ids": [e["id"] for e in retrieved_entries],
                    "top_scores": [round(e["score"], 3) for e in retrieved_entries],
                },
            )
            self.context.refresh_system_prompt(retrieved_entries)

        self.context.add_message({
            "role": "user",
            "content": user_message
        })

        return self._run_tool_loop()

    def _extract_tool_calls(self, message):
        """Get this message's tool calls, repairing text-leaked ones.

        Returns (tool_calls, message) - the message is returned too because
        a recovered call means rewriting it into the shape the API should
        have produced, so that everything downstream (and the saved
        conversation) sees one consistent format.
        """
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            return tool_calls, message

        recovered = recover_tool_calls(message.get("content"), set(self.tools))
        if not recovered:
            return [], message

        return recovered, {
            "role": "assistant",
            "content": None,
            "tool_calls": recovered,
        }

    def _run_tool_loop(self):
        """Let the model call tools repeatedly until it can answer.

        One round is: ask the model -> if it wants tools, run them and feed
        the results back -> ask again. Looping (instead of allowing a single
        round) is what enables *chained* reasoning, where the arguments to
        one tool depend on another tool's output - for example searching the
        knowledge base for a recipe and then scaling the ingredients it
        returned. With only one round, the model can't see the search result
        before it has to decide what to scale.

        The loop is bounded by MAX_TOOL_ITERATIONS: every round costs a real
        API call, so a model stuck requesting tools in a cycle must not be
        able to spend indefinitely.
        """
        for iteration in range(1, MAX_TOOL_ITERATIONS + 1):
            was_rejected = False

            try:
                response = self._call_llm(
                    "llm_call", iteration=iteration, tools=list(self.tools.values())
                )
                message = response["choices"][0]["message"]
            except ToolCallValidationError as exc:
                # The API rejected the model's tool call before running it,
                # but handed back the attempted call. It's usually a small
                # type slip (a quoted number), and the same recovery parser
                # used for text-leaked calls can read it - so the turn can
                # continue instead of failing.
                logger.warning(
                    "Recovering a tool call the API rejected: %s",
                    exc,
                    extra={"event": "tool_call_rejected", "iteration": iteration},
                )
                message = {"role": "assistant", "content": exc.failed_generation}
                was_rejected = True
            except RateLimitError as exc:
                return self._fail(
                    self._rate_limit_message(exc), "LLM rate limited: %s", exc
                )
            except LLMUnavailableError as exc:
                return self._fail(FALLBACK_LLM_ERROR, "LLM call failed: %s", exc)

            tool_calls, message = self._extract_tool_calls(message)

            if not tool_calls and was_rejected:
                # Recovery didn't work on the rejected call. Its raw text is
                # API error debris, not an answer, so it must not be shown or
                # added to the conversation - ask again without tools instead.
                return self._answer_without_tools("unrecoverable rejected tool call")

            self.context.add_message(message)

            if not tool_calls:
                return message.get("content", "")

            logger.info(
                "executing %d tool call(s), round %d",
                len(tool_calls),
                iteration,
                extra={
                    "event": "tool_round",
                    "iteration": iteration,
                    "tool_names": [tc["function"]["name"] for tc in tool_calls],
                },
            )

            for result in self._handle_tool_calls(tool_calls):
                self.context.add_message(result)

        return self._answer_without_tools("tool iteration limit reached")

    def _answer_without_tools(self, reason):
        """Force a plain answer by asking again with the tools withheld.

        This is the shared recovery path for "the tool machinery isn't
        working out": the budget ran out, or a rejected call couldn't be
        recovered. With no tools offered, the model can't request anything
        and has to answer in plain language from whatever it already
        gathered - which is usually enough. The canned message is only
        reached if even this call fails.
        """
        logger.warning(
            "answering without tools: %s",
            reason,
            extra={
                "event": "answering_without_tools",
                "reason": reason,
                "limit": MAX_TOOL_ITERATIONS,
            },
        )

        try:
            response = self._call_llm("llm_final")
        except LLMUnavailableError as exc:
            return self._fail(FALLBACK_TOOL_LOOP, "Final LLM call failed: %s", exc)

        message = response["choices"][0]["message"]
        self.context.add_message(message)
        return message.get("content", "") or FALLBACK_TOOL_LOOP

    @staticmethod
    def _rate_limit_message(exc):
        """Fill in the wait time when the provider told us one."""
        if exc.retry_after:
            wait = f" Give me about {round(exc.retry_after)} seconds."
        else:
            wait = " Try again in a minute or two."
        return FALLBACK_RATE_LIMIT.format(wait=wait)

    def _fail(self, fallback_message, log_format, exc):
        """Record a failed turn and answer with a fallback, in the persona.

        The fallback is appended to the conversation like any other reply so
        the history stays coherent - a user message with no assistant reply
        after it would confuse the model on the following turn.
        """
        logger.error(log_format, exc, extra={"event": "llm_unavailable"})
        self.context.add_message({"role": "assistant", "content": fallback_message})
        return fallback_message
