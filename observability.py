"""
Observability: structured logging and performance metrics.

Two related concerns live here, both answering "what is this program
actually doing?" - but for two different audiences:

- **Structured logging** writes one JSON object per line to a log file.
  Unlike a human-readable log line, a JSON line can be parsed, filtered,
  and aggregated by a machine without regex-guessing at its shape. The
  console keeps getting plain readable text, since a human is watching it.

- **Performance metrics** time each stage of a turn (retrieval, LLM call,
  tool execution) so slowness can be attributed to a specific stage
  instead of guessed at.

Both are deliberately dependency-free (stdlib `logging` + `time`), and
both are safe to disable via config without touching any calling code.
"""

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

from config import (
    LOG_CONSOLE_LEVEL,
    LOG_FILE_LEVEL,
    LOG_FILE_PATH,
    LOGGING_ENABLED,
)

logger = logging.getLogger(__name__)

# Attributes present on every logging.LogRecord. Anything *not* in this set
# was attached by the caller via `extra={...}`, which is exactly what we want
# to promote into the JSON output as structured fields.
_STANDARD_RECORD_ATTRS = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename",
    "funcName", "levelname", "levelno", "lineno", "module", "msecs",
    "message", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "taskName", "thread", "threadName",
}


class JsonLinesFormatter(logging.Formatter):
    """Formats each log record as a single-line JSON object.

    One JSON object per line ("JSON Lines" / .jsonl) is the standard format
    for machine-readable logs: it stays appendable and streamable like a
    plain text log, while every line is independently parseable. A single
    giant JSON array would need rewriting on every append and couldn't be
    read until complete.
    """

    def format(self, record):
        payload = OrderedDict(
            timestamp=self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            level=record.levelname,
            logger=record.name,
            message=record.getMessage(),
        )

        # Promote caller-supplied `extra={...}` fields to top-level keys, so
        # a query like "all events where stage=retrieval" is a field lookup
        # rather than a regex over prose.
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        # default=str keeps an unexpected non-serializable value (a custom
        # object someone passed in `extra`) from raising inside the logger
        # and taking down the very code it was meant to observe.
        return json.dumps(payload, default=str)


def setup_logging():
    """Configure the root logger: readable text on console, JSON to file.

    Two handlers with two different levels is the point: the console stays
    quiet (warnings and errors only) so it doesn't bury the conversation,
    while the file captures everything at INFO for later analysis.
    """
    if not LOGGING_ENABLED:
        return

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Clearing first makes this function idempotent - calling it twice (in a
    # test, or from a second entry point) won't duplicate every log line.
    root.handlers.clear()

    console = logging.StreamHandler()
    console.setLevel(LOG_CONSOLE_LEVEL)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root.addHandler(console)

    directory = os.path.dirname(LOG_FILE_PATH)
    if directory:
        os.makedirs(directory, exist_ok=True)

    try:
        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
    except OSError as exc:
        # An unwritable log file must never stop the application: observing
        # the program is strictly less important than running it.
        root.warning("Could not open log file %s: %s", LOG_FILE_PATH, exc)
        return

    file_handler.setLevel(LOG_FILE_LEVEL)
    file_handler.setFormatter(JsonLinesFormatter())
    root.addHandler(file_handler)


class PerformanceMetrics:
    """Times named stages and accumulates per-stage statistics for a session.

    Used as a context manager so a stage cannot be left unclosed, and so the
    duration is still recorded (and still logged) when the wrapped code
    raises - a stage that failed after 30 seconds is exactly the measurement
    you most want to keep.
    """

    def __init__(self):
        self.stages = {}
        # Tool calls in one round run on several threads (Phase 16), so the
        # accumulators below are updated concurrently. Read-modify-write on
        # a shared dict is not atomic, so without this lock two threads
        # finishing together could each read count=4 and both write 5,
        # quietly losing a measurement.
        self._lock = threading.Lock()

    @contextmanager
    def measure(self, stage, **fields):
        """Time a block of work, recording and logging it as one event.

        Extra keyword arguments are attached to the emitted log event, which
        is how per-call detail (how many results retrieved, which tool ran,
        how many tokens) ends up queryable alongside the duration.
        """
        start = time.perf_counter()
        failed = False
        try:
            yield
        except Exception:
            failed = True
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            self._record(stage, duration_ms, failed)
            logger.info(
                "stage %s finished in %.1f ms",
                stage,
                duration_ms,
                extra={
                    "event": "stage_completed",
                    "stage": stage,
                    "duration_ms": round(duration_ms, 1),
                    "failed": failed,
                    **fields,
                },
            )

    def _record(self, stage, duration_ms, failed):
        with self._lock:
            stat = self.stages.setdefault(
                stage,
                {"count": 0, "failures": 0, "total_ms": 0.0, "min_ms": None, "max_ms": None},
            )
            stat["count"] += 1
            stat["failures"] += int(failed)
            stat["total_ms"] += duration_ms
            stat["min_ms"] = (
                duration_ms if stat["min_ms"] is None else min(stat["min_ms"], duration_ms)
            )
            stat["max_ms"] = (
                duration_ms if stat["max_ms"] is None else max(stat["max_ms"], duration_ms)
            )

    def get_summary(self):
        """Per-stage {count, failures, avg_ms, min_ms, max_ms, total_ms}.

        Averages alone hide the shape of the data - one 8-second call among
        twenty fast ones barely moves an average but is very visible as a
        max, so both are reported.
        """
        return {
            stage: {
                "count": stat["count"],
                "failures": stat["failures"],
                "avg_ms": round(stat["total_ms"] / stat["count"], 1),
                "min_ms": round(stat["min_ms"], 1),
                "max_ms": round(stat["max_ms"], 1),
                "total_ms": round(stat["total_ms"], 1),
            }
            for stage, stat in self.stages.items()
        }

    def format_summary(self):
        """Render the summary as an aligned table for the CLI."""
        summary = self.get_summary()
        if not summary:
            return "No timings recorded yet."

        # Width follows the longest stage name actually present, so adding a
        # new stage later can never silently break the column alignment.
        width = max(len("stage"), *(len(stage) for stage in summary)) + 2
        header = f"{'stage':<{width}}{'calls':>6}{'avg ms':>10}{'min ms':>10}{'max ms':>10}"
        rows = [
            f"{stage:<{width}}{s['count']:>6}{s['avg_ms']:>10.1f}"
            f"{s['min_ms']:>10.1f}{s['max_ms']:>10.1f}"
            for stage, s in sorted(summary.items())
        ]
        return "\n".join([header, "-" * len(header), *rows])
