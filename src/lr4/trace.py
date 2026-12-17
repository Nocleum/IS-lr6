from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from .common import append_jsonl, json_dump, utc_now


class EpisodeTrace:
    """Durable local episode journal mirrored to one hierarchical MLflow trace.

    The root MLflow span is opened when the episode starts and remains the
    active span until ``finish``. Every event emitted by ``add`` is therefore
    recorded as a child span of the same episode trace.
    """

    def __init__(self, path: str | Path, episode_id: str, mode: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path = self.path.with_suffix(".jsonl")
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path.touch(exist_ok=True)

        self.episode_id = str(episode_id)
        self.mode = str(mode)
        self.started = time.perf_counter()
        self.events: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self._finished = False

        self._mlflow = None
        self._root_span_cm = None
        self._root_span = None
        self._start_mlflow_root()

        self.add({
            "type": "episode_trace_resume" if self.events_path.stat().st_size else "episode_trace_start",
            "episode_id": self.episode_id,
            "mode": self.mode,
        })

    def _start_mlflow_root(self) -> None:
        """Start one episode-level root span and keep its context active."""
        try:
            import mlflow

            start_span = getattr(mlflow, "start_span", None)
            if start_span is None:
                return

            self._mlflow = mlflow
            self._root_span_cm = start_span(
                name=self.episode_id,
                span_type="AGENT",
            )
            # Keep the context manager entered across all add() calls. Child
            # start_span() calls then inherit this active root automatically.
            self._root_span = self._root_span_cm.__enter__()
            if hasattr(self._root_span, "set_inputs"):
                self._root_span.set_inputs({
                    "episode_id": self.episode_id,
                    "mode": self.mode,
                })
        except Exception:
            # Observability must never prevent an episode from running. In this
            # case we skip MLflow spans rather than emit unrelated root traces.
            self._mlflow = None
            self._root_span_cm = None
            self._root_span = None

    def add(self, event: dict):
        if self._finished:
            raise RuntimeError("Cannot append an event to a finished EpisodeTrace")

        event = {"timestamp": utc_now(), **event}
        self.events.append(event)

        # Keep the local journal durable before attempting MLflow export.
        append_jsonl(self.events_path, event)

        # Put the user request and episode metadata on the root span as well
        # as retaining the complete message history on each model-call span.
        if event.get("type") == "episode_start" and self._root_span is not None:
            try:
                if hasattr(self._root_span, "set_inputs"):
                    self._root_span.set_inputs({
                        "episode_id": self.episode_id,
                        "mode": self.mode,
                        "query": event.get("query"),
                        "model": event.get("model"),
                    })
            except Exception:
                pass

        self._emit_mlflow(event)

    @staticmethod
    def _span_type(event_type: str) -> str:
        if event_type in {"model_call", "model_call_error", "model_call_rejected"}:
            return "LLM"
        if event_type in {"tool_call", "fault_runtime_summary"}:
            return "TOOL"
        return "CHAIN"

    def _emit_mlflow(self, event: dict) -> None:
        """Emit one child span beneath the active episode root."""
        if self._mlflow is None or self._root_span is None:
            return

        try:
            kind = str(event.get("type", "event"))
            span_type = self._span_type(kind)
            name = (
                f"tool_call: {event.get('tool')}"
                if kind == "tool_call"
                else f"model_call ({event.get('kind', 'unknown')})"
                if kind in {"model_call", "model_call_error", "model_call_rejected"}
                else kind
            )

            # The root context is still active here, so this is a child span
            # and not a separate trace.
            with self._mlflow.start_span(name=name, span_type=span_type) as span:
                payload = dict(event)
                if hasattr(span, "set_inputs"):
                    span.set_inputs({"event": payload})
                if hasattr(span, "set_outputs"):
                    output = {
                        "response_text": event.get("response_text"),
                        "result": event.get("result", event.get("output")),
                        "error": event.get("error"),
                        "tool_calls": event.get("tool_calls"),
                        "success": event.get("error") is None,
                    }
                    # Remove empty fields but keep explicit False values.
                    span.set_outputs({k: v for k, v in output.items() if v is not None})
                if hasattr(span, "set_attributes"):
                    attrs = {
                        f"event.{key}": str(value)[:8000]
                        for key, value in event.items()
                        if key not in {"input_messages"}
                    }
                    span.set_attributes(attrs)
        except Exception:
            # The already-written JSONL event remains the source of truth.
            # Never make agent execution depend on MLflow availability.
            return

    def finish(self, summary: dict):
        if self._finished:
            return self.summary

        self.summary = {
            "episode_id": self.episode_id,
            "mode": self.mode,
            "duration_s": time.perf_counter() - self.started,
            "events": self.events,
            "summary": summary,
        }

        try:
            json_dump(self.summary, self.path)
        finally:
            # Closing the root span commits the complete trace (root + all
            # model/tool/chain children) to MLflow.
            try:
                if self._root_span is not None:
                    if hasattr(self._root_span, "set_outputs"):
                        self._root_span.set_outputs({
                            "final_answer": summary.get("final_answer"),
                            "failure_reason": summary.get("failure_reason"),
                            "summary": summary,
                            "duration_s": self.summary["duration_s"],
                        })
                    if hasattr(self._root_span, "set_attributes"):
                        self._root_span.set_attributes({
                            "episode.id": self.episode_id,
                            "episode.mode": self.mode,
                            "episode.failure_reason": str(summary.get("failure_reason") or ""),
                        })
            except Exception:
                pass
            finally:
                if self._root_span_cm is not None:
                    try:
                        self._root_span_cm.__exit__(None, None, None)
                    except Exception:
                        pass
                self._finished = True

        return self.summary
