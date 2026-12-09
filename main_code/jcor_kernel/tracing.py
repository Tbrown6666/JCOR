"""Configurable, compact tracing of recursive decompositions."""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

from .boolean import BooleanFunction


@dataclass
class DecompositionTrace:
    """Collect all, retained-beam, final-only, or no decomposition events.

    ``all`` streams directly to gzip-compressed JSONL and therefore does not
    retain every event in RAM. ``beam`` stores candidates surviving local beam
    pruning. ``final`` emits only the selected candidates and their ancestors.
    """

    k: int
    mode: str = "beam"
    functions: dict[str, dict[str, object]] = field(default_factory=dict)
    events: list[dict[str, object]] = field(default_factory=list)
    observed_event_count: int = 0
    observed_events_by_depth: dict[str, int] = field(default_factory=dict)
    _pending: dict[str, dict[str, object]] = field(default_factory=dict, init=False)
    _stream_path: Path | None = field(default=None, init=False)
    _stream: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in {"final", "beam", "all", "none"}:
            raise ValueError("trace mode must be final, beam, all, or none")
        if self.mode == "all":
            handle = tempfile.NamedTemporaryFile(
                prefix="icg_trace_", suffix=".jsonl.gz", delete=False
            )
            handle.close()
            self._stream_path = Path(handle.name)
            self._stream = gzip.open(self._stream_path, "wt", encoding="utf-8")

    def _write_stream_row(self, row: Mapping[str, object]) -> None:
        assert self._stream is not None
        self._stream.write(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        )

    def _function_id(self, function: BooleanFunction) -> str:
        normalized = function.normalized()
        identifier = normalized.canonical_id
        if normalized.support_size == 0:
            realization_kind = "free_constant"
        elif normalized.support_size == 1 and normalized.values == (0, 1):
            realization_kind = "free_wire"
        elif normalized.support_size <= self.k:
            realization_kind = "physical_lut_leaf"
        else:
            realization_kind = "oversized_recursive_macro"
        description = {
            "function_id": identifier,
            "short_id": normalized.short_id,
            "label": f"LUT{normalized.support_size}",
            "support_size": normalized.support_size,
            "variables": list(normalized.variables),
            "truth_table": "".join(map(str, normalized.values)),
            "requires_recursive_decomposition": normalized.support_size > self.k,
            "realization_kind": realization_kind,
        }
        if identifier not in self.functions:
            if self.mode == "all":
                self._write_stream_row({"record_type": "function", **description})
                self.functions[identifier] = {"label": description["label"]}
            else:
                self.functions[identifier] = description
        return identifier

    def record(
        self,
        *,
        engine: str,
        depth: int,
        method: str,
        targets: Sequence[BooleanFunction],
        macros: Sequence[BooleanFunction],
        direct_sets: Sequence[Sequence[str]],
        output_macros: Sequence[Sequence[int]],
        candidate_luts: int,
        candidate_depth: int,
        candidate_edges: int,
        candidate_id: str | None = None,
        parent_candidate_ids: Sequence[str] = (),
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.observed_event_count += 1
        depth_key = f"depth={depth}"
        self.observed_events_by_depth[depth_key] = (
            self.observed_events_by_depth.get(depth_key, 0) + 1
        )
        if self.mode == "none":
            return
        target_ids = [self._function_id(function) for function in targets]
        macro_ids = [self._function_id(function) for function in macros]
        identifier = candidate_id or f"event-{self.observed_event_count}"
        event = {
            "event_id": self.observed_event_count,
            "candidate_id": identifier,
            "parent_candidate_ids": list(parent_candidate_ids),
            "status": "functionally_legal_and_recursively_realizable_before_beam_pruning",
            "engine": engine,
            "recursion_depth": depth,
            "method": method,
            "target_function_ids": target_ids,
            "target_labels": [self.functions[item]["label"] for item in target_ids],
            "decomposition": (
                f"{' + '.join(str(self.functions[item]['label']) for item in target_ids)}"
                f" -> ({', '.join(str(self.functions[item]['label']) for item in macro_ids)})"
            ),
            "macro_function_ids": macro_ids,
            "macro_labels": [self.functions[item]["label"] for item in macro_ids],
            "direct_sets": [list(items) for items in direct_sets],
            "output_macros": [list(items) for items in output_macros],
            "realized_candidate": {
                "physical_luts": candidate_luts,
                "depth": candidate_depth,
                "input_edges": candidate_edges,
            },
            "details": dict(details or {}),
        }
        if self.mode == "all":
            self._write_stream_row({"record_type": "event", **event})
        elif candidate_id is None:
            self.events.append(event)
        else:
            self._pending[identifier] = event

    def retain_candidates(
        self, candidate_ids: Sequence[str], retained_ids: Sequence[str]
    ) -> None:
        """Commit locally retained events and discard locally pruned events."""
        if self.mode not in {"final", "beam"}:
            return
        retained = set(retained_ids)
        known = set(candidate_ids)
        committed = {str(event.get("candidate_id")) for event in self.events}
        for identifier in retained:
            event = self._pending.get(identifier)
            if event is not None and identifier not in committed:
                self.events.append(event)
        for identifier in known:
            self._pending.pop(identifier, None)

    def merge(self, document: Mapping[str, object]) -> None:
        for identifier, description in document.get("function_catalog", {}).items():
            self.functions.setdefault(str(identifier), dict(description))
        self.observed_event_count += int(
            document.get("observed_event_count", document.get("legal_event_count", 0))
        )
        for key, value in document.get("observed_events_by_depth", {}).items():
            self.observed_events_by_depth[str(key)] = (
                self.observed_events_by_depth.get(str(key), 0) + int(value)
            )
        source_stream = document.get("_stream_path")
        if self.mode == "all" and source_stream:
            with gzip.open(str(source_stream), "rt", encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if row.get("record_type") != "summary":
                        self._write_stream_row(row)
            Path(str(source_stream)).unlink(missing_ok=True)
            return
        for raw_event in document.get("legal_decomposition_events", []):
            event = dict(raw_event)
            event["event_id"] = len(self.events) + 1
            self.events.append(event)

    def document(self, selected_candidate_ids: Sequence[str] = ()) -> dict[str, object]:
        if self.mode == "all":
            if self._stream is not None:
                self._write_stream_row(
                    {
                        "record_type": "summary",
                        "schema": "recursive-icg-gomfd-decomposition-trace-v2-jsonl",
                        "observed_event_count": self.observed_event_count,
                        "observed_events_by_depth": self.observed_events_by_depth,
                    }
                )
                self._stream.close()
                self._stream = None
            return {
                "schema": "recursive-icg-gomfd-decomposition-trace-v2-jsonl",
                "trace_mode": self.mode,
                "legal_event_count": self.observed_event_count,
                "legal_events_by_depth": dict(self.observed_events_by_depth),
                "observed_event_count": self.observed_event_count,
                "observed_events_by_depth": dict(self.observed_events_by_depth),
                "function_catalog": {},
                "legal_decomposition_events": [],
                "_stream_path": str(self._stream_path),
            }

        emitted = list(self.events)
        if self.mode == "final":
            by_id = {str(event.get("candidate_id")): event for event in self.events}
            needed: set[str] = set()
            stack = list(map(str, selected_candidate_ids))
            while stack:
                identifier = stack.pop()
                if identifier in needed:
                    continue
                needed.add(identifier)
                event = by_id.get(identifier)
                if event is not None:
                    stack.extend(map(str, event.get("parent_candidate_ids", ())))
            emitted = [event for event in self.events if event.get("candidate_id") in needed]
        counts: dict[str, int] = {}
        referenced_functions: set[str] = set()
        for event in emitted:
            key = f"depth={event['recursion_depth']}"
            counts[key] = counts.get(key, 0) + 1
            referenced_functions.update(map(str, event.get("target_function_ids", ())))
            referenced_functions.update(map(str, event.get("macro_function_ids", ())))
        return {
            "schema": "recursive-icg-gomfd-decomposition-trace-v2",
            "trace_mode": self.mode,
            "description": (
                "Configured recursive decomposition trace. LUTN labels denote N-input "
                "logical macro-functions; N>K requires recursion."
            ),
            "lut_input_limit": self.k,
            "legal_event_count": len(emitted),
            "legal_events_by_depth": counts,
            "observed_event_count": self.observed_event_count,
            "observed_events_by_depth": dict(self.observed_events_by_depth),
            "function_catalog": {
                identifier: self.functions[identifier]
                for identifier in sorted(referenced_functions)
                if identifier in self.functions
            },
            "legal_decomposition_events": emitted,
        }
