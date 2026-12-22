"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

from typing import Optional

from agent.reasoning_carriers import field


def _scan_json_state(
    text: str, depth: int = 0, in_string: bool = False, escaped: bool = False, started: bool = False,
) -> tuple[int, bool, bool, bool]:
    """Scan ``text`` for structural JSON bracket/string state."""
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth, started = depth + 1, True
        elif ch in "}]":
            depth -= 1
    return depth, in_string, escaped, started


def _is_complete_json_object(text: str) -> bool:
    """Whether ``text`` is itself a self-contained balanced JSON object."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return False
    depth, in_string, _, started = _scan_json_state(stripped)
    return started and depth == 0 and not in_string


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot."""

    def __init__(self):
        self.acc: dict = {}
        self._notified: set = set()
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        self._slots_by_id: dict[str, set[int]] = {}  # non-empty id -> slots carrying it
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        # slot -> (parts scanned, depth, in_string, escaped, started); see ``_arguments_closed``.
        self._arg_scan: dict[int, tuple] = {}

    def materialize(self) -> dict:
        """Join buffered argument deltas into each entry's ``arguments``; idempotent. Returns ``acc``."""
        for idx, parts in self._argument_parts.items():
            self.acc[idx]["function"]["arguments"] = "".join(parts)
        return self.acc

    def _starts_new_call(self, tc_delta, slot: int) -> bool:
        """Whether a fresh id at a reused raw index opens a new call (Ollama parallel batch) or
        continues the current one. LM Studio and Kimi send a fresh id on every argument fragment
        with no name, and some MiniMax routes resend the same name on each fragment too: only a
        named delta can start a call, and a same-name one only once the current call's arguments
        have closed (two parallel calls of one tool must still split)."""
        name = getattr(getattr(tc_delta, "function", None), "name", None)
        if not name:
            return False
        if name != self.acc.get(slot, {}).get("function", {}).get("name"):
            return True
        return self._arguments_closed(slot)

    def _scan_arguments(self, slot: int) -> tuple[int, bool, bool]:
        """Incrementally scan argument fragments for structural balance (linear per call)."""
        parts = self._argument_parts.get(slot, [])
        done, depth, in_string, escaped, started = self._arg_scan.get(slot, (0, 0, False, False, False))
        depth, in_string, escaped, started = _scan_json_state("".join(parts[done:]), depth, in_string, escaped, started)
        self._arg_scan[slot] = (len(parts), depth, in_string, escaped, started)
        return depth, in_string, started

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity."""
        depth, in_string, started = self._scan_arguments(slot)
        return started and depth == 0 and not in_string

    def _arguments_open(self, slot: int) -> bool:
        """Whether argument JSON has started on ``slot`` and is still structurally open."""
        depth, in_string, started = self._scan_arguments(slot)
        return started and (depth > 0 or in_string)

    def _continues_slot(self, tc_delta, slot: int) -> bool:
        """Whether ``tc_delta`` continues an existing slot rather than opening a new call."""
        return not self.acc[slot]["function"]["name"] or not self._starts_new_call(tc_delta, slot)

    def _indexless_slot(self, tc_delta, tc_id: Optional[str]) -> Optional[int]:
        """Resolve an indexless delta by unique ID first, then lone active nonzero stream."""
        if tc_id and (matches := self._slots_by_id.get(tc_id)):
            # A duplicate or rejected historical ID match must never fall through
            # to lone-nonzero inference against an unrelated open slot.
            if len(matches) != 1:
                return None
            slot = next(iter(matches))
            return slot if self._continues_slot(tc_delta, slot) else None
        if len(self._active_slot_by_idx) != 1:
            return None
        only_index, slot = next(iter(self._active_slot_by_idx.items()))
        if only_index == 0:
            return None
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        if tc_id:
            # Every truthy tc_id here is unseen: it may continue the lone nonzero slot
            # only as a non-standalone unnamed argument fragment (LM Studio / Kimi rotating IDs)
            # while that slot's arguments are already structurally open.
            if (
                delta_name
                or not delta_args
                or not self._arguments_open(slot)
                or _is_complete_json_object(delta_args)
            ):
                return None
            return slot
        # Anonymous arguments (no ID, no name) must not append to a completed slot.
        if not delta_name and delta_args and self._arguments_closed(slot):
            return None
        # An ID-less delta may supply a late first name or continue open arguments.
        return slot if self._continues_slot(tc_delta, slot) else None

    def _slot_for_delta(self, tc_delta, tc_id: Optional[str]) -> int:
        raw_idx = getattr(tc_delta, "index", None)
        if raw_idx is None:
            inferred = self._indexless_slot(tc_delta, tc_id)
            if inferred is not None:
                return inferred
            raw_idx = 0

        slot = self._active_slot_by_idx.setdefault(raw_idx, raw_idx)
        previous_id = self.acc.get(slot, {}).get("id")
        if tc_id and previous_id and tc_id != previous_id and self._starts_new_call(tc_delta, slot):
            slot = max(self.acc, default=-1) + 1
            self._active_slot_by_idx[raw_idx] = slot
        return slot

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        tc_id = getattr(tc_delta, "id", None)
        if isinstance(tc_id, int):  # Poolside sends integer ids
            tc_id = str(tc_id)
        idx = self._slot_for_delta(tc_delta, tc_id)

        entry = self.acc.setdefault(
            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        if tc_id and tc_id != entry["id"]:
            old_id = entry["id"]
            if old_id:
                old_slots = self._slots_by_id[old_id]
                old_slots.discard(idx)
                if not old_slots:
                    del self._slots_by_id[old_id]
            entry["id"] = tc_id
            self._slots_by_id.setdefault(tc_id, set()).add(idx)
        tc_function = getattr(tc_delta, "function", None)
        if tc_function:
            if getattr(tc_function, "name", None):
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM) resend the full name every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = tc_function.name
            if getattr(tc_function, "arguments", None):
                parts.append(tc_function.arguments)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            entry["extra_content"] = _dump_if_model(extra)
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            return name
        return None
