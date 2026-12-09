"""Synchronous run reads on top of ``client.runs.query``.

``Client.list_runs`` and ``Client.read_run`` are deprecated and are removed after
31 Jan 2027. Their replacement, ``client.runs.query`` / ``client.runs.retrieve``,
is async only, takes project IDs, looks back one day unless told otherwise, and
returns only the fields you select. ``list_runs`` and ``read_run`` here keep the
old call shape and return ``langsmith.schemas.Run`` objects, so callers change
one line. ``run_url`` replaces ``read_run(...).url`` and ``get_run_url``.
``queue_runs`` and ``add_runs_to_queue`` replace ``list_runs_from_annotation_queue``
and ``add_runs_to_annotation_queue``, which go at the same time.

Differences from the old methods:
- The server caps a query at 401 days, so the default window is the last 400 days
  and an older ``start_time`` is moved forward to that limit.
- ``read_run`` and ``run_url`` need the project (ID or name), because
  ``runs.retrieve`` and ``runs.get_url`` do.
- ``load_child_runs`` is not supported; query by ``trace_id`` instead.
- Token counts are None, not 0, for runs with no usage or not yet ingested.

Needs langsmith 0.9.2 or later; ``run_url`` needs 0.10.10 or later, and the
annotation queue helpers 0.10.13 or later.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Iterator, Optional, Sequence, Union

from langsmith import Client, schemas
from langsmith.utils import LangSmithNotFoundError

ID = Union[str, uuid.UUID]

MAX_LOOKBACK = timedelta(days=400)
PAGE_SIZE = 100

# Every field the old list_runs returned by default.
DEFAULT_SELECTS = [
    "ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "END_TIME",
    "FIRST_TOKEN_TIME", "ERROR", "EXTRA", "METADATA", "EVENTS", "INPUTS",
    "OUTPUTS", "PARENT_RUN_IDS", "PROJECT_ID", "TRACE_ID", "DOTTED_ORDER",
    "REFERENCE_EXAMPLE_ID", "TOTAL_TOKENS", "PROMPT_TOKENS",
    "COMPLETION_TOKENS", "TOTAL_COST", "PROMPT_COST", "COMPLETION_COST",
    "PROMPT_TOKEN_DETAILS", "COMPLETION_TOKEN_DETAILS", "PROMPT_COST_DETAILS",
    "COMPLETION_COST_DETAILS", "TAGS", "APP_PATH", "ATTACHMENTS",
    "IS_IN_DATASET", "FEEDBACK_STATS",
]

# Old select names that differ from the new field names.
_SELECT_ALIASES = {
    "session_id": "PROJECT_ID",
    "parent_run_id": "PARENT_RUN_IDS",
    "in_dataset": "IS_IN_DATASET",
    "latency": "LATENCY_SECONDS",
}
# Fields list_runs returned even when ``select`` named others.
_ALWAYS = {
    "ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "END_TIME", "DOTTED_ORDER",
    "PARENT_RUN_IDS", "PROJECT_ID", "TRACE_ID", "TOTAL_TOKENS", "PROMPT_TOKENS",
    "COMPLETION_TOKENS", "TOTAL_COST", "PROMPT_COST", "COMPLETION_COST",
}


# One background event loop for all calls. The client's async HTTP pool stays
# bound to it, and callers that already run inside an event loop still work.
_loop: Optional[asyncio.AbstractEventLoop] = None
_loop_lock = threading.Lock()


def _background_loop() -> asyncio.AbstractEventLoop:
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="ls-runs").start()
        return _loop


def _call(coro):
    try:
        return asyncio.run_coroutine_threadsafe(coro, _background_loop()).result()
    except Exception as exc:
        # Keep the old exception type so existing ``except`` clauses still work.
        if getattr(exc, "status_code", None) == 404:
            raise LangSmithNotFoundError(str(exc)) from exc
        raise


def _ids(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, uuid.UUID)):
        return [str(value)]
    return [str(v) for v in value]


def _project_ids(client: Client, project_id=None, project_name=None) -> list[str]:
    ids = _ids(project_id)
    names = [project_name] if isinstance(project_name, str) else list(project_name or [])
    ids += [str(client.read_project(project_name=n).id) for n in names]
    if not ids:
        raise ValueError("Give project_id or project_name.")
    return ids


def _selects(select: Optional[Sequence[str]]) -> list[str]:
    if not select:
        return list(DEFAULT_SELECTS)
    fields = {_SELECT_ALIASES.get(s, s.upper()) for s in select}
    return sorted(fields | _ALWAYS)


def _window(start_time: Optional[datetime], end_time: Optional[datetime]):
    end = end_time or datetime.now(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    floor = end - MAX_LOOKBACK
    start = start_time or floor
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return max(start, floor), end


def _uuid(value):
    return uuid.UUID(str(value)) if value else None


_DETAILS = (
    "prompt_token_details", "completion_token_details",
    "prompt_cost_details", "completion_cost_details",
)
_COSTS = ("prompt_cost", "completion_cost", "total_cost")


def _unquote(error):
    # The new API returns error text JSON-encoded a second time.
    if isinstance(error, str) and error.startswith('"'):
        try:
            decoded = json.loads(error)
        except ValueError:
            return error
        return decoded if isinstance(decoded, str) else error
    return error


def to_run(item: Any) -> schemas.Run:
    """Turn a ``runs.query`` item into the ``schemas.Run`` that list_runs returned."""
    data = item.model_dump() if hasattr(item, "model_dump") else dict(item)
    for key in _DETAILS:
        value = data.get(key)
        # Usage details arrive wrapped as {"raw": {...}}.
        if isinstance(value, dict) and set(value) == {"raw"}:
            value = value["raw"]
        if key.endswith("cost_details") and value:
            value = {k: Decimal(str(v)) if isinstance(v, float) else v for k, v in value.items()}
        data[key] = value or {}
    for key in _COSTS:
        if isinstance(data.get(key), float):
            data[key] = Decimal(str(data[key]))
    parents = [_uuid(p) for p in (data.pop("parent_run_ids", None) or [])]
    project_id = data.pop("project_id", None)
    metadata = data.pop("metadata", None)
    extra = dict(data.get("extra") or {})
    if metadata and "metadata" not in extra:
        extra["metadata"] = metadata
    data["extra"] = extra
    data["in_dataset"] = bool(data.pop("is_in_dataset", None))
    data["error"] = _unquote(data.get("error"))
    data["attachments"] = data.get("attachments") or {}
    fields = {k: v for k, v in data.items() if k in schemas.Run.model_fields}
    fields.update(
        id=_uuid(data["id"]),
        trace_id=_uuid(data.get("trace_id")),
        session_id=_uuid(project_id),
        parent_run_ids=parents,
        parent_run_id=parents[-1] if parents else None,
        reference_example_id=_uuid(data.get("reference_example_id")),
        inputs=data.get("inputs") or {},
        outputs=data.get("outputs") or None,
    )
    return schemas.Run.model_construct(**fields)


def list_runs(
    client: Client,
    *,
    project_id: Optional[Union[ID, Sequence[ID]]] = None,
    project_name: Optional[Union[str, Sequence[str]]] = None,
    run_type: Optional[str] = None,
    trace_id: Optional[ID] = None,
    reference_example_id: Optional[ID] = None,
    filter: Optional[str] = None,
    trace_filter: Optional[str] = None,
    tree_filter: Optional[str] = None,
    is_root: Optional[bool] = None,
    parent_run_id: Optional[ID] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    error: Optional[bool] = None,
    run_ids: Optional[Sequence[ID]] = None,
    select: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> Iterator[schemas.Run]:
    """Drop-in for ``client.list_runs``; yields ``schemas.Run`` newest first."""
    if parent_run_id is not None:
        clause = f'eq(parent_run_id, "{parent_run_id}")'
        filter = f"and({filter}, {clause})" if filter else clause
    start, end = _window(start_time, end_time)
    kwargs: dict[str, Any] = {
        "project_ids": _project_ids(client, project_id, project_name),
        "min_start_time": start,
        "max_start_time": end,
        "selects": _selects(select),
        "page_size": min(limit, PAGE_SIZE) if limit else PAGE_SIZE,
        # Root runs carry the whole trace's tokens and cost, as list_runs did.
        "extra_body": {"include_subtree_usage": True},
    }
    optional = {
        "run_type": run_type,
        "trace_id": str(trace_id) if trace_id else None,
        "reference_examples": _ids(reference_example_id) or None,
        "filter": filter,
        "trace_filter": trace_filter,
        "tree_filter": tree_filter,
        "is_root": is_root,
        "has_error": error,
        "ids": _ids(run_ids) or None,
    }
    kwargs.update({k: v for k, v in optional.items() if v is not None})

    pages = client.runs.query(**kwargs).__aiter__()
    count = 0
    while limit is None or count < limit:
        try:
            item = _call(pages.__anext__())
        except StopAsyncIteration:
            return
        count += 1
        yield to_run(item)


def read_run(
    client: Client,
    run_id: ID,
    *,
    project_id: Optional[ID] = None,
    project_name: Optional[str] = None,
    start_time: Optional[datetime] = None,
    select: Optional[Sequence[str]] = None,
) -> schemas.Run:
    """Drop-in for ``client.read_run``; needs the run's project.

    Reads through the query endpoint rather than ``runs.retrieve``: only the query
    returns a root run's whole-trace tokens and cost, as read_run did.
    """
    (pid,) = _project_ids(client, project_id, project_name)[:1]
    found = next(
        list_runs(client, project_id=pid, run_ids=[run_id], start_time=start_time, select=select, limit=1),
        None,
    )
    if found is None:
        raise LangSmithNotFoundError(f"Run {run_id} not found in project {pid}")
    return found


def run_url(
    client: Client,
    run_id: ID,
    *,
    project_id: Optional[ID] = None,
    project_name: Optional[str] = None,
    trace_id: Optional[ID] = None,
) -> str:
    """Drop-in for ``read_run(...).url`` and ``get_run_url``; needs the run's project.

    Without ``trace_id`` the run is read first to find its trace.
    """
    (pid,) = _project_ids(client, project_id, project_name)[:1]
    if trace_id is None:
        trace_id = read_run(client, run_id, project_id=pid, select=["TRACE_ID"]).trace_id
    response = _call(client.runs.get_url(str(run_id), project_id=pid, trace_id=str(trace_id)))
    return response.url


def project_id_for_agent(client: Client, agent_id: str, environment: str = "local") -> str:
    """The tracing project ID for an Agent address (``LANGSMITH_AGENT_ID`` and
    ``LANGSMITH_AGENT_ENVIRONMENT``), for apps that trace by address, not by name."""
    response = _call(client.sessions.resolve(kind="AGENT", id=agent_id, environment=environment.upper()))
    return str(response.session_id)


# --- Annotation queues ---------------------------------------------------------


def queue_items(client: Client, queue_id: ID) -> list[Any]:
    """Every RUN item in an annotation queue, open and completed, oldest first.

    Items carry ``run_id``, ``project_id``, ``start_time`` and review state, not
    the run itself.
    """
    items: list[Any] = []
    for status in ("open", "archived"):
        pages = client.annotation_queues.items.list(
            str(queue_id), status=status, item_type="RUN", page_size=PAGE_SIZE
        ).__aiter__()
        while True:
            try:
                items.append(_call(pages.__anext__()))
            except StopAsyncIteration:
                break
    return items


def queue_runs(client: Client, queue_id: ID, *, select: Optional[Sequence[str]] = None) -> list[schemas.Run]:
    """Drop-in for ``list(client.list_runs_from_annotation_queue(queue_id))``.

    Runs are read from their projects in queue order; a run that has aged out of
    retention is left out.
    """
    items = [i for i in queue_items(client, queue_id) if i.run_id]
    by_project: dict[str, list[str]] = {}
    for item in items:
        by_project.setdefault(str(item.project_id), []).append(str(item.run_id))
    found: dict[str, schemas.Run] = {}
    for pid, ids in by_project.items():
        for start in range(0, len(ids), PAGE_SIZE):
            for run in list_runs(client, project_id=pid, run_ids=ids[start:start + PAGE_SIZE], select=select):
                found[str(run.id)] = run
    return [found[str(i.run_id)] for i in items if str(i.run_id) in found]


def add_runs_to_queue(
    client: Client,
    queue_id: ID,
    run_ids: Optional[Sequence[ID]] = None,
    *,
    runs: Optional[Sequence[Any]] = None,
) -> None:
    """Drop-in for ``client.add_runs_to_annotation_queue``.

    ``runs`` takes ``schemas.Run`` objects or the old run-key dicts
    (``run_id`` with ``session_id`` or ``project_id`` and ``start_time``); the
    project and start time make the add a direct lookup.
    """
    if (run_ids is None) == (runs is None):
        raise ValueError("Give exactly one of run_ids or runs.")
    items: list[dict[str, Any]] = []
    for run_id in run_ids or []:
        items.append({"item_type": "RUN", "run_id": str(run_id)})
    for run in runs or []:
        key = run if isinstance(run, dict) else {
            "run_id": run.id, "session_id": run.session_id, "start_time": run.start_time,
        }
        item: dict[str, Any] = {"item_type": "RUN", "run_id": str(key["run_id"])}
        project = key.get("project_id") or key.get("session_id")
        if project:
            item["project_id"] = str(project)
        if key.get("start_time"):
            item["start_time"] = key["start_time"]
        items.append(item)
    for start in range(0, len(items), PAGE_SIZE):
        _call(client.annotation_queues.items.create(str(queue_id), items=items[start:start + PAGE_SIZE]))
