import bisect
import logging
import threading

from collections import Counter
from dataclasses import dataclass

from a2a.server.context import ServerCallContext
from a2a.server.owner_resolver import OwnerResolver, resolve_user_scope
from a2a.server.tasks.copying_task_store import CopyingTaskStoreAdapter
from a2a.server.tasks.task_store import TaskStore
from a2a.types import a2a_pb2
from a2a.types.a2a_pb2 import Task
from a2a.utils.constants import DEFAULT_LIST_TASKS_PAGE_SIZE
from a2a.utils.errors import InvalidParamsError
from a2a.utils.task import (
    ListTasksCursor,
    decode_list_tasks_cursor,
    decode_page_token,
    encode_list_tasks_cursor,
)


logger = logging.getLogger(__name__)

_SortKey = tuple[bool, int, str]
_TaskMeta = tuple[bool, int, str, int]

_CHUNK_SIZE = 256
_CHUNK_HALF = _CHUNK_SIZE // 2
_SELECTIVE_SORT_LIMIT = 2048
_STATUS_SORT_LIMIT = 64


def _list_sort_key(task: Task) -> _SortKey:
    """`ListTasks` sort key: `(has timestamp, timestamp, id)`, sorted descending."""
    status = task.status
    has_timestamp = status.HasField('timestamp')
    return (
        has_timestamp,
        status.timestamp.ToNanoseconds() if has_timestamp else 0,
        task.id,
    )


def _cursor_from_key(key: _SortKey) -> ListTasksCursor:
    has_timestamp, timestamp_ns, task_id = key
    return ListTasksCursor(
        timestamp_ns=timestamp_ns if has_timestamp else None,
        task_id=task_id,
    )


@dataclass(frozen=True, slots=True)
class _ListQuery:
    """Parsed parameters for a single `ListTasks` query."""

    context_id: str
    status: int
    threshold_key: _SortKey | None
    page_size: int
    page_token: str = ''
    after_key: _SortKey | None = None
    legacy_task_id: str | None = None


class _TaskChunk:
    """Sorted ascending slice of `(sort_key, task, state)` with per-status counts."""

    __slots__ = ('items', 'keys', 'states', 'status_counts')

    def __init__(self) -> None:
        self.keys: list[_SortKey] = []
        self.items: list[Task] = []
        self.states: list[int] = []
        self.status_counts: dict[int, int] = {}


class _OwnerTaskIndex:
    """Per-owner indexed store supporting O(log N + page_size) `ListTasks`.

    Maintains:
    - 2-level ascending chunked array of `(sort_key, Task)` with a 1-indexed
      Fenwick tree over chunk lengths for O(log N) rank / range queries.
    - Per-chunk `status_counts` for O(N / B) filtered `total_size`.
    - Inverted indices `by_context` and `by_status` for selective filters.
    """

    __slots__ = (
        '_bit',
        'by_context',
        'by_status',
        'chunks',
        'meta',
        'min_keys',
        'size',
        'tasks',
    )

    def __init__(self, tasks: dict[str, Task]) -> None:
        self.tasks = tasks
        self.meta: dict[str, _TaskMeta] = {}
        self.chunks: list[_TaskChunk] = []
        self.min_keys: list[_SortKey] = []
        self.by_context: dict[str, set[str]] = {}
        self.by_status: dict[int, set[str]] = {}
        self.size: int = 0
        self._bit: list[int] = []

    def _rebuild_bit(self) -> None:
        n = len(self.chunks)
        bit = [0] * (n + 1)
        for i, chunk in enumerate(self.chunks, 1):
            bit[i] += len(chunk.keys)
            parent = i + (i & -i)
            if parent <= n:
                bit[parent] += bit[i]
        self._bit = bit

    def _bit_add(self, chunk_idx: int, delta: int) -> None:
        bit = self._bit
        n = len(bit)
        i = chunk_idx + 1
        while i < n:
            bit[i] += delta
            i += i & -i

    def _bit_prefix_sum(self, chunk_count: int) -> int:
        bit = self._bit
        total = 0
        i = chunk_count
        while i > 0:
            total += bit[i]
            i -= i & -i
        return total

    def _find_pos(self, key: _SortKey) -> tuple[int, _TaskChunk, int]:
        ci = bisect.bisect_right(self.min_keys, key) - 1
        ci = max(ci, 0)
        chunk = self.chunks[ci]
        return ci, chunk, bisect.bisect_left(chunk.keys, key)

    def _insert_into_chunk(
        self, ci: int, key: _SortKey, task: Task, state: int
    ) -> None:
        chunk = self.chunks[ci]
        keys = chunk.keys
        if not keys or key >= keys[-1]:
            pos = len(keys)
            keys.append(key)
            chunk.items.append(task)
            chunk.states.append(state)
        else:
            pos = bisect.bisect_right(keys, key)
            keys.insert(pos, key)
            chunk.items.insert(pos, task)
            chunk.states.insert(pos, state)
        if pos == 0:
            self.min_keys[ci] = key
        counts = chunk.status_counts
        counts[state] = counts.get(state, 0) + 1
        self.size += 1
        if len(keys) > _CHUNK_SIZE:
            self._split_chunk(ci)
        else:
            self._bit_add(ci, 1)

    def _split_chunk(self, ci: int) -> None:
        chunk = self.chunks[ci]
        right = _TaskChunk()
        right.keys = chunk.keys[_CHUNK_HALF:]
        right.items = chunk.items[_CHUNK_HALF:]
        right.states = chunk.states[_CHUNK_HALF:]
        del chunk.keys[_CHUNK_HALF:]
        del chunk.items[_CHUNK_HALF:]
        del chunk.states[_CHUNK_HALF:]

        left_counts = chunk.status_counts
        right_counts = dict(Counter(right.states))
        right.status_counts = right_counts
        for state, cnt in right_counts.items():
            rem = left_counts[state] - cnt
            if rem:
                left_counts[state] = rem
            else:
                del left_counts[state]

        self.chunks.insert(ci + 1, right)
        self.min_keys.insert(ci + 1, right.keys[0])
        self._rebuild_bit()

    def _remove_from_chunk(self, ci: int, pos: int, state: int) -> None:
        chunk = self.chunks[ci]
        del chunk.keys[pos]
        del chunk.states[pos]
        del chunk.items[pos]
        counts = chunk.status_counts
        rem = counts[state] - 1
        if rem:
            counts[state] = rem
        else:
            del counts[state]
        self.size -= 1
        if chunk.keys:
            if pos == 0:
                self.min_keys[ci] = chunk.keys[0]
            self._bit_add(ci, -1)
        else:
            del self.chunks[ci]
            del self.min_keys[ci]
            self._rebuild_bit()

    def _add_context(self, task_id: str, ctx: str) -> None:
        if ctx:
            try:
                self.by_context[ctx].add(task_id)
            except KeyError:
                self.by_context[ctx] = {task_id}

    def _remove_context(self, task_id: str, ctx: str) -> None:
        if ctx:
            bucket = self.by_context.get(ctx)
            if bucket is not None:
                bucket.discard(task_id)
                if not bucket:
                    del self.by_context[ctx]

    def _add_status(self, task_id: str, state: int) -> None:
        try:
            self.by_status[state].add(task_id)
        except KeyError:
            self.by_status[state] = {task_id}

    def _remove_status(self, task_id: str, state: int) -> None:
        bucket = self.by_status.get(state)
        if bucket is not None:
            bucket.discard(task_id)
            if not bucket:
                del self.by_status[state]

    def _select_chunk_for_insert(self, key: _SortKey) -> int:
        if not self.chunks:
            self.chunks.append(_TaskChunk())
            self.min_keys.append(key)
            self._bit = [0, 0]
            return 0
        if key >= self.chunks[-1].keys[-1]:
            return len(self.chunks) - 1
        ci = bisect.bisect_right(self.min_keys, key) - 1
        return 0 if ci < 0 else ci

    def _update_in_place(
        self,
        task: Task,
        old_key: _SortKey,
        new_ctx: str,
        new_state: int,
        old: _TaskMeta,
    ) -> None:
        _, _, old_ctx, old_state = old
        task_id = task.id
        _, chunk, pos = self._find_pos(old_key)
        chunk.items[pos] = task
        if new_state != old_state:
            chunk.states[pos] = new_state
            counts = chunk.status_counts
            rem = counts[old_state] - 1
            if rem:
                counts[old_state] = rem
            else:
                del counts[old_state]
            counts[new_state] = counts.get(new_state, 0) + 1
            self._remove_status(task_id, old_state)
            self._add_status(task_id, new_state)
        if new_ctx != old_ctx:
            self._remove_context(task_id, old_ctx)
            self._add_context(task_id, new_ctx)
        if new_state != old_state or new_ctx != old_ctx:
            self.meta[task_id] = (
                old_key[0],
                old_key[1],
                new_ctx,
                new_state,
            )

    def save(self, task: Task) -> None:
        """Inserts or updates a task in the index."""
        task_id = task.id
        status = task.status
        has_ts = status.HasField('timestamp')
        ts_ns = status.timestamp.ToNanoseconds() if has_ts else 0
        new_key: _SortKey = (has_ts, ts_ns, task_id)
        new_ctx = task.context_id
        new_state = status.state

        old = self.meta.get(task_id)
        if old is None:
            ci = self._select_chunk_for_insert(new_key)
            self._insert_into_chunk(ci, new_key, task, new_state)
            self.meta[task_id] = (has_ts, ts_ns, new_ctx, new_state)
            self._add_context(task_id, new_ctx)
            self._add_status(task_id, new_state)
            return

        old_has_ts, old_ts_ns, old_ctx, old_state = old
        if has_ts == old_has_ts and ts_ns == old_ts_ns:
            self._update_in_place(task, new_key, new_ctx, new_state, old)
            return

        old_key: _SortKey = (old_has_ts, old_ts_ns, task_id)
        old_ci, _, pos = self._find_pos(old_key)
        self._remove_from_chunk(old_ci, pos, old_state)
        new_ci = self._select_chunk_for_insert(new_key)
        self._insert_into_chunk(new_ci, new_key, self.tasks[task_id], new_state)
        self.meta[task_id] = (has_ts, ts_ns, new_ctx, new_state)
        if new_ctx != old_ctx:
            self._remove_context(task_id, old_ctx)
            self._add_context(task_id, new_ctx)
        if new_state != old_state:
            self._remove_status(task_id, old_state)
            self._add_status(task_id, new_state)

    def delete(self, task_id: str) -> None:
        """Removes a task from the index."""
        old = self.meta.pop(task_id, None)
        if old is None:
            return
        old_has_ts, old_ts_ns, old_ctx, old_state = old
        old_key: _SortKey = (old_has_ts, old_ts_ns, task_id)
        old_ci, _, pos = self._find_pos(old_key)
        self._remove_from_chunk(old_ci, pos, old_state)
        self._remove_context(task_id, old_ctx)
        self._remove_status(task_id, old_state)

    def _find_chunk_for_global_index(self, global_idx: int) -> int:
        """Returns smallest chunk index `ci` with `prefix_sum(ci + 1) > global_idx` in O(log N)."""
        bit = self._bit
        n = len(self.chunks)
        idx = 0
        acc = 0
        step = 1 << (n.bit_length() - 1)
        while step:
            nxt = idx + step
            if nxt <= n and acc + bit[nxt] <= global_idx:
                idx = nxt
                acc += bit[nxt]
            step >>= 1
        return idx

    def collect_desc_range(
        self, hi_exclusive: int, lo_inclusive: int
    ) -> tuple[list[Task], list[_SortKey]]:
        """Collects tasks and sort keys in global ascending index `[lo_inclusive, hi_exclusive)` in descending order."""
        if hi_exclusive <= lo_inclusive:
            return [], []
        ci = (
            len(self.chunks) - 1
            if hi_exclusive == self.size
            else self._find_chunk_for_global_index(hi_exclusive - 1)
        )
        return self._collect_from_chunk_pos(ci, hi_exclusive, lo_inclusive)

    def _collect_from_chunk_pos(
        self, start_ci: int, hi_exclusive: int, lo_inclusive: int
    ) -> tuple[list[Task], list[_SortKey]]:
        chunks = self.chunks
        # End offset of start_ci is hi_chunk_end = prefix_sum(start_ci + 1)
        chunk_end = self._bit_prefix_sum(start_ci + 1)
        collected_tasks: list[Task] = []
        collected_keys: list[_SortKey] = []
        ci = start_ci
        while ci >= 0 and hi_exclusive > lo_inclusive:
            chunk = chunks[ci]
            n = len(chunk.keys)
            chunk_start = chunk_end - n
            local_hi = min(n, hi_exclusive - chunk_start)
            local_lo = max(0, lo_inclusive - chunk_start)
            if local_hi > local_lo:
                take = local_hi - local_lo
                stop = local_hi - take
                if stop > 0:
                    collected_tasks.extend(
                        chunk.items[local_hi - 1 : stop - 1 : -1]
                    )
                    collected_keys.extend(
                        chunk.keys[local_hi - 1 : stop - 1 : -1]
                    )
                else:
                    collected_tasks.extend(chunk.items[local_hi - 1 :: -1])
                    collected_keys.extend(chunk.keys[local_hi - 1 :: -1])
                hi_exclusive -= take
            chunk_end = chunk_start
            ci -= 1
        return collected_tasks, collected_keys

    def rank_of_key(self, key: _SortKey) -> int:
        """Global ascending rank of an exact key currently in the index."""
        ci, _, pos = self._find_pos(key)
        return self._bit_prefix_sum(ci) + pos

    def lower_bound_rank(self, key: _SortKey) -> int:
        """Number of entries in the index strictly less than `key`."""
        if not self.chunks:
            return 0
        chunk_slot = bisect.bisect_left(self.min_keys, key)
        if chunk_slot == 0:
            return 0
        ci = chunk_slot - 1
        chunk = self.chunks[ci]
        return self._bit_prefix_sum(ci) + bisect.bisect_left(chunk.keys, key)

    def collect_desc_from_key(
        self, max_global_hi: int, lo_global: int, limit: int
    ) -> tuple[list[Task], list[_SortKey]]:
        """Collects up to `limit` entries descending from `max_global_hi` down to `lo_global`."""
        hi = min(self.size, max_global_hi)
        lo = max(0, lo_global, hi - limit)
        return self.collect_desc_range(hi, lo)

    def count_status_from(self, status: int, lo_chunk: int, lo_pos: int) -> int:
        """Counts tasks with `status` at or after `(lo_chunk, lo_pos)` in O(N / B)."""
        total = 0
        chunks = self.chunks
        if lo_chunk < len(chunks):
            chunk = chunks[lo_chunk]
            c_count = chunk.status_counts.get(status, 0)
            if c_count:
                total += (
                    c_count
                    if lo_pos == 0
                    else chunk.states[lo_pos:].count(status)
                )
            for c in chunks[lo_chunk + 1 :]:
                total += c.status_counts.get(status, 0)
        return total

    def collect_status_desc(
        self,
        status: int,
        lo_chunk: int,
        lo_pos: int,
        start_offset: int,
        limit: int,
    ) -> tuple[list[Task], list[_SortKey]]:
        """Collects up to `limit` tasks with `status` starting `start_offset` matching items from the newest end."""
        want_end = start_offset + limit
        collected_tasks: list[Task] = []
        collected_keys: list[_SortKey] = []
        matched = 0
        chunks = self.chunks
        for ci in range(len(chunks) - 1, lo_chunk - 1, -1):
            chunk = chunks[ci]
            c_count = chunk.status_counts.get(status, 0)
            if not c_count:
                continue
            start_i = lo_pos if ci == lo_chunk else 0
            avail = len(chunk.items) - start_i
            # Fast path: homogeneous chunk or entire chunk fits before start_offset
            if len(chunk.status_counts) == 1:
                if matched + avail <= start_offset:
                    matched += avail
                    continue
                skip = max(0, start_offset - matched)
                hi = avail - skip
                take = min(hi, want_end - matched - skip)
                stop = hi - take
                if stop > 0:
                    collected_tasks.extend(
                        chunk.items[start_i + hi - 1 : start_i + stop - 1 : -1]
                    )
                    collected_keys.extend(
                        chunk.keys[start_i + hi - 1 : start_i + stop - 1 : -1]
                    )
                else:
                    collected_tasks.extend(chunk.items[start_i + hi - 1 :: -1])
                    collected_keys.extend(chunk.keys[start_i + hi - 1 :: -1])
                matched += skip + take
                if matched >= want_end:
                    return collected_tasks, collected_keys
                continue

            if matched + c_count <= start_offset:
                matched += c_count
                continue

            items = chunk.items
            keys = chunk.keys
            states = chunk.states
            for idx in range(len(items) - 1, start_i - 1, -1):
                if states[idx] == status:
                    if matched >= start_offset:
                        collected_tasks.append(items[idx])
                        collected_keys.append(keys[idx])
                    matched += 1
                    if matched >= want_end:
                        return collected_tasks, collected_keys
        return collected_tasks, collected_keys

    def count_status_at_or_after(
        self,
        status: int,
        threshold_key: _SortKey | None,
        bound_key: _SortKey,
    ) -> int:
        """Counts matching tasks in the filtered set with `sort_key >= bound_key`."""
        chunks = self.chunks
        if not chunks:
            return 0
        if threshold_key is not None:
            lo_chunk = max(
                bisect.bisect_right(self.min_keys, threshold_key) - 1, 0
            )
            lo_pos = bisect.bisect_left(chunks[lo_chunk].keys, threshold_key)
        else:
            lo_chunk = 0
            lo_pos = 0
        bound_chunk = bisect.bisect_left(self.min_keys, bound_key) - 1
        if bound_chunk < lo_chunk:
            return self.count_status_from(status, lo_chunk, lo_pos)
        if bound_chunk >= len(chunks):
            return self.count_status_from(status, lo_chunk, lo_pos)
        chunk = chunks[bound_chunk]
        bound_pos = bisect.bisect_left(chunk.keys, bound_key)
        start_i = (
            max(lo_pos, bound_pos) if bound_chunk == lo_chunk else bound_pos
        )
        count = (
            chunk.states[start_i:].count(status)
            if status in chunk.status_counts
            else 0
        )
        for c in chunks[bound_chunk + 1 :]:
            count += c.status_counts.get(status, 0)
        return count


def _resolve_candidate_ids(
    index: _OwnerTaskIndex, context_id: str, status: int
) -> set[str] | None:
    cand_ids: set[str] | None = None
    if context_id:
        ctx_ids = index.by_context.get(context_id)
        if not ctx_ids:
            return set()
        cand_ids = ctx_ids
    if status:
        st_ids = index.by_status.get(status)
        if not st_ids:
            return set()
        if cand_ids is None:
            return st_ids
        if len(st_ids) < len(cand_ids):
            return st_ids.intersection(cand_ids)
        return cand_ids.intersection(st_ids)
    return cand_ids


def _select_candidate_ids(
    index: _OwnerTaskIndex,
    context_id: str,
    status: int,
    threshold_key: _SortKey | None,
) -> list[_SortKey] | None:
    """Returns sorted descending sort keys for selective context/status queries, or None for dense/unfiltered."""
    cand_ids = _resolve_candidate_ids(index, context_id, status)
    if cand_ids is None:
        return None
    if not cand_ids:
        return []

    # For status-only queries above a small candidate budget, chunk-walk
    # scans only O(N / _CHUNK_SIZE) chunks and avoids O(k log k) sorting.
    if not context_id and len(cand_ids) > _STATUS_SORT_LIMIT:
        return None

    meta = index.meta
    if threshold_key is not None:
        thr_has, thr_ns, _ = threshold_key
        keys: list[_SortKey] = []
        for tid in cand_ids:
            has_ts, ts_ns, _, _ = meta[tid]
            if has_ts > thr_has or (has_ts == thr_has and ts_ns >= thr_ns):
                keys.append((has_ts, ts_ns, tid))
    else:
        keys = [(m[0], m[1], tid) for tid in cand_ids for m in (meta[tid],)]
    keys.sort(reverse=True)
    return keys


def _paginate_keys(keys: list[_SortKey], query: _ListQuery) -> int:
    total_size = len(keys)
    if query.after_key is None and query.legacy_task_id is None:
        return 0
    if query.legacy_task_id is not None:
        for i, key in enumerate(keys):
            if key[2] == query.legacy_task_id:
                return i
        raise InvalidParamsError(f'Invalid page token: {query.page_token}')
    if query.after_key is None:
        return 0
    for i, key in enumerate(keys):
        if key < query.after_key:
            return i
    return total_size


def _build_response(
    page_tasks: list[Task],
    page_keys: list[_SortKey],
    total_size: int,
    start_idx: int,
    page_size: int,
) -> a2a_pb2.ListTasksResponse:
    next_page_token = (
        encode_list_tasks_cursor(_cursor_from_key(page_keys[-1]))
        if start_idx + page_size < total_size and page_keys
        else None
    )
    return a2a_pb2.ListTasksResponse(
        next_page_token=next_page_token,
        tasks=page_tasks,
        total_size=total_size,
        page_size=page_size,
    )


class _InMemoryTaskStoreImpl(TaskStore):
    """Internal In-memory implementation of TaskStore.

    Stores task objects in a nested dictionary in memory, keyed by owner then task_id.
    Task data is lost when the server process stops.
    """

    def __init__(
        self,
        owner_resolver: OwnerResolver = resolve_user_scope,
    ) -> None:
        """Initializes the internal _InMemoryTaskStoreImpl."""
        logger.debug('Initializing _InMemoryTaskStoreImpl')
        self.tasks: dict[str, dict[str, Task]] = {}
        self._indices: dict[str, _OwnerTaskIndex] = {}
        self.lock = threading.RLock()
        self.owner_resolver = owner_resolver

    def _get_owner_tasks(self, owner: str) -> dict[str, Task]:
        return self.tasks.get(owner, {})

    async def save(self, task: Task, context: ServerCallContext) -> None:
        """Saves or updates a task in the in-memory store for the resolved owner."""
        owner = self.owner_resolver(context)
        with self.lock:
            owner_tasks = self.tasks.setdefault(owner, {})
            owner_tasks[task.id] = task
            index = self._indices.get(owner)
            if index is None:
                index = _OwnerTaskIndex(owner_tasks)
                self._indices[owner] = index
            elif index.tasks is not owner_tasks:
                index = _OwnerTaskIndex(owner_tasks)
                for existing in owner_tasks.values():
                    index.save(existing)
                self._indices[owner] = index
            index.save(task)
            logger.debug(
                'Task %s for owner %s saved successfully.', task.id, owner
            )

    async def get(
        self, task_id: str, context: ServerCallContext
    ) -> Task | None:
        """Retrieves a task from the in-memory store by ID, for the given owner."""
        owner = self.owner_resolver(context)
        with self.lock:
            logger.debug(
                'Attempting to get task with id: %s for owner: %s',
                task_id,
                owner,
            )
            owner_tasks = self._get_owner_tasks(owner)
            task = owner_tasks.get(task_id)
            if task:
                logger.debug(
                    'Task %s retrieved successfully for owner %s.',
                    task_id,
                    owner,
                )
                return task
            logger.debug(
                'Task %s not found in store for owner %s.', task_id, owner
            )
            return None

    async def list(
        self,
        params: a2a_pb2.ListTasksRequest,
        context: ServerCallContext,
    ) -> a2a_pb2.ListTasksResponse:
        """Retrieves a list of tasks from the store, for the given owner."""
        owner = self.owner_resolver(context)
        logger.debug('Listing tasks for owner %s with params %s', owner, params)

        page_size = params.page_size or DEFAULT_LIST_TASKS_PAGE_SIZE

        # Paginate tasks. The page token carries the position of the last task
        # returned, so it stays valid if that task is updated or deleted. A
        # task updated mid-listing can move above the cursor and be skipped.
        after_key: _SortKey | None = None
        legacy_task_id: str | None = None
        if params.page_token:
            cursor = decode_list_tasks_cursor(params.page_token)
            if cursor is None:
                legacy_task_id = decode_page_token(params.page_token)
            else:
                after = cursor.sort_key()
                after_key = after

        with self.lock:
            index = self._indices.get(owner)
            if index is None or index.size == 0:
                if legacy_task_id is not None:
                    raise InvalidParamsError(
                        f'Invalid page token: {params.page_token}'
                    )
                return a2a_pb2.ListTasksResponse(
                    tasks=[], total_size=0, page_size=page_size
                )

            threshold_key: _SortKey | None = (
                (True, params.status_timestamp_after.ToNanoseconds(), '')
                if params.HasField('status_timestamp_after')
                else None
            )
            query = _ListQuery(
                context_id=params.context_id,
                status=params.status,
                threshold_key=threshold_key,
                page_size=page_size,
                page_token=params.page_token,
                after_key=after_key,
                legacy_task_id=legacy_task_id,
            )
            return self._query_index(index, query)

    @staticmethod
    def _query_index(
        index: _OwnerTaskIndex, query: _ListQuery
    ) -> a2a_pb2.ListTasksResponse:
        selective_keys = _select_candidate_ids(
            index, query.context_id, query.status, query.threshold_key
        )
        if selective_keys is not None:
            total_size = len(selective_keys)
            start_idx = _paginate_keys(selective_keys, query)
            slice_keys = selective_keys[start_idx : start_idx + query.page_size]
            tasks_map = index.tasks
            page_tasks = [tasks_map[k[2]] for k in slice_keys]
            return _build_response(
                page_tasks,
                slice_keys,
                total_size,
                start_idx,
                query.page_size,
            )

        if not query.status:
            return _InMemoryTaskStoreImpl._query_ordered(index, query)

        return _InMemoryTaskStoreImpl._query_dense_status(index, query)

    @staticmethod
    def _query_ordered(
        index: _OwnerTaskIndex, query: _ListQuery
    ) -> a2a_pb2.ListTasksResponse:
        lo_global = (
            index.lower_bound_rank(query.threshold_key)
            if query.threshold_key is not None
            else 0
        )
        total_size = index.size - lo_global
        if total_size == 0:
            if query.legacy_task_id is not None:
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            return a2a_pb2.ListTasksResponse(
                tasks=[], total_size=0, page_size=query.page_size
            )

        start_idx = 0
        if query.after_key is not None:
            # Items strictly below `after_key` have ascending rank < lower_bound_rank(after_key),
            # so the number of matching items >= `after_key` is `index.size - lower_bound_rank`.
            start_idx = max(
                0,
                min(
                    total_size,
                    index.size - index.lower_bound_rank(query.after_key),
                ),
            )
        elif query.legacy_task_id is not None:
            meta_entry = index.meta.get(query.legacy_task_id)
            if meta_entry is None:
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            legacy_key: _SortKey = (
                meta_entry[0],
                meta_entry[1],
                query.legacy_task_id,
            )
            if (
                query.threshold_key is not None
                and legacy_key < query.threshold_key
            ):
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            start_idx = index.size - 1 - index.rank_of_key(legacy_key)

        page_tasks, page_keys = index.collect_desc_from_key(
            index.size - start_idx,
            lo_global,
            query.page_size,
        )
        return _build_response(
            page_tasks, page_keys, total_size, start_idx, query.page_size
        )

    @staticmethod
    def _query_dense_status(
        index: _OwnerTaskIndex, query: _ListQuery
    ) -> a2a_pb2.ListTasksResponse:
        status = query.status
        threshold_key = query.threshold_key
        if threshold_key is not None:
            lo_chunk = bisect.bisect_right(index.min_keys, threshold_key) - 1
            lo_chunk = max(lo_chunk, 0)
            lo_pos = (
                bisect.bisect_left(index.chunks[lo_chunk].keys, threshold_key)
                if index.chunks
                else 0
            )
        else:
            lo_chunk = 0
            lo_pos = 0

        total_size = index.count_status_from(status, lo_chunk, lo_pos)
        if total_size == 0:
            if query.legacy_task_id is not None:
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            return a2a_pb2.ListTasksResponse(
                tasks=[], total_size=0, page_size=query.page_size
            )

        start_offset = 0
        if query.after_key is not None:
            start_offset = index.count_status_at_or_after(
                status, threshold_key, query.after_key
            )
        elif query.legacy_task_id is not None:
            meta_entry = index.meta.get(query.legacy_task_id)
            if meta_entry is None or meta_entry[3] != status:
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            legacy_key: _SortKey = (
                meta_entry[0],
                meta_entry[1],
                query.legacy_task_id,
            )
            if threshold_key is not None and legacy_key < threshold_key:
                raise InvalidParamsError(
                    f'Invalid page token: {query.page_token}'
                )
            start_offset = (
                index.count_status_at_or_after(
                    status, threshold_key, legacy_key
                )
                - 1
            )

        page_tasks, page_keys = index.collect_status_desc(
            status, lo_chunk, lo_pos, start_offset, query.page_size
        )
        return _build_response(
            page_tasks, page_keys, total_size, start_offset, query.page_size
        )

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        """Deletes a task from the in-memory store by ID, for the given owner."""
        owner = self.owner_resolver(context)
        with self.lock:
            logger.debug(
                'Attempting to delete task with id: %s for owner %s',
                task_id,
                owner,
            )

            owner_tasks = self._get_owner_tasks(owner)
            if task_id not in owner_tasks:
                logger.warning(
                    'Attempted to delete nonexistent task with id: %s for owner %s',
                    task_id,
                    owner,
                )
                return

            del owner_tasks[task_id]
            index = self._indices.get(owner)
            if index is not None:
                index.delete(task_id)
                if not owner_tasks:
                    del self._indices[owner]
            logger.debug(
                'Task %s deleted successfully for owner %s.', task_id, owner
            )
            if not owner_tasks:
                del self.tasks[owner]
                logger.debug('Removed empty owner %s from store.', owner)


class InMemoryTaskStore(TaskStore):
    """In-memory implementation of TaskStore.

    Can optionally use CopyingTaskStoreAdapter to wrap the internal dictionary-based
    implementation, preventing shared mutable state issues by always returning and
    storing deep copies.
    """

    def __init__(
        self,
        owner_resolver: OwnerResolver = resolve_user_scope,
        use_copying: bool = True,
    ) -> None:
        """Initializes the InMemoryTaskStore.

        Args:
            owner_resolver: Resolver for task owners.
            use_copying: If True, the store will return and save deep copies of tasks.
              Copying behavior is consistent with database task stores.
        """
        self._impl = _InMemoryTaskStoreImpl(owner_resolver=owner_resolver)
        self._store: TaskStore = (
            CopyingTaskStoreAdapter(self._impl) if use_copying else self._impl
        )

    async def save(self, task: Task, context: ServerCallContext) -> None:
        """Saves or updates a task in the store."""
        await self._store.save(task, context)

    async def get(
        self, task_id: str, context: ServerCallContext
    ) -> Task | None:
        """Retrieves a task from the store by ID."""
        return await self._store.get(task_id, context)

    async def list(
        self,
        params: a2a_pb2.ListTasksRequest,
        context: ServerCallContext,
    ) -> a2a_pb2.ListTasksResponse:
        """Retrieves a list of tasks from the store."""
        # ListTasksResponse(tasks=...) already copies every Task proto, so
        # delegating directly avoids a redundant second deep copy when
        # CopyingTaskStoreAdapter is enabled.
        return await self._impl.list(params, context)

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        """Deletes a task from the store by ID."""
        await self._store.delete(task_id, context)
