"""Policy-driven cache for reusable resource stores.

Manages cached CPU (or other resource-owned) backing storage for
multiple independent resources (models, adapters, etc.). A finite cache
budget evicts inactive entries according to the configured
:class:`EvictionPolicy` until room is available. An unbounded cache retains
built stores until explicit eviction. Leased entries are never evicted.

Design highlights
-----------------
- **Store-only.** The cache builds, accounts for, leases, and evicts
  :class:`ResourceStore` instances. It does not create runtime bindings,
  choose devices, or know how one resource is applied to another.
- **Structural specs.** Cache entries implement :class:`ResourceSpec`; concrete
  specs are independent frozen dataclasses rather than an inheritance tree.
- **Reference-counted leases.** A lease protects its store from eviction.
  Multiple callers may lease the same cached store concurrently; whether its
  value supports overlapping use is a separate policy owned by that resource.
- **Transactional budgeted admission, with one caveat.** Eviction is just a
  reference drop (no failure path) — host memory is freed when GC runs
  on the dropped store. **Store factory failure** preserves explicit (and
  previously built) registrations, rolls back failed initial auto-registrations
  from :meth:`ResourceCache.lease`, and leaves any pre-eviction *committed*
  — the cache evicts inactive entries to give the factory a
  predictable host-memory budget for capture, and those evictions
  are not rolled back if the factory raises (rolling back would
  mean recapturing the just-released weights, which can OOM the host
  allocator). The cache stays internally consistent; the cost is
  some warm cached entries disappearing.
- **No runtime or GPU lifecycle.** A configured ``max_cache_bytes`` limit
  applies only to logical cached backing. Activation and GPU
  residency belong to resources and consumers such as
  :class:`~piper_offload.ModelOffloader` and
  :class:`~piper_offload.ModelCache`.
- **Policy interface.** Host-cache eviction is delegated to an
  :class:`EvictionPolicy`; the default preserves LRU eviction.
- **Coarse thread-safety.** Public cache operations are protected by an
  instance lock. Factory/build and lease accounting are serialized; the
  lock is released while caller code holds a lease.

Instance-owned (not global) so it's library-friendly and embeddable.
"""

import contextlib
import threading
from collections import OrderedDict
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .protocols import ResourceSpec, ResourceStore

# ---------------------------------------------------------------------------
# Public dataclasses and policy interfaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResourceInfo:
    """Per-key state returned by :meth:`ResourceCache.info`.

    A model with unfinished device cleanup retains a lease after its callers leave.
    """

    key: str
    estimated_cache_bytes: int
    cache_bytes: int | None  # None when not built (registered but never used)
    cached: bool
    lease_count: int


@dataclass(frozen=True, slots=True)
class EvictionCandidate:
    """Cache-owned view of one currently evictable inactive entry."""

    key: str
    cache_bytes: int
    estimated_cache_bytes: int


@dataclass(frozen=True, slots=True)
class EvictionContext:
    """Read-only eviction decision context passed to an eviction policy."""

    required_cache_bytes: int
    used_cache_bytes: int
    max_cache_bytes: int
    candidates: tuple[EvictionCandidate, ...]

    @property
    def bytes_to_free(self) -> int:
        """Minimum cache bytes that must be evicted to admit the incoming entry."""
        return max(
            0,
            self.used_cache_bytes + self.required_cache_bytes - self.max_cache_bytes,
        )


class EvictionPolicy(Protocol):
    """Policy interface for inactive cached-entry eviction.

    The cache owns the authoritative candidate set and byte accounting.
    Policy state is advisory preference/history such as LRU order, LFU
    counters, priorities, or scoring weights.

    Methods are called by :class:`ResourceCache` while holding its instance
    lock, so policy implementations do not need their own locking unless
    they are shared outside the cache.
    """

    def mark_active(self, key: str) -> None:
        """Record that ``key`` is no longer inactive."""
        ...

    def mark_inactive(self, key: str) -> None:
        """Record that ``key`` became inactive."""
        ...

    def discard(self, key: str) -> None:
        """Remove ``key`` from all policy state."""
        ...

    def choose_victims(self, context: EvictionContext) -> tuple[str, ...]:
        """Return unique candidate keys totaling at least ``context.bytes_to_free``.

        Invalid or insufficient selections raise :class:`EvictionPolicyError`
        before the cache evicts any entry.
        """
        ...


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CacheError(RuntimeError):
    """Base for all cache errors."""


class ResourceNotRegisteredError(CacheError):
    """``lease(str)`` called for a key that has no registration."""


class DuplicateResourceKeyError(CacheError):
    """``register(spec)`` called for a key that is already registered
    (without ``replace=True``)."""


class ResourceTooLargeError(CacheError):
    """Even after evicting all inactive entries, the requested resource
    cannot fit in the budget."""

    def __init__(
        self,
        *,
        required: int,
        used: int,
        limit: int,
    ) -> None:
        short = used + required - limit
        super().__init__(
            f"Cannot admit resource: needs {required} bytes, {used}/{limit} already used (short by {short})."
        )
        self.required = required
        self.used = used
        self.limit = limit


class ResourceLeasedError(CacheError):
    """A cache mutation targeted one or more currently leased entries."""


class ResourceCachedError(CacheError):
    """A registration mutation required an explicit store eviction."""


class EvictionPolicyError(CacheError):
    """An :class:`EvictionPolicy` returned invalid or insufficient victims."""


# ---------------------------------------------------------------------------
# Default policy implementations
# ---------------------------------------------------------------------------


class LRUEvictionPolicy:
    """Default eviction policy: evict least-recently-used inactive keys."""

    def __init__(self) -> None:
        self._inactive_order: OrderedDict[str, None] = OrderedDict()

    def mark_active(self, key: str) -> None:
        self._inactive_order.pop(key, None)

    def mark_inactive(self, key: str) -> None:
        self._inactive_order.pop(key, None)
        self._inactive_order[key] = None

    def discard(self, key: str) -> None:
        self._inactive_order.pop(key, None)

    def choose_victims(self, context: EvictionContext) -> tuple[str, ...]:
        if context.bytes_to_free <= 0:
            return ()
        chosen: list[str] = []
        freed = 0
        # Zero-byte entries (e.g. ordinary heap-object wrappers)
        # free nothing, so evicting them can never help admit an entry.
        candidate_bytes = {
            candidate.key: candidate.cache_bytes for candidate in context.candidates if candidate.cache_bytes > 0
        }
        ordered_keys = [key for key in self._inactive_order if key in candidate_bytes]
        ordered_key_set = set(ordered_keys)
        ordered_keys.extend(key for key in candidate_bytes if key not in ordered_key_set)
        for key in ordered_keys:
            chosen.append(key)
            freed += candidate_bytes[key]
            if freed >= context.bytes_to_free:
                break
        return tuple(chosen)


# ---------------------------------------------------------------------------
# Internal entry state
# ---------------------------------------------------------------------------


@runtime_checkable
class _RetainsCacheLease(Protocol):
    @property
    def _retains_cache_lease(self) -> bool:
        """Whether unfinished work still needs the store after caller leases end."""
        ...


@dataclass
class _Entry:
    spec: ResourceSpec[Any]
    store: ResourceStore | None = None
    cache_bytes: int = 0  # actual, post-build
    caller_leases: int = 0

    @property
    def lease_count(self) -> int:
        if self.caller_leases:
            return self.caller_leases
        store = self.store
        return int(isinstance(store, _RetainsCacheLease) and store._retains_cache_lease)

    @property
    def in_use(self) -> bool:
        return self.lease_count > 0


# ---------------------------------------------------------------------------
# ResourceCache
# ---------------------------------------------------------------------------


class ResourceCache:
    """Policy-driven pool over :class:`ResourceStore` instances.

    Parameters
    ----------
    max_cache_bytes:
        Optional total budget for cached resource backing storage. ``None``
        keeps every built store until explicit eviction or unregistration.
    eviction_policy:
        Optional inactive-entry eviction policy. Defaults to
        :class:`LRUEvictionPolicy`. The cache owns the policy instance
        and calls it while holding the cache lock.
    """

    def __init__(
        self,
        max_cache_bytes: int | None,
        *,
        eviction_policy: EvictionPolicy | None = None,
    ) -> None:
        if max_cache_bytes is not None and max_cache_bytes < 0:
            raise ValueError(f"max_cache_bytes must be >= 0, got {max_cache_bytes}")
        self._max_cache_bytes = max_cache_bytes
        self._entries: dict[str, _Entry] = {}
        self._eviction = eviction_policy if eviction_policy is not None else LRUEvictionPolicy()
        self._lock = threading.RLock()
        self._used_bytes = 0


    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def max_cache_bytes(self) -> int | None:
        with self._lock:
            return self._max_cache_bytes

    @max_cache_bytes.setter
    def max_cache_bytes(self, value: int) -> None:
        self.resize(value)

    @property
    def used_cache_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    @property
    def available_cache_bytes(self) -> int | None:
        """Current cache-budget headroom."""
        with self._lock:
            return self._available_cache_bytes

    @property
    def _available_cache_bytes(self) -> int | None:
        if self._max_cache_bytes is None:
            return None
        return self._max_cache_bytes - self._used_bytes

    def resize(self, max_cache_bytes: int) -> None:
        """Change the cache budget at runtime.

        Growing the budget preserves every cached entry. Shrinking evicts
        inactive entries according to the configured eviction policy until
        usage fits the new budget. If leased entries prevent the cache from
        reaching the requested size, the resize fails atomically with
        :class:`ResourceTooLargeError`: the previous budget remains in effect
        and no entries are evicted.

        Assigning :attr:`max_cache_bytes` is equivalent to calling this
        method.
        """
        if max_cache_bytes < 0:
            raise ValueError(f"max_cache_bytes must be >= 0, got {max_cache_bytes}")

        with self._lock:
            previous_max_cache_bytes = self._max_cache_bytes
            if max_cache_bytes == previous_max_cache_bytes:
                return

            self._max_cache_bytes = max_cache_bytes
            try:
                # A zero-byte admission asks the existing policy machinery to
                # evict only enough inactive storage to bring current usage
                # under the new limit.
                self._evict_to_fit(0)
            except BaseException:
                self._max_cache_bytes = previous_max_cache_bytes
                raise

    def register(self, spec: ResourceSpec[Any], *, replace: bool = False) -> None:
        """Register a lazy store factory without building it.

        Idempotent only with ``replace=True``: re-registering an
        existing key without ``replace`` raises
        :class:`DuplicateResourceKeyError`. With ``replace=True``, any
        existing cached entry is evicted first (which raises
        :class:`ResourceLeasedError` if the key is leased).
        """
        with self._lock:
            if spec.estimated_cache_bytes < 0:
                raise ValueError(f"spec.estimated_cache_bytes must be >= 0, got {spec.estimated_cache_bytes}")
            existing = self._entries.get(spec.key)
            if existing is not None:
                if not replace:
                    raise DuplicateResourceKeyError(f"{spec.key!r} is already registered")
                if existing.in_use:
                    raise ResourceLeasedError(
                        f"cannot replace leased registration {spec.key!r} (leases={existing.lease_count})"
                    )
                if existing.store is not None:
                    self._evict_inactive(spec.key)
            self._entries[spec.key] = _Entry(spec=spec)

    def unregister(self, key: str, *, evict: bool = True) -> None:
        """Drop a registration. If a built store exists and
        ``evict=True`` (default), evict it; otherwise raise
        :class:`ResourceCachedError` if eviction is disabled, or
        :class:`ResourceLeasedError` if it is leased."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            if entry.in_use:
                raise ResourceLeasedError(
                    f"cannot unregister leased resource {key!r} (leases={entry.lease_count})"
                )
            if entry.store is not None:
                if not evict:
                    raise ResourceCachedError(
                        f"{key!r} has a built store; pass evict=True to release it"
                    )
                self._evict_inactive(key)
            del self._entries[key]

    @contextlib.contextmanager
    def lease[T](
        self,
        resource: str | ResourceSpec[T],
    ) -> Generator[T]:
        """Lease a cached value, building its store on a cache miss.

        A lease protects the store from eviction for the duration of the
        context. Runtime binding and device activation are caller-owned.
        Passing a spec auto-registers it when its key is not yet known; if the
        initial build fails, that auto-registration is rolled back so a
        transient failure does not pin a stale spec under ``spec.key``.
        Explicit registrations via :meth:`register` are preserved on build
        failure.
        """
        with self._lock:
            entry, auto_registered = self._get_entry(resource)
            try:
                self._ensure_store(entry)
            except BaseException:
                if (
                    auto_registered
                    and self._entries.get(entry.spec.key) is entry
                    and entry.store is None
                    and not entry.in_use
                ):
                    del self._entries[entry.spec.key]
                raise
            store = entry.store
            assert store is not None
            entry.caller_leases += 1
            self._eviction.mark_active(entry.spec.key)
        try:
            yield entry.spec.value(store)
        finally:
            with self._lock:
                entry.caller_leases -= 1
                self._mark_inactive_if_unleased(entry)

    @contextlib.contextmanager
    def lease_many(
        self,
        resources: Sequence[str | ResourceSpec[Any]],
    ) -> Generator[tuple[Any, ...]]:
        """Lease resources in order and release them in reverse order.

        Earlier resources are protected before later stores are admitted,
        making dependent admission safe without teaching the cache about
        the dependency itself.
        """
        with contextlib.ExitStack() as stack:
            yield tuple(stack.enter_context(self.lease(resource)) for resource in resources)

    def evict(self, key: str) -> None:
        """Manually evict one unleased cached entry. Raises
        :class:`ResourceLeasedError` if leased, no-op if not cached."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.store is None:
                return
            if entry.in_use:
                raise ResourceLeasedError(f"cannot evict leased resource {key!r}")
            self._evict_inactive(key)

    def evict_bytes(self, bytes_to_free: int) -> int:
        """Evict inactive entries totaling at least ``bytes_to_free``.

        Victims are selected by the configured eviction policy and whole
        entries are released, so the returned byte count can exceed the
        request. If leased entries prevent satisfying the request, all
        available inactive bytes are evicted and the smaller actual count is
        returned. The configured cache budget is unchanged.
        """
        if bytes_to_free < 0:
            raise ValueError(f"bytes_to_free must be >= 0, got {bytes_to_free}")
        if bytes_to_free == 0:
            return 0

        with self._lock:
            candidates = self._eviction_candidates()
            target = min(bytes_to_free, sum(candidate.cache_bytes for candidate in candidates))
            if target == 0:
                return 0

            # Give the policy a one-shot budget for this request.
            context = EvictionContext(
                required_cache_bytes=0,
                used_cache_bytes=self._used_bytes,
                max_cache_bytes=self._used_bytes - target,
                candidates=candidates,
            )
            freed = 0
            for victim in self._validated_victims(context):
                self._evict_inactive(victim.key)
                freed += victim.cache_bytes
                if freed >= target:
                    break
            return freed

    def clear(self) -> None:
        """Evict all unleased entries. Registrations are preserved.
        Raises :class:`ResourceLeasedError` if any entry is leased."""
        with self._lock:
            active = [k for k, e in self._entries.items() if e.in_use]
            if active:
                raise ResourceLeasedError(
                    f"cannot clear while resources are leased: {active}"
                )
            for key in (candidate.key for candidate in self._eviction_candidates()):
                self._evict_inactive(key)

    def info(self, key: str) -> ResourceInfo:
        """Return per-key state. Raises :class:`ResourceNotRegisteredError`
        if unknown."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise ResourceNotRegisteredError(f"{key!r} is not registered")
            return ResourceInfo(
                key=entry.spec.key,
                estimated_cache_bytes=entry.spec.estimated_cache_bytes,
                cache_bytes=entry.cache_bytes if entry.store is not None else None,
                cached=entry.store is not None,
                lease_count=entry.lease_count,
            )

    # ------------------------------------------------------------------
    # Lease lifecycle
    # ------------------------------------------------------------------

    def _get_entry(self, resource: str | ResourceSpec[Any]) -> tuple[_Entry, bool]:
        """Resolve a resource key/spec to ``(entry, auto_registered)``."""
        spec = None if isinstance(resource, str) else resource
        key = resource if isinstance(resource, str) else resource.key

        entry = self._entries.get(key)
        if entry is not None:
            return entry, False
        if spec is None:
            raise ResourceNotRegisteredError(
                f"{key!r} is not registered; pass a ResourceSpec to lease() or call register() first"
            )
        self.register(spec)
        return self._entries[key], True

    def _ensure_store(self, entry: _Entry) -> None:
        """Build and cache the store if this is a cache miss."""
        if entry.store is None:
            self._build_into_entry(entry)

    def _mark_inactive_if_unleased(self, entry: _Entry) -> None:
        if entry.store is not None and not entry.in_use:
            self._eviction.mark_inactive(entry.spec.key)

    # ------------------------------------------------------------------
    # Build & accounting
    # ------------------------------------------------------------------

    def _build_into_entry(self, entry: _Entry) -> None:
        """Cache miss: pre-evict, build, validate, commit accounting.

        Pre-build eviction trusts the estimate. After construction,
        a negative ``cache_bytes`` is rejected and an over-estimate
        triggers further eviction (which can fail with
        :class:`ResourceTooLargeError`). Failed admission releases the local
        store reference before propagating the error.
        """
        estimate = entry.spec.estimated_cache_bytes
        self._evict_to_fit(estimate)
        store = entry.spec.build_store()

        try:
            actual = store.cache_bytes
            if actual < 0:
                raise CacheError(
                    f"store.cache_bytes for {entry.spec.key!r} returned {actual} (must be >= 0)",
                )
            if actual > estimate:
                self._evict_to_fit(actual)
        except BaseException:
            del store
            raise

        entry.store = store
        entry.cache_bytes = actual
        self._used_bytes += actual
        self._eviction.mark_inactive(entry.spec.key)

    # ------------------------------------------------------------------
    # Eviction & release
    # ------------------------------------------------------------------

    def _eviction_candidates(self) -> tuple[EvictionCandidate, ...]:
        candidates: list[EvictionCandidate] = []
        for key, entry in self._entries.items():
            if entry.store is None or entry.in_use:
                continue
            candidates.append(
                EvictionCandidate(
                    key=key,
                    cache_bytes=entry.cache_bytes,
                    estimated_cache_bytes=entry.spec.estimated_cache_bytes,
                )
            )
        return tuple(candidates)

    def _fits_in_budget(self, required_cache_bytes: int) -> bool:
        available = self._available_cache_bytes
        return available is None or required_cache_bytes <= available

    def _evict_to_fit(self, required_cache_bytes: int) -> None:
        """Evict inactive entries so ``required_cache_bytes`` fits.
        Raises :class:`ResourceTooLargeError` when leased entries block
        sufficient eviction."""
        if self._fits_in_budget(required_cache_bytes):
            return

        limit = self._max_cache_bytes
        assert limit is not None
        context = EvictionContext(
            required_cache_bytes=required_cache_bytes,
            used_cache_bytes=self._used_bytes,
            max_cache_bytes=limit,
            candidates=self._eviction_candidates(),
        )
        if sum(candidate.cache_bytes for candidate in context.candidates) < context.bytes_to_free:
            raise ResourceTooLargeError(
                required=required_cache_bytes,
                used=self._used_bytes,
                limit=limit,
            )
        for victim in self._validated_victims(context):
            # Releasing a store can free other entries through its finalizer.
            if self._fits_in_budget(required_cache_bytes):
                break
            self._evict_inactive(victim.key)

    def _validated_victims(self, context: EvictionContext) -> list[EvictionCandidate]:
        """Resolve the entire policy selection before allowing any eviction."""
        remaining = {candidate.key: candidate for candidate in context.candidates}
        victims: list[EvictionCandidate] = []
        for key in self._eviction.choose_victims(context):
            candidate = remaining.pop(key, None)
            if candidate is None:
                raise EvictionPolicyError("eviction policy chose invalid victims")
            victims.append(candidate)

        selected_bytes = sum(victim.cache_bytes for victim in victims)
        if selected_bytes < context.bytes_to_free:
            raise EvictionPolicyError(
                "eviction policy chose insufficient victims "
                f"selected {selected_bytes} bytes, need {context.bytes_to_free}",
            )
        return victims

    def _evict_inactive(self, key: str) -> None:
        """Release an inactive store and deduct its bytes from the cache."""
        entry = self._entries[key]
        assert entry.store is not None
        assert not entry.in_use
        bytes_freed = entry.cache_bytes
        entry.store = None
        entry.cache_bytes = 0
        self._eviction.discard(entry.spec.key)
        self._used_bytes -= bytes_freed
