"""Tests for the store-only :mod:`piper_offload.resource_cache` API."""

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from piper_offload import (
    CacheError,
    DuplicateResourceKeyError,
    EvictionContext,
    EvictionPolicyError,
    ModelCache,
    ResourceCache,
    ObjectSpec,
    ResourceCachedError,
    ResourceLeasedError,
    ResourceNotRegisteredError,
    ResourceSpec,
    ResourceTooLargeError,
)
from piper_offload.protocols import ResourceStore


class FakeStore:
    """In-memory fake satisfying :class:`ResourceStore`."""

    instances: list[FakeStore] = []

    def __init__(self, cache_bytes: int) -> None:
        self._cache_bytes = cache_bytes
        FakeStore.instances.append(self)

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes


@dataclass(frozen=True)
class FakeSpec:
    """Test-only structural :class:`ResourceSpec` implementation."""

    key: str
    estimated_cache_bytes: int
    factory: Callable[[], FakeStore]

    def build_store(self) -> ResourceStore:
        return self.factory()

    def value(self, store: ResourceStore) -> FakeStore:
        assert isinstance(store, FakeStore)
        return store


def _factory(
    cache_bytes: int,
    *,
    raises: BaseException | None = None,
) -> Callable[[], FakeStore]:
    def factory() -> FakeStore:
        if raises is not None:
            raise raises
        return FakeStore(cache_bytes)

    return factory


def _spec(
    key: str,
    cache_bytes: int,
    *,
    estimated_cache_bytes: int | None = None,
    raises: BaseException | None = None,
) -> ResourceSpec[FakeStore]:
    return FakeSpec(
        key=key,
        estimated_cache_bytes=(cache_bytes if estimated_cache_bytes is None else estimated_cache_bytes),
        factory=_factory(cache_bytes, raises=raises),
    )


def _is_registered(cache: ResourceCache, key: str) -> bool:
    try:
        cache.info(key)
    except ResourceNotRegisteredError:
        return False
    return True


class MRUEvictionPolicy:
    """Offer every candidate in most-recently-released order."""

    def __init__(self) -> None:
        self.inactive: list[str] = []

    def mark_active(self, key: str) -> None:
        if key in self.inactive:
            self.inactive.remove(key)

    def mark_inactive(self, key: str) -> None:
        self.mark_active(key)
        self.inactive.append(key)

    def discard(self, key: str) -> None:
        self.mark_active(key)

    def choose_victims(self, context: EvictionContext) -> tuple[str, ...]:
        candidates = {candidate.key for candidate in context.candidates}
        return tuple(key for key in reversed(self.inactive) if key in candidates)


@pytest.fixture(autouse=True)
def _reset_instances() -> None:
    FakeStore.instances.clear()


class TestConstruction:
    def test_negative_budget_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_cache_bytes"):
            ResourceCache(-1)

    def test_zero_budget_allowed(self) -> None:
        cache = ResourceCache(0)
        assert cache.max_cache_bytes == 0
        assert cache.used_cache_bytes == 0
        assert cache.available_cache_bytes == 0

    def test_unbounded_cache_retains_all_stores(self) -> None:
        cache = ResourceCache(None)

        with cache.lease(_spec("a", 75)):
            pass
        with cache.lease(_spec("b", 125)):
            pass

        assert cache.max_cache_bytes is None
        assert cache.available_cache_bytes is None
        assert cache.used_cache_bytes == 200
        assert cache.info("a").cached
        assert cache.info("b").cached


class TestResize:
    def test_grow_preserves_cached_entries(self) -> None:
        cache = ResourceCache(50)
        with cache.lease(_spec("a", 50)):
            pass

        cache.resize(100)

        assert cache.max_cache_bytes == 100
        assert cache.used_cache_bytes == 50
        assert cache.available_cache_bytes == 50
        assert cache.info("a").cached

    def test_shrink_evicts_by_configured_policy(self) -> None:
        cache = ResourceCache(100)
        for key in ("a", "b"):
            with cache.lease(_spec(key, 50)):
                pass

        cache.resize(50)

        assert cache.max_cache_bytes == 50
        assert cache.used_cache_bytes == 50
        assert cache.available_cache_bytes == 0
        assert not cache.info("a").cached
        assert cache.info("b").cached

    def test_property_assignment_resizes(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 75)):
            pass

        cache.max_cache_bytes = 50

        assert cache.max_cache_bytes == 50
        assert cache.used_cache_bytes == 0
        assert not cache.info("a").cached

    def test_shrink_blocked_by_lease_is_atomic(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("inactive", 40)):
            pass

        with cache.lease(_spec("leased", 60)):
            with pytest.raises(ResourceTooLargeError):
                cache.resize(50)

            assert cache.max_cache_bytes == 100
            assert cache.used_cache_bytes == 100
            assert cache.available_cache_bytes == 0
            assert cache.info("inactive").cached
            assert cache.info("leased").cached

    def test_negative_resize_rejected_without_changing_budget(self) -> None:
        cache = ResourceCache(100)

        with pytest.raises(ValueError, match="max_cache_bytes"):
            cache.resize(-1)

        assert cache.max_cache_bytes == 100


class TestRegistration:
    def test_registration_is_lazy_and_info_tracks_lease(self) -> None:
        cache = ResourceCache(100)
        cache.register(_spec("a", 50))
        assert FakeStore.instances == []
        info = cache.info("a")
        assert not info.cached
        assert info.cache_bytes is None
        assert info.lease_count == 0

        with cache.lease("a"):
            info = cache.info("a")
            assert info.cached
            assert info.cache_bytes == 50
            assert info.lease_count == 1

        assert cache.info("a").lease_count == 0

    def test_unknown_info_rejected(self) -> None:
        with pytest.raises(ResourceNotRegisteredError):
            ResourceCache(100).info("missing")

    def test_duplicate_registration_rejected(self) -> None:
        cache = ResourceCache(100)
        cache.register(_spec("a", 50))
        with pytest.raises(DuplicateResourceKeyError):
            cache.register(_spec("a", 50))

    def test_replace_releases_cached_store(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 50)):
            pass
        cache.register(_spec("a", 25), replace=True)
        assert cache.used_cache_bytes == 0
        assert not cache.info("a").cached

    def test_replace_rejected_while_leased(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 50)):
            with pytest.raises(ResourceLeasedError, match="leased"):
                cache.register(_spec("a", 25), replace=True)

    def test_negative_estimate_rejected(self) -> None:
        cache = ResourceCache(100)
        with pytest.raises(ValueError, match="estimated_cache_bytes"):
            cache.register(
                FakeSpec(
                    key="a",
                    estimated_cache_bytes=-1,
                    factory=_factory(0),
                )
            )

    def test_unregister_unknown_is_noop(self) -> None:
        ResourceCache(100).unregister("missing")

    def test_unregister_rejected_while_leased(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 50)):
            with pytest.raises(ResourceLeasedError, match="leased"):
                cache.unregister("a")

    def test_unregister_can_require_explicit_eviction(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 50)):
            pass
        with pytest.raises(ResourceCachedError, match="built store"):
            cache.unregister("a", evict=False)
        cache.unregister("a")
        assert not _is_registered(cache, "a")


class TestLease:
    def test_structural_spec_builds_once_across_nested_and_repeated_leases(self) -> None:
        cache = ResourceCache(100)
        # FakeSpec satisfies ResourceSpec without inheriting from it.
        spec = _spec("a", 50)
        with cache.lease(spec) as first:
            assert isinstance(first, FakeStore)
            assert cache.info("a").lease_count == 1
            with cache.lease("a") as nested:
                assert nested is first
                assert cache.info("a").lease_count == 2
            assert cache.info("a").lease_count == 1
        assert cache.info("a").lease_count == 0

        with cache.lease("a") as second:
            assert second is first
            assert cache.info("a").lease_count == 1
        assert len(FakeStore.instances) == 1
        assert cache.info("a").lease_count == 0

    def test_unknown_key_rejected(self) -> None:
        cache = ResourceCache(100)
        with pytest.raises(ResourceNotRegisteredError, match="lease"):
            with cache.lease("missing"):
                pass

    def test_value_failure_releases_lease(self) -> None:
        class RaisingSpec(FakeSpec):
            def value(self, store: ResourceStore) -> FakeStore:
                raise RuntimeError("value boom")

        cache = ResourceCache(100)
        spec = RaisingSpec(
            key="a",
            estimated_cache_bytes=50,
            factory=_factory(50),
        )
        with pytest.raises(RuntimeError, match="value boom"):
            with cache.lease(spec):
                pass
        assert cache.info("a").lease_count == 0
        assert cache.info("a").cached

    def test_evict_and_clear_rejected_while_leased(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 50)):
            with pytest.raises(ResourceLeasedError, match="leased"):
                cache.evict("a")
            with pytest.raises(ResourceLeasedError, match="leased"):
                cache.clear()


class TestLeaseMany:
    def test_leases_in_order_and_releases_in_reverse(self) -> None:
        events: list[str] = []

        class RecordingPolicy(MRUEvictionPolicy):
            def mark_active(self, key: str) -> None:
                events.append(f"active:{key}")
                super().mark_active(key)

            def mark_inactive(self, key: str) -> None:
                events.append(f"inactive:{key}")
                super().mark_inactive(key)

        cache = ResourceCache(100, eviction_policy=RecordingPolicy())
        with cache.lease_many([_spec("a", 40), _spec("b", 40)]) as stores:
            assert len(stores) == 2
            assert cache.info("a").lease_count == 1
            assert cache.info("b").lease_count == 1

        release_events = [event for event in events if event.startswith("inactive:")]
        assert release_events[-2:] == ["inactive:b", "inactive:a"]

    def test_earlier_lease_is_protected_during_later_admission(self) -> None:
        cache = ResourceCache(100)
        with pytest.raises(ResourceTooLargeError):
            with cache.lease_many([_spec("dependency", 40), _spec("owner", 80)]):
                pass
        assert cache.info("dependency").cached
        assert cache.info("dependency").lease_count == 0
        assert not _is_registered(cache, "owner")

    def test_partial_failure_releases_earlier_leases(self) -> None:
        cache = ResourceCache(100)
        bad = _spec("bad", 40, raises=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            with cache.lease_many([_spec("a", 40), bad]):
                pass
        assert cache.info("a").lease_count == 0


class TestEviction:
    def test_model_cache_inherits_evict_bytes(self) -> None:
        cache = ModelCache()
        with cache.lease(_spec("model", 50)):
            pass

        assert cache.evict_bytes(25) == 50
        assert cache.max_cache_bytes is None
        assert cache.used_cache_bytes == 0
        assert not cache.info("model").cached

    def test_evict_bytes_uses_lru_without_bounding_cache(self) -> None:
        cache = ResourceCache(None)
        for key, size in (("a", 40), ("b", 30), ("c", 50)):
            with cache.lease(_spec(key, size)):
                pass

        assert cache.evict_bytes(50) == 70

        assert cache.max_cache_bytes is None
        assert cache.used_cache_bytes == 50
        assert not cache.info("a").cached
        assert not cache.info("b").cached
        assert cache.info("c").cached

    def test_evict_bytes_uses_configured_policy(self) -> None:
        cache = ResourceCache(100, eviction_policy=MRUEvictionPolicy())
        for key, size in (("a", 40), ("b", 60)):
            with cache.lease(_spec(key, size)):
                pass

        assert cache.evict_bytes(30) == 60
        assert cache.max_cache_bytes == 100
        assert cache.info("a").cached
        assert not cache.info("b").cached

    def test_evict_bytes_returns_partial_count_when_entries_are_leased(
        self,
    ) -> None:
        cache = ResourceCache(None)
        with cache.lease(_spec("inactive", 40)):
            pass

        with cache.lease(_spec("leased", 60)):
            assert cache.evict_bytes(80) == 40
            assert cache.used_cache_bytes == 60
            assert not cache.info("inactive").cached
            assert cache.info("leased").cached

    def test_evict_bytes_rejects_negative_request(self) -> None:
        cache = ResourceCache(None)
        with cache.lease(_spec("a", 50)):
            pass

        with pytest.raises(ValueError, match="bytes_to_free"):
            cache.evict_bytes(-1)

        assert cache.used_cache_bytes == 50
        assert cache.info("a").cached

    @pytest.mark.parametrize(
        ("victims", "message"),
        [((), "insufficient"), (("a", "unknown"), "invalid")],
    )
    def test_evict_bytes_validates_policy_before_eviction(
        self, victims: tuple[str, ...], message: str
    ) -> None:
        class InvalidPolicy(MRUEvictionPolicy):
            def choose_victims(
                self,
                context: EvictionContext,
            ) -> tuple[str, ...]:
                return victims

        cache = ResourceCache(None, eviction_policy=InvalidPolicy())
        with cache.lease(_spec("a", 50)):
            pass

        with pytest.raises(EvictionPolicyError, match=message):
            cache.evict_bytes(25)

        assert cache.used_cache_bytes == 50
        assert cache.info("a").cached

    def test_lru_evicts_oldest_released_store(self) -> None:
        cache = ResourceCache(100)
        for key in ("a", "b"):
            with cache.lease(_spec(key, 50)):
                pass
        with cache.lease(_spec("c", 50)):
            pass
        assert not cache.info("a").cached
        assert cache.info("b").cached
        assert cache.info("c").cached

    def test_recent_reuse_refreshes_lru(self) -> None:
        cache = ResourceCache(100)
        for key in ("a", "b"):
            with cache.lease(_spec(key, 50)):
                pass
        with cache.lease("a"):
            pass
        with cache.lease(_spec("c", 50)):
            pass
        assert cache.info("a").cached
        assert not cache.info("b").cached

    def test_admission_rechecks_room_after_releasing_a_store(self) -> None:
        cache = ResourceCache(100)

        class Owner:
            def __del__(self) -> None:
                cache.evict("dependent")

        with cache.lease(ObjectSpec(key="owner", factory=Owner, estimated_cache_bytes=50)):
            pass
        with cache.lease(_spec("dependent", 50)):
            pass

        with cache.lease(_spec("incoming", 100)):
            assert cache.used_cache_bytes == 100
            assert not cache.info("dependent").cached

    def test_custom_policy_controls_victim(self) -> None:
        cache = ResourceCache(100, eviction_policy=MRUEvictionPolicy())
        for key in ("a", "b"):
            with cache.lease(_spec(key, 50)):
                pass
        with cache.lease(_spec("c", 50)):
            pass
        assert cache.info("a").cached
        assert not cache.info("b").cached

    @pytest.mark.parametrize(
        ("victims", "message"),
        [
            pytest.param(("unknown",), "invalid", id="unknown"),
            pytest.param(("a", "a"), "invalid", id="duplicate"),
            pytest.param((), "insufficient", id="insufficient"),
        ],
    )
    def test_invalid_policy_victims_rejected(
        self, victims: tuple[str, ...], message: str
    ) -> None:
        class InvalidPolicy(MRUEvictionPolicy):
            def choose_victims(self, context: EvictionContext) -> tuple[str, ...]:
                return victims

        cache = ResourceCache(50, eviction_policy=InvalidPolicy())
        with cache.lease(_spec("a", 50)):
            pass
        with pytest.raises(EvictionPolicyError, match=message):
            with cache.lease(_spec("b", 50)):
                pass
        assert cache.info("a").cached
        assert not _is_registered(cache, "b")
        assert cache.used_cache_bytes == 50

    def test_resource_larger_than_budget_rejected(self) -> None:
        cache = ResourceCache(50)
        with pytest.raises(ResourceTooLargeError):
            with cache.lease(_spec("a", 51)):
                pass

    def test_leased_store_blocks_eviction(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 75)):
            with pytest.raises(ResourceTooLargeError):
                with cache.lease(_spec("b", 50)):
                    pass


class TestFailuresAndAccounting:
    def test_auto_registered_factory_failure_rolls_back_and_allows_retry_with_new_spec(self) -> None:
        cache = ResourceCache(100)
        failing = _spec("content:abc", 50, raises=FileNotFoundError("location 1 gone"))
        with pytest.raises(FileNotFoundError, match="location 1 gone"):
            with cache.lease(failing):
                pass
        assert not _is_registered(cache, "content:abc")
        assert cache.used_cache_bytes == 0

        healthy = _spec("content:abc", 50)
        with cache.lease(healthy) as store:
            assert isinstance(store, FakeStore)
            assert cache.info("content:abc").lease_count == 1
        assert cache.info("content:abc").cached
        assert cache.used_cache_bytes == 50

    def test_auto_registered_factory_failure_rollback_preserves_reentrant_replacement(self) -> None:
        cache = ResourceCache(100)
        replacement = _spec("reentrant", 30)

        def reentrant_failing() -> FakeStore:
            cache.register(replacement, replace=True)
            raise RuntimeError("boom after replace")

        bad = FakeSpec(key="reentrant", estimated_cache_bytes=50, factory=reentrant_failing)
        with pytest.raises(RuntimeError, match="boom after replace"):
            with cache.lease(bad):
                pass
        assert _is_registered(cache, "reentrant")
        with cache.lease("reentrant") as store:
            assert store.cache_bytes == 30

    def test_reentrant_lease_success_inside_failing_build_preserves_cached_store(self) -> None:
        cache = ResourceCache(100)
        attempts = 0

        def build() -> FakeStore:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                with cache.lease("nested") as inner:
                    assert inner.cache_bytes == 40
                raise RuntimeError("outer failed after inner succeeded")
            return FakeStore(40)

        spec = FakeSpec(key="nested", estimated_cache_bytes=40, factory=build)
        with pytest.raises(RuntimeError, match="outer failed after inner succeeded"):
            with cache.lease(spec):
                pass
        assert cache.info("nested").cached
        assert cache.info("nested").lease_count == 0
        assert cache.used_cache_bytes == 40

    def test_evicted_auto_registered_entry_preserves_registration_on_rebuild_failure(self) -> None:
        cache = ResourceCache(100)
        should_fail = False

        def flaky() -> FakeStore:
            if should_fail:
                raise RuntimeError("transient rebuild failure")
            return FakeStore(50)

        spec = FakeSpec(key="flaky", estimated_cache_bytes=50, factory=flaky)
        with cache.lease(spec):
            pass
        cache.evict("flaky")
        assert _is_registered(cache, "flaky") and not cache.info("flaky").cached

        should_fail = True
        with pytest.raises(RuntimeError, match="transient rebuild failure"):
            with cache.lease("flaky"):
                pass
        assert _is_registered(cache, "flaky") and not cache.info("flaky").cached

    def test_concurrent_failed_auto_registration_allows_peer_retry(self) -> None:
        cache = ResourceCache(100)
        started = threading.Event()
        release = threading.Event()

        def slow_fail() -> FakeStore:
            started.set()
            release.wait(timeout=2)
            raise FileNotFoundError("location 1 gone")

        bad = FakeSpec(key="shared", estimated_cache_bytes=50, factory=slow_fail)
        good = _spec("shared", 50)
        errors: queue.Queue[BaseException] = queue.Queue()
        results: queue.Queue[FakeStore] = queue.Queue()

        def worker_a() -> None:
            try:
                with cache.lease(bad):
                    pass
            except BaseException as exc:
                errors.put(exc)

        def worker_b() -> None:
            started.wait(timeout=2)
            release.set()
            with cache.lease(good) as store:
                results.put(store)

        ta = threading.Thread(target=worker_a)
        tb = threading.Thread(target=worker_b)
        ta.start()
        tb.start()
        ta.join(timeout=2)
        tb.join(timeout=2)
        assert not ta.is_alive() and not tb.is_alive()
        assert isinstance(errors.get_nowait(), FileNotFoundError)
        assert results.get_nowait().cache_bytes == 50
        assert cache.info("shared").cached

    def test_model_cache_use_rolls_back_failed_auto_registration_for_retry(self) -> None:
        import torch
        from piper_offload import ModelSpec

        cache = ModelCache()

        def missing_factory() -> torch.nn.Module:
            raise FileNotFoundError("shard vanished")

        bad_spec = ModelSpec(key="sha256:model", factory=missing_factory)
        with pytest.raises(FileNotFoundError, match="shard vanished"):
            with cache.use(bad_spec, device="cpu"):
                pass
        assert not _is_registered(cache, "sha256:model")

        good_spec = ModelSpec(
            key="sha256:model",
            factory=lambda: torch.nn.Linear(4, 4, bias=False).eval().requires_grad_(False),
        )
        with cache.use(good_spec, device="cpu") as model:
            assert isinstance(model, torch.nn.Linear)
        cache.clear()

    def test_factory_failure_preserves_registration(self) -> None:
        cache = ResourceCache(100)
        spec = _spec("bad", 50, raises=RuntimeError("boom"))
        cache.register(spec)
        with pytest.raises(RuntimeError, match="boom"):
            with cache.lease(spec):
                pass
        assert _is_registered(cache, "bad")
        assert not cache.info("bad").cached
        assert cache.used_cache_bytes == 0

    def test_factory_failure_after_pre_eviction_keeps_eviction(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("warm", 100)):
            pass
        bad = _spec("bad", 100, raises=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            with cache.lease(bad):
                pass
        assert not cache.info("warm").cached
        assert not _is_registered(cache, "bad")

    def test_negative_actual_size_rejected(self) -> None:
        cache = ResourceCache(100)
        with pytest.raises(CacheError, match="cache_bytes"):
            with cache.lease(_spec("bad", -1, estimated_cache_bytes=10)):
                pass
        assert not _is_registered(cache, "bad")
        assert cache.used_cache_bytes == 0

    def test_actual_smaller_than_estimate_uses_actual(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("a", 25, estimated_cache_bytes=75)):
            pass
        assert cache.used_cache_bytes == 25

    def test_actual_larger_than_estimate_evicts_more(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(_spec("filler", 50)):
            pass
        with cache.lease(_spec("big", 75, estimated_cache_bytes=25)):
            pass
        assert not cache.info("filler").cached
        assert cache.used_cache_bytes == 75

    def test_actual_larger_than_budget_is_rejected(self) -> None:
        cache = ResourceCache(100)
        with pytest.raises(ResourceTooLargeError):
            with cache.lease(_spec("big", 125, estimated_cache_bytes=25)):
                pass
        assert not _is_registered(cache, "big")
        assert cache.used_cache_bytes == 0


class TestThreadSafety:
    def test_concurrent_cache_miss_builds_once(self) -> None:
        cache = ResourceCache(100)
        spec = _spec("a", 50)
        barrier = threading.Barrier(8)
        errors: queue.Queue[BaseException] = queue.Queue()
        stores: queue.Queue[FakeStore] = queue.Queue()

        def worker() -> None:
            try:
                barrier.wait(timeout=2)
                with cache.lease(spec) as store:
                    stores.put(store)
            except BaseException as exc:
                errors.put(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        assert all(not thread.is_alive() for thread in threads)
        assert errors.empty()
        leased = [stores.get_nowait() for _ in range(stores.qsize())]
        assert len(leased) == 8
        assert len({id(store) for store in leased}) == 1
        assert len(FakeStore.instances) == 1
        assert cache.info("a").lease_count == 0


class FakeTokenizer:
    def __init__(self) -> None:
        self.vocab = {"hello": 0, "world": 1}


class TestObjectSpec:
    def test_default_object_builds_once_and_shares_value_without_using_budget(self) -> None:
        builds = 0

        def factory() -> FakeTokenizer:
            nonlocal builds
            builds += 1
            return FakeTokenizer()

        cache = ResourceCache(0)
        spec = ObjectSpec(key="tok", factory=factory)
        with cache.lease(spec) as first, cache.lease("tok") as second:
            assert second is first
            assert cache.info("tok").lease_count == 2
        assert builds == 1

        assert cache.used_cache_bytes == 0
        assert cache.info("tok").cached

    def test_positive_estimate_counts_against_budget(self) -> None:
        cache = ResourceCache(100)
        with cache.lease(
            ObjectSpec(
                key="tok",
                factory=FakeTokenizer,
                estimated_cache_bytes=75,
            )
        ):
            pass
        with cache.lease(_spec("a", 50)):
            pass
        assert not cache.info("tok").cached

    def test_store_wrapper_satisfies_resource_store(self) -> None:
        spec = ObjectSpec(key="tok", factory=FakeTokenizer)
        store = spec.build_store()
        assert isinstance(store, ResourceStore)
        assert isinstance(spec.value(store), FakeTokenizer)
