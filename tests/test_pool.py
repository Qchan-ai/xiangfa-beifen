from __future__ import annotations

import unittest

from dihong.core.composition import KnowledgeLibrary
from dihong.core.pool import AdaptiveKnowledgePool, PoolError
from test_composition import knowledge


def library() -> KnowledgeLibrary:
    result = KnowledgeLibrary()
    result.register(knowledge("base", (0.0, 0.0), title="Base"))
    for name, values in (("k1", (0.5, -0.25)), ("k2", (0.2, 0.2)), ("k3", (0.1, 0.3))):
        result.register(knowledge(name, values))
    return result


class SharedPoolTests(unittest.TestCase):
    def test_cross_meeting_reuse_shares_identity_and_loads_once(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=4)
        first = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1, tier="meeting")
        second = pool.acquire("k1", meeting_id="m2", experience_id="e2", now=2, tier="agenda")
        self.assertIs(first.knowledge, second.knowledge)
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        snapshot = pool.snapshot()
        self.assertEqual(snapshot["loads"], 1)
        self.assertEqual(snapshot["hits"], 1)
        self.assertEqual(snapshot["resident_parameters"], 2)

    def test_adaptive_eviction_and_reacquire_are_counted(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=2)
        first = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1, tier="immediate")
        pool.release(first, segment_closed=True, has_downstream=False)
        second = pool.acquire("k2", meeting_id="m2", experience_id="e2", now=3, tier="immediate")
        self.assertEqual(pool.snapshot()["evictions"], 1)
        pool.release(second, segment_closed=True, has_downstream=False)
        reacquired = pool.acquire("k1", meeting_id="m3", experience_id="e3", now=5)
        self.assertEqual(reacquired.knowledge.parameter.values, (0.5, -0.25))
        self.assertEqual(pool.snapshot()["reacquire_after_eviction"], 1)

    def test_capacity_never_evicts_active_knowledge(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=4)
        pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1)
        pool.acquire("k2", meeting_id="m2", experience_id="e2", now=2)
        with self.assertRaises(PoolError):
            pool.acquire("k3", meeting_id="m3", experience_id="e3", now=3)
        self.assertEqual(pool.snapshot()["evictions"], 0)
        self.assertEqual(pool.snapshot()["resident_parameters"], 4)

    def test_prefetch_cannot_displace_active_entry(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=2)
        active = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1)
        leases = pool.prefetch(("k2",), meeting_id="m1", now=2, overlap_parameter_budget=2)
        self.assertEqual(leases, ())
        self.assertEqual(pool.snapshot()["resident"][0]["reference"], "k1@v1")
        self.assertEqual(pool.snapshot()["resident_parameters"], active.knowledge.parameter_count)

    def test_version_change_marks_consumers_for_recheck(self) -> None:
        lib = library()
        pool = AdaptiveKnowledgePool(lib, capacity_parameters=4)
        pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1)
        replacement = knowledge("k1", (0.8, -0.4), supersedes="v1")
        lib.register(replacement)
        impacted = pool.recheck_versions()
        self.assertEqual(impacted, {"k1@v1": ["m1"]})
        new_lease = pool.acquire("k1", meeting_id="m2", experience_id="e2", now=2)
        self.assertEqual(new_lease.version, "v2")
        self.assertNotEqual(new_lease.knowledge.parameter.values, (0.5, -0.25))

    def test_retention_score_uses_history_cost_and_pressure(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=4)
        lease = pool.acquire(
            "k1", meeting_id="m1", experience_id="e1", now=1,
            recovery_cost=8.0, queue_cost=2.0, quality_risk=0.0,
        )
        pool.release(lease, segment_closed=True, has_downstream=False)
        early = pool.retention_score(("k1", "v1"), now=2, pressure=0.0)
        late = pool.retention_score(("k1", "v1"), now=100, pressure=1.0)
        self.assertGreater(early, late)

    def test_nested_references_release_only_after_last_lease(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=4)
        first = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1, tier="immediate")
        pool.acquire("k1", meeting_id="m1", experience_id="e1", now=2, tier="immediate")
        pool.release(first, segment_closed=True, has_downstream=False)
        resident = pool.snapshot()["resident"][0]
        self.assertEqual(resident["reference_counts"], {"m1::e1": 1})
        self.assertEqual(resident["references"], [("m1", "e1")])
        pool.release(first, segment_closed=True, has_downstream=False)
        self.assertEqual(pool.snapshot()["resident"][0]["references"], [])

    def test_unclaimed_entries_evict_before_primary_claim(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=4)
        claimed = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1, tier="immediate")
        unclaimed = pool.acquire("k2", meeting_id="m2", experience_id="e2", now=2, tier="immediate")
        primary = pool.claim(claimed, guaranteed_parameters=2)
        self.assertEqual(primary, ("m1", "e1"))
        pool.release(claimed, segment_closed=True, has_downstream=False)
        pool.release(unclaimed, segment_closed=True, has_downstream=False)
        pool.acquire("k3", meeting_id="m3", experience_id="e3", now=3, tier="immediate")
        references = {item["reference"] for item in pool.snapshot()["resident"]}
        self.assertIn("k1@v1", references)
        self.assertNotIn("k2@v1", references)
        self.assertEqual(pool.snapshot()["claimed_parameters"], 2)

    def test_claim_is_not_permanent_eviction_immunity(self) -> None:
        pool = AdaptiveKnowledgePool(library(), capacity_parameters=2)
        lease = pool.acquire("k1", meeting_id="m1", experience_id="e1", now=1, tier="immediate")
        pool.claim(lease, guaranteed_parameters=2)
        pool.release(lease, segment_closed=True, has_downstream=False)
        pool.acquire("k2", meeting_id="m2", experience_id="e2", now=2, tier="immediate")
        self.assertEqual(pool.snapshot()["resident"][0]["reference"], "k2@v1")
        self.assertEqual(pool.snapshot()["evictions"], 1)


if __name__ == "__main__":
    unittest.main()
