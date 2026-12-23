import math
import random
import unittest
from fractions import Fraction

from distcolor.core import (
    bits_for_id,
    clique,
    clique_list_success_exact,
    clique_lists_colorable,
    color_trials,
    communication_accounting,
    complete_bipartite,
    cycle,
    decompose_almost_cliques,
    edges_of,
    greedy_coloring,
    internal_density,
    intersect_probability,
    intersect_probability_exact,
    intersecting_edges,
    is_proper,
    list_coloring_bruteforce,
    list_coloring_dsatur,
    max_degree,
    parallel_greedy_rounds,
    planted_clusters,
    random_graph,
    relay_matching,
    sample_lists_bernoulli,
    sample_lists_fixed,
    shared_random_list,
)


class TestColoring(unittest.TestCase):
    def test_greedy_uses_at_most_delta_plus_1(self):
        rng = random.Random(11)
        for n, p in [(30, 0.1), (40, 0.5), (25, 0.9)]:
            g = random_graph(n, p, rng)
            col = greedy_coloring(g)
            self.assertTrue(is_proper(g, col))
            self.assertLessEqual(max(col), max_degree(g))

    def test_greedy_clique_needs_all_colors(self):
        col = greedy_coloring(clique(9))
        self.assertEqual(sorted(col), list(range(9)))

    def test_dsatur_matches_bruteforce_oracle(self):
        rng = random.Random(5)
        for _ in range(60):
            g = random_graph(8, 0.4, rng)
            lists = sample_lists_fixed(8, 4, 2, rng)
            a = list_coloring_dsatur(g, lists)
            b = list_coloring_bruteforce(g, lists)
            self.assertEqual(a is None, b is None)
            if a is not None:
                self.assertTrue(is_proper(g, a))
                self.assertTrue(all(a[u] in lists[u] for u in range(8)))

    def test_dsatur_empty_list(self):
        self.assertIsNone(list_coloring_dsatur(clique(3),
                                               [frozenset()] * 3))

    def test_parallel_greedy_clique_takes_n_rounds(self):
        rng = random.Random(2)
        rounds, col = parallel_greedy_rounds(clique(20), rng)
        self.assertEqual(rounds, 20)
        self.assertTrue(is_proper(clique(20), col))

    def test_parallel_greedy_cycle_fast(self):
        rng = random.Random(2)
        rounds, col = parallel_greedy_rounds(cycle(200), rng)
        self.assertLess(rounds, 30)
        self.assertTrue(is_proper(cycle(200), col))


class TestSampledLists(unittest.TestCase):
    def test_intersect_probability_exact_matches_float(self):
        q = Fraction(1, 7)
        exact = intersect_probability_exact(50, q)
        self.assertAlmostEqual(float(exact),
                               intersect_probability(50, float(q)), places=12)

    def test_intersect_probability_endpoints(self):
        self.assertEqual(intersect_probability_exact(10, Fraction(0)), 0)
        self.assertEqual(intersect_probability_exact(10, Fraction(1)), 1)

    def test_intersecting_edges_subset(self):
        rng = random.Random(4)
        g = clique(30)
        lists = sample_lists_fixed(30, 30, 3, rng)
        inter = intersecting_edges(g, lists)
        self.assertLessEqual(len(inter), len(edges_of(g)))
        for u, v in inter:
            self.assertTrue(lists[u] & lists[v])

    def test_shared_randomness_recomputable(self):
        # KT1 + shared randomness: a neighbor recomputes the same list
        # locally from the vertex ID, zero communication.
        a = shared_random_list(42, 128, 1, 16, seed="s")
        b = shared_random_list(42, 128, 1, 16, seed="s")
        self.assertEqual(a, b)
        c = shared_random_list(43, 128, 1, 16, seed="s")
        self.assertNotEqual(a, c)

    def test_shared_random_list_density(self):
        sizes = [len(shared_random_list(i, 512, 1, 64, seed="x"))
                 for i in range(200)]
        self.assertAlmostEqual(sum(sizes) / len(sizes), 8.0, delta=1.5)


class TestCliqueLists(unittest.TestCase):
    def test_exact_small_values(self):
        self.assertEqual(clique_list_success_exact(3, 1), Fraction(2, 9))
        self.assertEqual(clique_list_success_exact(3, 2), Fraction(8, 9))
        self.assertEqual(clique_list_success_exact(4, 2), Fraction(53, 72))
        self.assertEqual(clique_list_success_exact(5, 2), Fraction(369, 625))

    def test_exact_full_lists_always_colorable(self):
        self.assertEqual(clique_list_success_exact(4, 4), Fraction(1))

    def test_exact_size1_formula(self):
        # all singletons distinct: n! / n^n
        for n in range(2, 7):
            self.assertEqual(clique_list_success_exact(n, 1),
                             Fraction(math.factorial(n), n ** n))

    def test_matching_agrees_with_dsatur_on_clique(self):
        rng = random.Random(9)
        g = clique(10)
        for _ in range(100):
            lists = sample_lists_fixed(10, 10, 3, rng)
            self.assertEqual(clique_lists_colorable(lists),
                             list_coloring_dsatur(g, lists) is not None)

    def test_exact_enumeration_guard(self):
        with self.assertRaises(ValueError):
            clique_list_success_exact(9, 4)


class TestColorTrials(unittest.TestCase):
    def test_full_palette_trials_finish(self):
        rng = random.Random(6)
        g = complete_bipartite(16, 16)
        col, rounds, stuck = color_trials(g, rng=rng, max_rounds=200)
        self.assertIsNotNone(col)
        self.assertTrue(is_proper(g, col))
        self.assertEqual(stuck, [])

    def test_sampled_lists_can_stick_despite_existence(self):
        # existence of a list coloring does not save uncoordinated trials
        rng = random.Random(13)
        g = clique(48)
        stuck_cases = 0
        for _ in range(30):
            lists = sample_lists_fixed(48, 48, 7, rng)
            if not clique_lists_colorable(lists):
                continue
            col, rounds, stuck = color_trials(g, lists, rng=rng,
                                               max_rounds=300)
            if col is None and stuck:
                stuck_cases += 1
        self.assertGreater(stuck_cases, 0)


class TestDecomposition(unittest.TestCase):
    def test_planted_clusters_recovered_pure(self):
        rng = random.Random(21)
        g, labels = planted_clusters([24] * 6, 0.05, 0.002, rng)
        clusters, unassigned = decompose_almost_cliques(g, 8, 0.6)
        self.assertGreaterEqual(len(clusters), 5)
        for c in clusters:
            self.assertGreaterEqual(internal_density(g, c), Fraction(3, 5))
            majority = max(set(labels[u] for u in c),
                           key=lambda lab: sum(labels[u] == lab for u in c))
            self.assertTrue(all(labels[u] == majority for u in c))

    def test_bipartite_side_is_not_an_almost_clique(self):
        # one side of K_{d,d} shares all neighbors but has density 0;
        # the density floor must reject it
        g = complete_bipartite(20, 20)
        clusters, unassigned = decompose_almost_cliques(g, 8, 0.6)
        self.assertEqual(clusters, [])
        self.assertEqual(len(unassigned), 40)

    def test_internal_density_clique_and_empty(self):
        self.assertEqual(internal_density(clique(7), range(7)), Fraction(1))
        g = complete_bipartite(5, 5)
        self.assertEqual(internal_density(g, range(5)), Fraction(0))


class TestRelaysAndAccounting(unittest.TestCase):
    def test_relay_matching_distinct(self):
        rng = random.Random(31)
        g, _ = planted_clusters([32], 0.1, 0.0, rng)
        rm = relay_matching(g, 0, list(range(32)))
        self.assertIsNotNone(rm)
        self.assertEqual(len(set(rm.values())), len(rm))
        for u, r in rm.items():
            self.assertIn(r, g[1][u])
            self.assertIn(r, g[1][0])
            self.assertNotIn(u, g[1][0])

    def test_relay_impossible_when_leader_isolated(self):
        g = cycle(6)
        # leader 0 adjacent only to 1,5; vertex 3 needs a relay adjacent
        # to both 0 and 3: none exists
        self.assertIsNone(relay_matching(g, 0, list(range(6))))

    def test_accounting_ordering(self):
        rng = random.Random(41)
        g, labels = planted_clusters([64] * 8, 0.05, 0.001, rng)
        delta = max_degree(g)
        lists = sample_lists_fixed(g[0], delta + 1, 6, rng)
        clusters, _ = decompose_almost_cliques(g, 8, 0.6)
        acc = communication_accounting(g, lists, clusters)
        self.assertLess(acc["sampled_intersecting_bits"],
                        acc["baseline_all_edges_bits"])
        self.assertLess(acc["leader_membership_bits"],
                        acc["baseline_all_edges_bits"])
        self.assertGreater(acc["private_list_sharing_bits"],
                           acc["sampled_intersecting_bits"])
        self.assertEqual(acc["near_linear_reference_bits"],
                         g[0] * bits_for_id(g[0]))

    def test_bits_for_id(self):
        self.assertEqual(bits_for_id(2), 1)
        self.assertEqual(bits_for_id(1024), 10)
        self.assertEqual(bits_for_id(1025), 11)


if __name__ == "__main__":
    unittest.main()
