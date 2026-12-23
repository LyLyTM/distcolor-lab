"""Eight measurement tables for distcolor-lab.  Deterministic seeds."""
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distcolor.core import (  # noqa: E402
    clique,
    clique_list_success_exact,
    clique_list_success_mc,
    clique_lists_colorable,
    color_trials,
    communication_accounting,
    complete_bipartite,
    cycle,
    circulant,
    decompose_almost_cliques,
    cluster_purity,
    edges_of,
    intersect_probability,
    intersecting_edges,
    max_degree,
    parallel_greedy_rounds,
    planted_clusters,
    relay_matching,
    sample_lists_bernoulli,
    sample_lists_fixed,
)


def table1_exact_clique_lists():
    print("== 1. Exact P(K_n sampled lists of size L are colorable) ==")
    for n in range(3, 7):
        row = []
        for size in range(1, n):
            try:
                v = clique_list_success_exact(n, size)
                row.append(f"L={size}: {v} = {float(v):.4f}")
            except ValueError:
                row.append(f"L={size}: (enumeration too large)")
        print(f"  K_{n}: " + " | ".join(row))


def table2_threshold():
    print("== 2. Clique list threshold vs ln n (Monte Carlo, 300 trials) ==")
    rng = random.Random(101)
    for n in [16, 32, 64, 128, 256]:
        cells = []
        for size in range(2, 13):
            ok, t = clique_list_success_mc(n, size, 300, rng)
            cells.append(f"L{size}:{ok / t:.2f}")
        print(f"  K_{n} ln n={math.log(n):.2f}  " + " ".join(cells))


def table3_intersecting_edges():
    print("== 3. Intersecting edges on K_n, Bernoulli lists, E|L| = c ln n ==")
    rng = random.Random(202)
    for n in [32, 64, 128, 256, 512]:
        g = clique(n)
        m = len(edges_of(g))
        for c in [1.0, 1.5, 2.0]:
            q = c * math.log(n) / n
            fracs = []
            for _ in range(30):
                lists = sample_lists_bernoulli(n, n, q, rng)
                fracs.append(len(intersecting_edges(g, lists)) / m)
            frac = sum(fracs) / len(fracs)
            print(f"  K_{n} c={c}: E|L|={c * math.log(n):.1f} "
                  f"intersecting frac={frac:.4f} "
                  f"(formula {intersect_probability(n, q):.4f}) "
                  f"avg intersecting degree={2 * frac * m / n:.1f} "
                  f"vs (c ln n)^2={c * c * math.log(n) ** 2:.1f}")


def table4_trials_vs_existence():
    print("== 4. Uncoordinated color trials vs existence (sampled lists) ==")
    rng = random.Random(303)
    for n in [64, 128]:
        g = clique(n)
        for c in [1.5, 2.0, 3.0]:
            size = max(2, round(c * math.log(n)))
            exist = finished = stuck = 0
            trials = 50
            for _ in range(trials):
                lists = sample_lists_fixed(n, n, size, rng)
                if clique_lists_colorable(lists):
                    exist += 1
                col, rounds, stuck_v = color_trials(g, lists, rng=rng,
                                                     max_rounds=300)
                if col is not None:
                    finished += 1
                elif stuck_v:
                    stuck += 1
            print(f"  K_{n} L={size} (c={c}): list coloring exists "
                  f"{exist}/{trials}, trials finish {finished}/{trials}, "
                  f"trials stuck {stuck}/{trials}")


def table5_rounds():
    print("== 5. Rounds: parallel greedy vs full-palette color trials ==")
    rng = random.Random(404)
    graphs = [("cycle256", cycle(256)), ("clique64", clique(64)),
              ("circulant256 d=16", circulant(256, list(range(1, 9)))),
              ("K32,32", complete_bipartite(32, 32))]
    for name, g in graphs:
        greedy = [parallel_greedy_rounds(g, rng)[0] for _ in range(40)]
        trial = []
        for _ in range(40):
            col, rounds, _ = color_trials(g, rng=rng, max_rounds=5000)
            trial.append(rounds)
        print(f"  {name} Delta={max_degree(g)}: parallel-greedy rounds "
              f"avg {sum(greedy) / len(greedy):.1f} max {max(greedy)} | "
              f"color-trial rounds avg {sum(trial) / len(trial):.1f} "
              f"max {max(trial)}")


def table6_decomposition():
    print("== 6. Almost-clique decomposition of planted clusters ==")
    rng = random.Random(505)
    configs = [([32] * 8, 0.05, 0.002), ([32] * 8, 0.2, 0.01),
               ([16] * 16, 0.1, 0.005), ([64] * 4, 0.1, 0.001),
               ([32] * 8, 0.4, 0.02)]
    for sizes, miss, cross in configs:
        g, labels = planted_clusters(sizes, miss, cross, rng)
        clusters, unassigned = decompose_almost_cliques(g, 8, 0.6)
        print(f"  {len(sizes)}x{sizes[0]} miss={miss} cross={cross}: "
              f"n={g[0]} m={len(edges_of(g))} Delta={max_degree(g)} "
              f"clusters={[len(c) for c in clusters]} "
              f"unassigned={len(unassigned)} "
              f"purity={float(cluster_purity(clusters, labels)):.3f}")
    g = complete_bipartite(20, 20)
    clusters, unassigned = decompose_almost_cliques(g, 8, 0.6)
    print(f"  K20,20 (false-cluster trap): clusters={len(clusters)} "
          f"unassigned={len(unassigned)}")


def table7_relays():
    print("== 7. Distinct two-hop relays inside one almost-clique ==")
    rng = random.Random(606)
    for miss in [0.05, 0.1, 0.2, 0.3, 0.5]:
        ok = 0
        need = []
        trials = 50
        for _ in range(trials):
            g, _ = planted_clusters([32], miss, 0.0, rng)
            rm = relay_matching(g, 0, list(range(32)))
            ok += rm is not None
            need.append(sum(1 for u in range(1, 32) if u not in g[1][0]))
        print(f"  cluster32 miss={miss}: distinct relays exist "
              f"{ok}/{trials}, avg members needing a relay "
              f"{sum(need) / len(need):.1f}")


def table8_accounting():
    print("== 8. CONGEST bit accounting as Delta grows (planted clusters) ==")
    rng = random.Random(707)
    for size, count in [(16, 64), (32, 32), (64, 16), (128, 8), (256, 4)]:
        g, labels = planted_clusters([size] * count, 0.05, 0.001, rng)
        delta = max_degree(g)
        size_l = max(2, round(1.5 * math.log(delta + 1)))
        lists = sample_lists_fixed(g[0], delta + 1, size_l, rng)
        clusters, unassigned = decompose_almost_cliques(g, 8, 0.6)
        acc = communication_accounting(g, lists, clusters)
        ref = acc["near_linear_reference_bits"]
        print(f"  n={acc['n']} Delta={delta} m={acc['m']} L={size_l}: "
              f"baseline/ref={acc['baseline_all_edges_bits'] / ref:.1f}x "
              f"sampled/ref={acc['sampled_intersecting_bits'] / ref:.1f}x "
              f"leader/ref={acc['leader_membership_bits'] / ref:.2f}x "
              f"private-list-sharing/ref="
              f"{acc['private_list_sharing_bits'] / ref:.0f}x "
              f"clusters={len(clusters)} unassigned={len(unassigned)}")


if __name__ == "__main__":
    table1_exact_clique_lists()
    table2_threshold()
    table3_intersecting_edges()
    table4_trials_vs_existence()
    table5_rounds()
    table6_decomposition()
    table7_relays()
    table8_accounting()
