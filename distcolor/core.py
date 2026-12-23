"""Exact small-scale reconstruction of distributed (Delta+1)-coloring
communication accounting, inspired by the abstract of arXiv:2612.37184.

Only the abstract was read.  Everything here is an explicit toy model:
sampled color lists, communication restricted to edges whose sampled
lists intersect, almost-clique decomposition of planted dense clusters,
leader membership lists, two-hop relays, and CONGEST bit accounting.
No claim is made to reproduce the paper's algorithm or bounds.
"""
from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction
from itertools import combinations, product


# ---------------------------------------------------------------- graphs
# A graph is (n, adjacency) with adjacency a tuple of frozensets.

def make_graph(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u == v:
            raise ValueError("self loop")
        adj[u].add(v)
        adj[v].add(u)
    return n, tuple(frozenset(a) for a in adj)


def edges_of(graph):
    n, adj = graph
    return [(u, v) for u in range(n) for v in adj[u] if u < v]


def max_degree(graph):
    return max((len(a) for a in graph[1]), default=0)


def clique(n):
    return make_graph(n, combinations(range(n), 2))


def cycle(n):
    return make_graph(n, [(i, (i + 1) % n) for i in range(n)])


def complete_bipartite(a, b):
    return make_graph(a + b, [(u, a + v) for u in range(a) for v in range(b)])


def circulant(n, jumps):
    es = set()
    for u in range(n):
        for j in jumps:
            v = (u + j) % n
            if u != v:
                es.add((min(u, v), max(u, v)))
    return make_graph(n, es)


def random_graph(n, p, rng):
    return make_graph(n, [(u, v) for u, v in combinations(range(n), 2)
                          if rng.random() < p])


def planted_clusters(sizes, missing_p, cross_p, rng):
    """Dense clusters (each internal edge kept w.p. 1-missing_p) joined by
    sparse cross edges.  Returns (graph, labels)."""
    labels = []
    for ci, s in enumerate(sizes):
        labels.extend([ci] * s)
    n = len(labels)
    es = []
    for u, v in combinations(range(n), 2):
        p = (1.0 - missing_p) if labels[u] == labels[v] else cross_p
        if rng.random() < p:
            es.append((u, v))
    return make_graph(n, es), labels


# ---------------------------------------------------------------- coloring

def is_proper(graph, coloring):
    n, adj = graph
    if len(coloring) != n or any(c is None or c < 0 for c in coloring):
        return False
    return all(coloring[u] != coloring[v] for u, v in edges_of(graph))


def greedy_coloring(graph, order=None):
    n, adj = graph
    if order is None:
        order = range(n)
    coloring = [None] * n
    for u in order:
        used = {coloring[v] for v in adj[u] if coloring[v] is not None}
        c = 0
        while c in used:
            c += 1
        coloring[u] = c
    return coloring


def list_coloring_bruteforce(graph, lists):
    """Oracle: enumerate the product of lists (small instances only)."""
    n, adj = graph
    for assign in product(*[sorted(l) for l in lists]):
        if all(assign[u] != assign[v] for u, v in edges_of(graph)):
            return list(assign)
    return None


def list_coloring_dsatur(graph, lists):
    """Exact list-coloring via DSATUR branch and bound.  Returns a coloring
    or None.  Independent implementation from the brute-force oracle."""
    n, adj = graph
    lists = [frozenset(l) for l in lists]
    if any(not l for l in lists):
        return None
    coloring = [None] * n

    def rec(colored):
        if colored == n:
            return True
        # pick uncolored vertex with fewest available colors (DSATUR-ish)
        best, best_avail = None, None
        for u in range(n):
            if coloring[u] is not None:
                continue
            used = {coloring[v] for v in adj[u] if coloring[v] is not None}
            avail = lists[u] - used
            if best_avail is None or len(avail) < len(best_avail):
                best, best_avail = u, avail
                if len(avail) == 0:
                    break
        if not best_avail:
            return False
        for c in sorted(best_avail):
            coloring[best] = c
            if rec(colored + 1):
                return True
            coloring[best] = None
        return False

    return list(coloring) if rec(0) else None


def parallel_greedy_rounds(graph, rng):
    """Random-priority parallel greedy: in each round every uncolored vertex
    whose uncolored neighbors all have lower priority takes the smallest
    color not used by colored neighbors.  Returns (rounds, coloring)."""
    n, adj = graph
    priority = [rng.random() for _ in range(n)]
    coloring = [None] * n
    remaining = set(range(n))
    rounds = 0
    while remaining:
        rounds += 1
        ready = [u for u in remaining
                 if all(priority[v] < priority[u] or v not in remaining
                        for v in adj[u])]
        assert ready, "max priority vertex is always ready"
        for u in ready:
            used = {coloring[v] for v in adj[u] if coloring[v] is not None}
            c = 0
            while c in used:
                c += 1
            coloring[u] = c
        remaining -= set(ready)
    return rounds, coloring


# ------------------------------------------------------- sampled color lists

def sample_lists_bernoulli(n, palette, q, rng):
    """Each vertex keeps each of `palette` colors independently w.p. q."""
    return [frozenset(c for c in range(palette) if rng.random() < q)
            for _ in range(n)]


def sample_lists_fixed(n, palette, size, rng):
    """Each vertex keeps a uniform `size`-subset of the palette."""
    return [frozenset(rng.sample(range(palette), size)) for _ in range(n)]


def shared_random_list(vertex_id, palette, q_num, q_den, seed):
    """Deterministic list from (seed, vertex_id): with shared randomness and
    KT1 (neighbors' IDs known) a vertex recomputes a neighbor's list
    locally, with zero communication.  q = q_num/q_den as a threshold on a
    hash-derived uniform integer."""
    out = set()
    for c in range(palette):
        h = hashlib.sha256(f"{seed}:{vertex_id}:{c}".encode()).digest()
        x = int.from_bytes(h[:8], "big")
        if x * q_den < q_num * (1 << 64):
            out.add(c)
    return frozenset(out)


def intersecting_edges(graph, lists):
    return [(u, v) for u, v in edges_of(graph) if lists[u] & lists[v]]


def intersect_probability(palette, q):
    """P(two independent Bernoulli(q) lists over `palette` colors meet)."""
    return 1.0 - (1.0 - q * q) ** palette


def intersect_probability_exact(palette, q):
    """Same, exact with q a Fraction."""
    return 1 - (1 - q * q) ** palette


def clique_lists_colorable(lists):
    """K_n list coloring = perfect matching in the vertex-color bipartite
    graph (all colors distinct).  Kuhn's algorithm, exact."""
    match_c = {}

    def try_assign(u, seen):
        for c in lists[u]:
            if c in seen:
                continue
            seen.add(c)
            if c not in match_c or try_assign(match_c[c], seen):
                match_c[c] = u
                return True
        return False

    return all(try_assign(u, set()) for u in range(len(lists)))


def clique_list_success_exact(n, size):
    """Exact P(uniform `size`-subsets of an n-palette, one per vertex of
    K_n, admit a proper list coloring) by enumerating all list tuples.
    Feasible only for small n; raises for large enumerations."""
    subsets = list(combinations(range(n), size))
    total = len(subsets) ** n
    if total > 4_000_000:
        raise ValueError(f"enumeration too large: {total}")
    ok = 0
    for tup in product(subsets, repeat=n):
        if clique_lists_colorable([frozenset(s) for s in tup]):
            ok += 1
    return Fraction(ok, total)


def clique_list_success_mc(n, size, trials, rng):
    ok = 0
    for _ in range(trials):
        lists = sample_lists_fixed(n, n, size, rng)
        if clique_lists_colorable(lists):
            ok += 1
    return ok, trials


def color_trials(graph, lists=None, rng=None, max_rounds=1000):
    """Naive distributed color trials: each round every uncolored vertex
    picks a uniform color from its list (or the full Delta+1 palette) and
    keeps it iff no neighbor picked the same color and no colored neighbor
    already uses it.  Returns (coloring_or_None, rounds, stuck_vertices).

    With sampled lists this can paint itself into a corner: a vertex whose
    whole list is already used by colored neighbors can never finish, even
    when a proper list coloring exists.  That gap between existence and
    uncoordinated trial dynamics is one of the lab's measurements."""
    rng = rng or random.Random(0)
    n, adj = graph
    palette = max_degree(graph) + 1
    coloring = [None] * n
    remaining = set(range(n))
    rounds = 0
    while remaining and rounds < max_rounds:
        stuck = [u for u in remaining
                 if lists is not None and all(
                     any(coloring[v] == c for v in adj[u]) for c in lists[u])]
        if stuck:
            return None, rounds, stuck
        rounds += 1
        pick = {}
        for u in remaining:
            pool = sorted(lists[u]) if lists is not None else range(palette)
            pool = list(pool)
            if not pool:
                return None, rounds, [u]
            pick[u] = rng.choice(pool)
        done = [u for u in remaining
                if all(pick.get(v) != pick[u] for v in adj[u] if v in remaining)
                and all(coloring[v] != pick[u] for v in adj[u]
                        if coloring[v] is not None)]
        for u in done:
            coloring[u] = pick[u]
        remaining -= set(done)
    if remaining:
        return None, rounds, sorted(remaining)
    return coloring, rounds, []


# ------------------------------------------------- almost-clique decomposition

def common_neighbors(graph, u, v):
    return graph[1][u] & graph[1][v]


def decompose_almost_cliques(graph, min_size, density_floor):
    """Greedy seed expansion: from the highest-degree unassigned vertex,
    grow a candidate cluster by common-neighbor similarity, then keep it
    only if its internal density clears `density_floor` (this density
    check is what rejects an independent set with many common neighbors,
    e.g. one side of K_{d,d}).  Returns (clusters, unassigned)."""
    n, adj = graph
    unassigned = set(range(n))
    clusters = []
    while unassigned:
        seed = max(unassigned, key=lambda u: (len(adj[u] & unassigned), -u))
        cand = {seed} | {v for v in adj[seed] & unassigned
                         if len(common_neighbors(graph, seed, v)
                                & unassigned) >= 0.5 * min_size}
        # prune members whose internal degree is too low, iteratively
        changed = True
        while changed and len(cand) > 1:
            changed = False
            for u in sorted(cand):
                internal = len(adj[u] & cand)
                if internal < density_floor * (len(cand) - 1):
                    cand.discard(u)
                    changed = True
                    break
        if len(cand) >= min_size and internal_density(graph, cand) >= density_floor:
            clusters.append(sorted(cand))
            unassigned -= cand
        else:
            unassigned.discard(seed)
    return clusters, sorted(set(range(n)) - {u for c in clusters for u in c})


def internal_density(graph, members):
    members = list(members)
    if len(members) < 2:
        return Fraction(1)
    inside = sum(1 for u, v in combinations(members, 2) if v in graph[1][u])
    return Fraction(inside, len(members) * (len(members) - 1) // 2)


def cluster_purity(clusters, labels):
    """Fraction of clustered vertices whose cluster majority label matches."""
    total = correct = 0
    for c in clusters:
        counts = {}
        for u in c:
            counts[labels[u]] = counts.get(labels[u], 0) + 1
        correct += max(counts.values())
        total += len(c)
    return Fraction(correct, total) if total else Fraction(0)


def relay_matching(graph, leader, members):
    """Members not adjacent to the leader need a distinct relay adjacent to
    both.  Exact bipartite matching (Kuhn).  Returns dict member->relay for
    those needing one, or None if no system of distinct relays exists."""
    adj = graph[1]
    need = [u for u in members if u != leader and u not in adj[leader]]
    match_r = {}  # relay -> member

    def try_assign(u, seen):
        for r in adj[u] & adj[leader]:
            if r in seen or r == u:
                continue
            seen.add(r)
            if r not in match_r or try_assign(match_r[r], seen):
                match_r[r] = u
                return True
        return False

    for u in need:
        if not try_assign(u, set()):
            return None
    return {u: r for r, u in match_r.items()}


# ------------------------------------------------------------ bit accounting

def bits_for_id(n):
    return max(1, math.ceil(math.log2(max(2, n))))


def communication_accounting(graph, lists, clusters):
    """Toy CONGEST accounting, in bits, one message = O(log n) bits.

    - baseline_all_edges: every edge carries a color/ID message each way
      in one round of a classical algorithm: 2*m*log n.
    - sampled_intersecting: messages only on edges whose sampled lists
      intersect: 2*|E_intersect|*log n.  With shared randomness + KT1 the
      lists themselves cost 0 bits to learn; with private randomness each
      vertex must send its list on every incident edge first.
    - leader_membership: each cluster leader learns the full membership
      list: sum over clusters of |C|*log n bits.
    """
    n, adj = graph
    m = len(edges_of(graph))
    logn = bits_for_id(n)
    inter = intersecting_edges(graph, lists)
    avg_list = sum(len(l) for l in lists) / max(1, n)
    return {
        "n": n,
        "m": m,
        "delta": max_degree(graph),
        "logn_bits": logn,
        "baseline_all_edges_bits": 2 * m * logn,
        "intersecting_edges": len(inter),
        "sampled_intersecting_bits": 2 * len(inter) * logn,
        "private_list_sharing_bits": int(2 * m * avg_list * logn),
        "leader_membership_bits": sum(len(c) for c in clusters) * logn,
        "near_linear_reference_bits": n * logn,
    }
