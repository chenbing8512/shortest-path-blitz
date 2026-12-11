"""Shortest Path Blitz — single-source shortest path solver.

Reads the unique .in file in /input/, writes answers to /output/
with the same basename and a .out extension.

Input format:
    N M Q
    M lines: u v w   (directed edge u -> v, weight w >= 0)
    Q lines: s t     (query: shortest path from s to t)

Output: Q lines, one integer per query, -1 when unreachable,
0 when s == t. Answers are exact Python ints (no floats).

Algorithm: Dijkstra with heapq, grouped by source — each distinct
source runs Dijkstra at most once, and a run stops early once
every target queried from that source is settled.
Only the Python standard library is used; no network access.
"""

import heapq
import os

INF = 10 ** 30


def find_input_file():
    """Return the path of the unique .in file inside /input/."""
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file found in /input/")
    return os.path.join("/input", names[0])


def dijkstra(adj, src, targets):
    """Dijkstra from src; returns {target: distance} for targets.

    Stops as soon as every target in `targets` has been settled,
    so sources with few targets do not explore the whole graph.
    """
    dist = {src: 0}
    heap = [(0, src)]
    settled = {}
    remaining = set(targets)
    while heap and remaining:
        d, u = heapq.heappop(heap)
        if d != dist.get(u):
            continue
        if u in remaining:
            settled[u] = d
            remaining.discard(u)
            if not remaining:
                break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist.get(v, INF):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return settled


def main():
    in_path = find_input_file()
    with open(in_path, "r") as f:
        data = list(map(int, f.read().split()))
    it = iter(data)
    n = next(it)
    m = next(it)
    q = next(it)

    # Adjacency list. Parallel edges are fine — Dijkstra naturally
    # keeps the lightest one, and zero-weight edges and self-loops
    # need no special case (a self-loop can never improve a distance).
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        adj[u].append((v, w))

    queries = [(next(it), next(it)) for _ in range(q)]

    # Group queries by source so each source runs Dijkstra once.
    by_source = {}
    for idx, (s, t) in enumerate(queries):
        by_source.setdefault(s, []).append((idx, t))

    answers = [-1] * q
    for src, items in by_source.items():
        targets = {t for _, t in items}
        settled = dijkstra(adj, src, targets)
        for idx, t in items:
            if t in settled:
                answers[idx] = settled[t]

    os.makedirs("/output", exist_ok=True)
    base = os.path.splitext(os.path.basename(in_path))[0]
    out_path = os.path.join("/output", base + ".out")
    with open(out_path, "w") as f:
        f.write("\n".join(str(a) for a in answers))
        if answers:
            f.write("\n")


if __name__ == "__main__":
    main()
