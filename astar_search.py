"""
astar_search.py — A* Paper Selection for Multi-Agent Literature Survey
=======================================================================

PURPOSE
-------
Implements A* search over a paper-similarity graph to intelligently
select and rank academic papers by their relevance to the research topic.

ALGORITHM DESIGN
----------------
State / Node
    Each academic paper is a node.  A synthetic "topic node" (index 0)
    represents the research topic itself and acts as the start state.

Edges
    An undirected, weighted edge exists between two nodes when their
    TF-weighted Jaccard similarity >= MIN_SIMILARITY.
    Edge weight  =  1 − similarity(i, j)
    (cheap edge = highly similar papers)

g(n)  — path cost
    Total accumulated edge weight along the cheapest path found so far
    from the topic node to node n.  Captures how many "hops of
    dissimilarity" are needed to reach paper n starting from the topic.

h(n)  — admissible heuristic
    Direct semantic distance of paper n from the research topic:
        h(n) = 1 − topic_relevance(n)
    where topic_relevance(n) is the cosine-like similarity of paper n's
    TF token vector against the topic's TF token vector, normalised to
    [0, 1].  Because this is the direct distance and the actual path cost
    can only be equal or greater, h(n) never overestimates → admissible.

f(n) = g(n) + h(n)
    Priority in the min-heap open set.

Start state  :  topic node (index 0, cost g=0, h=0)
Goal state   :  every real paper node has been visited; the A*-ranked
                order of their visit gives the final paper ranking.

Why A* over uninformed search
    BFS/DFS expand nodes without knowing which direction leads toward the
    research topic.  Dijkstra expands in pure cost order with no
    directional pull.  A* adds h(n) so the open set always tries the
    paper that is simultaneously cheapest to reach AND closest to the
    topic — surfacing the most-relevant papers early without exhaustive
    graph traversal.

INPUTS / OUTPUTS
----------------
Input  : <RUN_DIR>/candidate_papers.csv   (written by paper_search.py)
Outputs:
  • <RUN_DIR>/candidate_papers.csv  — re-written with added columns
                                      astar_rank, astar_f, astar_g, astar_h
  • <RUN_DIR>/astar_results.json    — full result metadata for the UI
"""

import csv
import heapq
import json
import math
import os
import re
import sys


# ─────────────────────────── tuneable constants ────────────────────────────

# Minimum Jaccard similarity for an edge to exist between two paper nodes.
# Lower = denser graph (more edges).  0.05 works well for 30-paper graphs.
MIN_SIMILARITY = 0.05

# Maximum papers to return in the A*-ranked list.
# Set to a large number to always return all papers.
TOP_K = 9999

# Tokens shorter than this are ignored when building TF vectors.
MIN_TOKEN_LEN = 3

# ───────────────────────────── stop-words ──────────────────────────────────

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "for", "to", "of",
    "in", "on", "with", "by", "from", "at", "as", "is", "are",
    "was", "were", "be", "this", "that", "these", "those",
    "using", "use", "used", "via", "into", "through", "about",
    "their", "its", "it", "we", "our", "paper", "also", "can",
    "has", "have", "been", "will", "which", "who", "when",
    "where", "how", "not", "no", "may", "more", "than", "such",
    "both", "each", "all", "other", "they", "them", "over",
    "between", "during", "however", "while", "thus", "here",
    "there", "then", "show", "shows", "shown", "propose",
    "proposed", "present", "presents", "study", "approach",
    "based", "method", "methods", "results", "new", "different",
}


# ─────────────────────────── text utilities ────────────────────────────────

def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokens(text: str) -> list[str]:
    """Return meaningful tokens from text."""
    return [
        w for w in _normalize(text).split()
        if w not in STOPWORDS and len(w) >= MIN_TOKEN_LEN
    ]


def _tf_vector(text: str) -> dict[str, float]:
    """
    Build a term-frequency vector from text.
    Frequency values are raw counts (not normalised here; cosine
    similarity normalises at query time).
    """
    toks = _tokens(text)
    if not toks:
        return {}
    vec: dict[str, float] = {}
    for t in toks:
        vec[t] = vec.get(t, 0.0) + 1.0
    return vec


def _cosine_similarity(v1: dict, v2: dict) -> float:
    """Cosine similarity between two TF dictionaries."""
    if not v1 or not v2:
        return 0.0
    dot = sum(v1.get(t, 0.0) * v2.get(t, 0.0) for t in v2)
    norm1 = math.sqrt(sum(x * x for x in v1.values()))
    norm2 = math.sqrt(sum(x * x for x in v2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _jaccard_similarity(v1: dict, v2: dict) -> float:
    """Binary Jaccard similarity on the token sets of two TF vectors."""
    s1 = set(v1)
    s2 = set(v2)
    if not s1 and not s2:
        return 0.0
    intersection = len(s1 & s2)
    union = len(s1 | s2)
    return intersection / union if union else 0.0


# ─────────────────────────── graph construction ────────────────────────────

def build_graph(topic: str, papers: list[dict]) -> tuple[list, list[dict]]:
    """
    Build the paper-similarity graph.

    Node 0       : synthetic topic node
    Nodes 1..N   : real paper nodes (papers[0] → node 1, etc.)

    Returns
    -------
    adjacency : list of lists, where adjacency[i] = [(weight, j), ...]
    node_meta : list of dicts with keys title, tf_vec, topic_similarity
    """
    n_papers = len(papers)
    n_nodes = n_papers + 1          # +1 for topic node

    # Build TF vectors -------------------------------------------------------
    topic_vec = _tf_vector(topic)
    paper_vecs = []
    for p in papers:
        text = p.get("title", "") + " " + p.get("abstract", "")
        paper_vecs.append(_tf_vector(text))

    # Node metadata ----------------------------------------------------------
    node_meta = []

    # Node 0 — topic node
    node_meta.append({
        "title": f"[TOPIC] {topic}",
        "tf_vec": topic_vec,
        "topic_similarity": 1.0,    # the topic node IS the topic
    })

    # Nodes 1..N — paper nodes
    for idx, p in enumerate(papers):
        sim = _cosine_similarity(paper_vecs[idx], topic_vec)
        node_meta.append({
            "title": p.get("title", f"Paper {idx + 1}"),
            "tf_vec": paper_vecs[idx],
            "topic_similarity": sim,
        })

    # Build adjacency list ---------------------------------------------------
    adjacency: list[list] = [[] for _ in range(n_nodes)]

    # Topic node (0) → each paper (weight = 1 − direct topic similarity)
    for paper_node in range(1, n_nodes):
        sim = node_meta[paper_node]["topic_similarity"]
        weight = 1.0 - sim
        adjacency[0].append((weight, paper_node))
        adjacency[paper_node].append((weight, 0))

    # Paper–paper edges (Jaccard similarity)
    edge_count = 0
    for i in range(1, n_nodes):
        for j in range(i + 1, n_nodes):
            sim = _jaccard_similarity(
                node_meta[i]["tf_vec"],
                node_meta[j]["tf_vec"],
            )
            if sim >= MIN_SIMILARITY:
                weight = 1.0 - sim
                adjacency[i].append((weight, j))
                adjacency[j].append((weight, i))
                edge_count += 1

    return adjacency, node_meta, edge_count


# ─────────────────────────── A* search ────────────────────────────────────

def heuristic(node: int, node_meta: list[dict]) -> float:
    """
    h(n) = 1 − direct topic similarity of paper n.

    This is admissible: the real path cost from n to the
    'goal' (the topic) can only be >= the direct distance.
    """
    return 1.0 - node_meta[node]["topic_similarity"]


def astar(
    adjacency: list[list],
    node_meta: list[dict],
    start: int = 0,
) -> list[dict]:
    """
    Run A* from node `start` (topic node = 0).

    Returns a list of visited paper nodes (not the topic node itself)
    sorted by the order in which A* popped them from the heap.
    Each entry contains:
        node, g, h, f, title
    """
    n = len(adjacency)

    g_cost: dict[int, float] = {start: 0.0}
    h_start = heuristic(start, node_meta)

    # heap entries: (f, g, node)
    heap = [(h_start, 0.0, start)]

    visited_order: list[dict] = []      # paper nodes in visit order
    visited: set[int] = set()

    print()
    print("─" * 78)
    print("A* SEARCH — NODE EXPANSIONS")
    print(f"{'Pop#':>5}  {'Node':>5}  {'g(n)':>8}  {'h(n)':>8}  "
          f"{'f(n)':>8}  Title")
    print("─" * 78)

    pop_count = 0

    while heap:
        f, g, node = heapq.heappop(heap)

        if node in visited:
            continue

        visited.add(node)
        pop_count += 1

        title_short = node_meta[node]["title"][:48]
        h_val = heuristic(node, node_meta)

        print(f"{pop_count:>5}  {node:>5}  {g:>8.4f}  {h_val:>8.4f}  "
              f"{f:>8.4f}  {title_short}")

        # Record paper nodes (skip the synthetic topic node)
        if node != start:
            visited_order.append({
                "node": node,
                "astar_g": round(g, 6),
                "astar_h": round(h_val, 6),
                "astar_f": round(f, 6),
                "title": node_meta[node]["title"],
            })

        # Expand neighbours
        for edge_weight, neighbour in adjacency[node]:
            if neighbour in visited:
                continue

            tentative_g = g + edge_weight

            if tentative_g < g_cost.get(neighbour, math.inf):
                g_cost[neighbour] = tentative_g
                h_n = heuristic(neighbour, node_meta)
                f_n = tentative_g + h_n
                heapq.heappush(heap, (f_n, tentative_g, neighbour))

    print("─" * 78)
    print(f"A* expanded {pop_count} nodes  |  "
          f"{len(visited_order)} paper nodes visited")
    print("─" * 78)

    # Any paper node not reached (isolated / unreachable) → append at the end
    # with g=1.0 (max traversal cost) so it is ranked by h alone.
    reached_nodes = {r["node"] for r in visited_order}
    for node in range(1, n):
        if node not in reached_nodes:
            h_val = heuristic(node, node_meta)
            visited_order.append({
                "node": node,
                "astar_g": 1.0,
                "astar_h": round(h_val, 6),
                "astar_f": round(1.0 + h_val, 6),
                "title": node_meta[node]["title"],
            })
            print(f"  [UNREACHABLE] node {node}: "
                  f"assigned g=1.0, h={h_val:.4f}")

    return visited_order


# ──────────────────────────── main routine ────────────────────────────────

def get_run_dir() -> str:
    """
    Returns the target output directory for reading candidates and writing A* outputs.
    Defaults to 'outputs' if RUN_DIR environment variable is not defined.
    """
    return os.getenv("RUN_DIR", "outputs")


def get_topic() -> str:
    """
    Retrieves the research topic string either from command line arguments (sys.argv)
    or by prompting for interactive input in the terminal.
    """
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:]).strip()
    else:
        topic = input("Research topic: ").strip()
    if not topic:
        raise ValueError("Research topic cannot be empty.")
    return topic


def main() -> None:
    """
    Main execution workflow for A* paper selection:
    1. Loads candidate_papers.csv from the run directory.
    2. Constructs the paper similarity graph (Topic node 0 + Paper nodes 1..N).
    3. Runs A* graph search to discover the shortest path and optimal ranking.
    4. Enriches and reorders candidate_papers.csv with A* metrics (rank, f, g, h).
    5. Generates structured JSON metadata saved to astar_results.json.
    """
    print("=" * 80)
    print("A* PAPER SELECTION")
    print("=" * 80)

    topic = get_topic()
    run_dir = get_run_dir()

    input_csv = os.path.join(run_dir, "candidate_papers.csv")
    output_json = os.path.join(run_dir, "astar_results.json")

    # ── Load candidate papers ──────────────────────────────────────────────
    with open(input_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        papers = list(reader)

    if not papers:
        raise RuntimeError("candidate_papers.csv is empty.")

    print(f"\nTopic  : {topic}")
    print(f"Papers : {len(papers)} candidates loaded from {input_csv}")

    # ── Build graph ────────────────────────────────────────────────────────
    print("\nBuilding paper-similarity graph...")
    adjacency, node_meta, edge_count = build_graph(topic, papers)

    n_nodes = len(node_meta)
    avg_degree = (2 * edge_count / n_nodes) if n_nodes else 0

    print(f"  Nodes      : {n_nodes}  "
          f"(1 topic node + {n_nodes - 1} paper nodes)")
    print(f"  Edges      : {edge_count}  "
          f"(paper–paper, Jaccard ≥ {MIN_SIMILARITY})")
    print(f"  Avg degree : {avg_degree:.2f}")

    # Also print the topic–paper initial edges
    topic_edges = len(adjacency[0])
    print(f"  Topic→paper edges : {topic_edges}")

    # ── Run A* ────────────────────────────────────────────────────────────
    print(f"\nRunning A* from topic node (node 0)...")
    ranked = astar(adjacency, node_meta, start=0)

    # ── Assign ranks and update CSV ────────────────────────────────────────
    # Map paper index (1-based node index → 0-based paper list index)
    rank_map: dict[int, dict] = {}
    for rank, entry in enumerate(ranked, start=1):
        paper_idx = entry["node"] - 1       # node 1 → papers[0]
        rank_map[paper_idx] = {
            "astar_rank": rank,
            "astar_f": entry["astar_f"],
            "astar_g": entry["astar_g"],
            "astar_h": entry["astar_h"],
        }

    # Re-write candidate_papers.csv with A* columns
    fieldnames = list(papers[0].keys())
    for col in ("astar_rank", "astar_f", "astar_g", "astar_h"):
        if col not in fieldnames:
            fieldnames.append(col)

    updated_papers = []
    for idx, paper in enumerate(papers):
        info = rank_map.get(idx, {
            "astar_rank": len(papers) + 1,
            "astar_f": 2.0,
            "astar_g": 1.0,
            "astar_h": 1.0,
        })
        updated_papers.append({**paper, **info})

    # Sort by astar_rank so the relevance agent sees them in A* order
    updated_papers.sort(key=lambda p: p["astar_rank"])

    with open(input_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_papers)

    print(f"\n✓ candidate_papers.csv re-ordered by A* rank and saved.")

    # ── Build astar_results.json ───────────────────────────────────────────
    astar_ranked_list = []
    for rank, entry in enumerate(ranked, start=1):
        paper_idx = entry["node"] - 1
        p = papers[paper_idx]
        astar_ranked_list.append({
            "rank": rank,
            "title": p.get("title", ""),
            "authors": p.get("authors", ""),
            "year": p.get("year", ""),
            "doi": p.get("doi", ""),
            "url": p.get("url", ""),
            "citation_count": p.get("citation_count", ""),
            "baseline_score": p.get("baseline_score", ""),
            "astar_f": entry["astar_f"],
            "astar_g": entry["astar_g"],
            "astar_h": entry["astar_h"],
        })

    results = {
        "topic": topic,
        "algorithm": "A*",
        "total_papers": len(papers),
        "papers_visited": len(ranked),
        "graph_stats": {
            "nodes": n_nodes,
            "paper_paper_edges": edge_count,
            "topic_paper_edges": topic_edges,
            "avg_degree": round(avg_degree, 2),
            "min_similarity_threshold": MIN_SIMILARITY,
        },
        "cost_functions": {
            "g_n": (
                "Accumulated edge-weight (1 − Jaccard similarity) "
                "along cheapest path from topic node to paper n"
            ),
            "h_n": (
                "1 − cosine similarity of paper n's TF vector against "
                "the topic TF vector (admissible: never overestimates)"
            ),
            "f_n": "g(n) + h(n)",
        },
        "astar_ranked": astar_ranked_list,
    }

    with open(output_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=4, ensure_ascii=False)

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    print("=" * 80)
    print("A* SEARCH COMPLETE")
    print("=" * 80)
    print(f"\nTop-5 papers by A* rank:")
    print(f"{'Rank':>4}  {'f(n)':>7}  {'g(n)':>7}  {'h(n)':>7}  Title")
    print("─" * 78)
    for entry in astar_ranked_list[:5]:
        title_short = entry["title"][:46]
        print(
            f"{entry['rank']:>4}  "
            f"{entry['astar_f']:>7.4f}  "
            f"{entry['astar_g']:>7.4f}  "
            f"{entry['astar_h']:>7.4f}  "
            f"{title_short}"
        )
    print("─" * 78)
    print(f"\nGraph : {n_nodes} nodes, {edge_count} paper–paper edges")
    print(f"Output: {output_json}")


if __name__ == "__main__":
    main()
