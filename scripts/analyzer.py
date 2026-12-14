#!/usr/bin/env python3
"""Seleciona pares e PoPs em uma topologia BRITE e gera os índices para o ns-3."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import networkx as nx


MAX_PAIRS = 5
MAX_CANDIDATES = 400
MAX_PATHS = 4
MAX_POPS = 12


def read_brite(path):
    graph = nx.Graph()
    as_sizes = Counter()
    section = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] in ("Nodes:", "Edges:"):
                section = fields[0]
                continue
            try:
                if section == "Nodes:":
                    node, as_id = int(fields[0]), int(fields[5])
                    # O índice no AS segue a ordem do arquivo, antes de filtrar o grafo.
                    graph.add_node(node, as_id=as_id, index=as_sizes[as_id])
                    as_sizes[as_id] += 1
                elif section == "Edges:":
                    source, target = int(fields[1]), int(fields[2])
                    if source not in graph or target not in graph:
                        raise SystemExit(f"Enlace com nó desconhecido na linha {number} de {path}.")
                    graph.add_edge(source, target)
            except (ValueError, IndexError):
                raise SystemExit(f"Linha {number} inválida em {path}.") from None

    if not graph:
        raise SystemExit(f"Nenhum nó lido de {path}.")
    largest = max(nx.connected_components(graph), key=len)
    if len(largest) < len(graph):
        print(f"Grafo desconexo. Usando os {len(largest)} nós da maior componente.")
        graph = graph.subgraph(largest).copy()
    return graph


def core_stats(graph):
    # Cada par não direcionado contribui uma vez para a distribuição.
    counts = Counter(
        hops
        for source, distances in nx.all_pairs_shortest_path_length(graph)
        for target, hops in distances.items() if target > source
    )
    total = sum(counts.values())
    hop_sum = sum(h * n for h, n in counts.items())
    square_sum = sum(h * h * n for h, n in counts.items())
    mean = hop_sum / total
    # Mantém as somas inteiras até a divisão para evitar arredondamento intermediário.
    variance = (total * square_sum - hop_sum ** 2) / total ** 2
    return {
        "n_nodes": len(graph),
        "n_edges": graph.number_of_edges(),
        "n_pairs_measured": total,
        "E[h]": mean,
        "Var[h]": variance,
        "stddev": math.sqrt(variance),
        "max": max(counts),
        "min": min(counts),
        "var_over_mean": variance / mean,
    }


def find_pairs(graph, target_hops, tolerance, min_disjoint):
    rng = random.Random(42)
    as_ids = nx.get_node_attributes(graph, "as_id")
    candidates = []
    for source in rng.sample(list(graph), min(len(graph), 200)):
        distances = nx.single_source_shortest_path_length(graph, source)
        for target, hops in distances.items():
            if target <= source or as_ids[source] == as_ids[target]:
                continue
            if abs(hops - target_hops) <= tolerance:
                candidates.append((source, target, hops))
        if len(candidates) >= MAX_CANDIDATES * 3:
            break
    rng.shuffle(candidates)

    # Reutiliza as redes de fluxo em todas as buscas de caminhos disjuntos.
    auxiliary = nx.algorithms.connectivity.build_auxiliary_node_connectivity(graph)
    residual = nx.algorithms.flow.build_residual_network(auxiliary, "capacity")
    pairs = []
    for source, target, hops in candidates[:MAX_CANDIDATES]:
        if min(graph.degree[source], graph.degree[target]) < min_disjoint:
            continue
        paths = sorted(nx.node_disjoint_paths(
            graph, source, target, cutoff=MAX_PATHS,
            auxiliary=auxiliary, residual=residual,
        ), key=len)
        if len(paths) < min_disjoint:
            continue
        pairs.append({
            "client_router": source,
            "client_as": as_ids[source],
            "server_router": target,
            "server_as": as_ids[target],
            "distance_hops": hops,
            "n_disjoint_paths": len(paths),
            "path_lengths": [len(path) - 1 for path in paths],
            "paths": paths,
        })
        if len(pairs) >= MAX_PAIRS * 4:
            break

    def pair_key(pair):
        lengths = pair["path_lengths"]
        gap = lengths[1] - lengths[0] if len(lengths) > 1 else 0
        return -len(lengths), abs(pair["distance_hops"] - target_hops), gap

    pairs.sort(key=pair_key)
    return [{"rank": i, **pair} for i, pair in enumerate(pairs[:MAX_PAIRS], 1)]


def path_edges(path):
    return {(min(a, b), max(a, b)) for a, b in zip(path, path[1:])}


def pop_candidates(graph, pair):
    client, server = pair["client_router"], pair["server_router"]
    from_client = nx.single_source_shortest_path(graph, client)
    from_server = nx.single_source_shortest_path(graph, server)
    direct_edges = path_edges(from_client[server])
    direct_hops = pair["distance_hops"]

    for path in pair["paths"][1:]:
        anchors = path[2:-2] if len(path) > 4 else path[1:-1]
        for node in anchors:
            route = from_client[node][:-1] + from_server[node][::-1]
            hops = len(route) - 1
            if hops > direct_hops * 1.6:
                continue
            edges = path_edges(route)
            shared = len(edges & direct_edges)
            yield {
                "_edges": edges,
                "anchor_router": node,
                "degree": graph.degree[node],
                "as_id": graph.nodes[node]["as_id"],
                "route_hops": hops,
                "direct_hops": direct_hops,
                "detour_hops": hops - direct_hops,
                "route_edges": len(edges),
                "shared_edges": shared,
                "overlap_pct": 100.0 * shared / len(edges),
            }


def rank_pops(graph, pair, count):
    def direct_key(pop):
        return pop["overlap_pct"], pop["detour_hops"], -pop["degree"]

    remaining = sorted(pop_candidates(graph, pair), key=direct_key)[:MAX_POPS]
    selected = []

    def worst_overlap(candidate):
        edges = candidate["_edges"]
        return max((
            100.0 * len(edges & other["_edges"]) / min(len(edges), other["route_edges"])
            for other in selected if other is not candidate
        ), default=0.0)

    # Em caso de empate, min preserva a ordem de preferência da rota direta.
    while remaining and len(selected) < count:
        best = min(remaining, key=worst_overlap)
        remaining.remove(best)
        selected.append(best)
    for pop in selected:
        pop["sibling_overlap_pct"] = worst_overlap(pop)
    ordered = selected + remaining
    for pop in ordered:
        del pop["_edges"]
    return ordered


def write_header(path, brite_file, graph, pair, n_pops):
    routers = {"CLIENTE": pair["client_router"], "SERVIDOR": pair["server_router"]}
    pops = pair["pop_candidates"][:n_pops]
    for i, pop in enumerate(pops, 1):
        routers[f"POP{i}"] = pop["anchor_router"]

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("// Gerado por analyzer.py -- NAO EDITAR A MAO\n")
        handle.write(f"// Topologia: {brite_file}\n")
        handle.write("#ifndef TOPOLOGIA_INDICES_H\n#define TOPOLOGIA_INDICES_H\n\n")
        for name, node in routers.items():
            as_id = graph.nodes[node]["as_id"]
            index = graph.nodes[node]["index"]
            handle.write(f"const uint32_t AS_{name} = {as_id};\n")
            handle.write(f"const uint32_t IDX_{name} = {index};\n")
            print(f"{name:<8} nó {node:>4} -> AS {as_id}, índice {index}")
        handle.write(f"\nconst uint32_t N_POPS = {len(pops)};\n")
        handle.write("\n#endif // TOPOLOGIA_INDICES_H\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brite_file", help="arquivo .brite")
    parser.add_argument("--target", type=float, required=True, help="distância alvo em saltos")
    parser.add_argument("--tolerance", type=float, default=1.0, help="tolerância em saltos")
    parser.add_argument("--min-disjoint", type=int, default=2, choices=range(1, MAX_PATHS + 1),
                        help="mínimo de caminhos disjuntos em vértices")
    parser.add_argument("--rank", type=int, default=1, choices=range(1, MAX_PAIRS + 1),
                        help="posição do par usado no cabeçalho")
    parser.add_argument("--n-pops", type=int, default=2, choices=range(1, MAX_POPS + 1),
                        help="quantidade de PoPs a selecionar")
    parser.add_argument("--header", required=True, help="cabeçalho C++ de saída")
    parser.add_argument("--output", help="salva também o relatório JSON completo")
    args = parser.parse_args()

    paths = [Path(p).resolve() for p in (args.brite_file, args.header, args.output) if p]
    if len(set(paths)) != len(paths):
        parser.error("Use caminhos distintos para a topologia, o cabeçalho e o relatório.")

    graph = read_brite(args.brite_file)
    pairs = find_pairs(graph, args.target, args.tolerance, args.min_disjoint)
    if not pairs:
        parser.error("Nenhum par aprovado. Aumente --tolerance ou reduza --min-disjoint.")
    if args.rank > len(pairs):
        parser.error(f"Rank {args.rank} indisponível. Foram encontrados {len(pairs)} pares.")

    chosen = pairs[args.rank - 1]
    for pair in (pairs if args.output else [chosen]):
        pair["pop_candidates"] = rank_pops(graph, pair, args.n_pops)
    if args.output:
        report = {"core_stats": core_stats(graph), "target_hops": args.target, "pairs": pairs}
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"Relatório salvo em {args.output}")

    print(f"Par #{args.rank} com {chosen['distance_hops']} saltos e "
          f"{chosen['n_disjoint_paths']} caminhos disjuntos.")
    if len(chosen["pop_candidates"]) < args.n_pops:
        print(f"Aviso! Apenas {len(chosen['pop_candidates'])} PoPs disponíveis.")
    write_header(args.header, args.brite_file, graph, chosen, args.n_pops)
    print(f"Cabeçalho salvo em {args.header}")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(str(error)) from None
