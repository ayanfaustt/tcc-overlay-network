#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metrics.py
==========
Le os CSVs brutos que a simulacao grava em cada <resultado>/<politica>/ e
compara as politicas -- dentro de um cenario e ENTRE cenarios.

    python3 metrics.py res-final res-final-perda

PARAMETROS
--------------
    latencia   RTT medio (ida e volta), do client_data.csv. E o percurso
               completo entrada -> reacao na tela, nao o atraso de ida.
    perda      do summary<N>.csv quando ele existe: (enviados - recebidos) /
               enviados, com o denominador contado pelo proprio simulador.
               Sem esse arquivo, cai no calculo por lacuna na sequencia
               (esperados = max(seq)-min(seq)+1), que ignora o
               que se perdeu antes do primeiro e depois do ultimo pacote
               recebido -- uma politica que parasse de receber no fim da
               execucao teria essa perda invisivel. A coluna 'fonte' da
               tabela diz qual dos dois foi usado.
    trocas     linhas do switches<N>.csv. Arquivo AUSENTE vira NaN.
               zero: zero significa que não houve trocas.
    jitter     media do |RTT(i+1) - RTT(i)|, em ordem de SEQUENCIA: quanto
               a latencia balanca de um pacote para o seguinte. 
               A funcao game_traffic_jitter() tambem devolve a
               parcela medida apenas DENTRO de um mesmo caminho, gravada
               como 'jitter_intra' no --csv.
    p95, p99   cauda do RTT. A funcao objetivo do AG poe 70% do peso do
               termo de atraso no p95 e so 30% na media.
    reord      fracao de pacotes que chegaram fora de ordem.
    ganho      reducao da latencia media contra a politica 'direto' do
               MESMO cenario (sem overlay, roteamento IP direto).

USO
    python3 metrics.py res-final
    python3 metrics.py res-final res-final-perda
    python3 metrics.py res-* --p95          # inclui cauda e reordenacao
    python3 metrics.py res-* --cpu          # custo de CPU do AG por rodada
    python3 metrics.py res-final --csv m.csv

Requisitos: pandas, numpy. scipy e opcional (sem ele, o valor critico de t
vem de uma tabela interna).
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd


POLICY_ORDER = ["direct", "static1", "static2", "static",
         "greedy", "greedy-h", "ga"]
POLICY_LABEL = {
    "direct":    "Roteamento IP direto",
    "static1": "Desvio fixo (PoP 1)",
    "static2": "Desvio fixo (PoP 2)",
    "static":  "Desvio fixo",
    "greedy":    "Selecao gulosa",
    "greedy-h":  "Gulosa c/ histerese",
    "ga":        "Selecao por AG",
}

# t_{0,975; gl} para os tamanhos de amostra usuais. Usado quando scipy nao
# esta disponivel; a interpolacao entre pontos da tabela e linear em 1/gl,
# que e onde a cauda de t se comporta quase como reta.
_T_TABLE = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
          20: 2.086, 24: 2.064, 29: 2.045, 30: 2.042, 40: 2.021,
          60: 2.000, 120: 1.980}


def critical_t(degrees_of_freedom):
    """t_{0,975; gl}. Com gl grande tende a 1,96, o valor da normal."""
    if degrees_of_freedom < 1:
        return float("nan")
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, degrees_of_freedom))
    except Exception:
        pass
    if degrees_of_freedom in _T_TABLE:
        return _T_TABLE[degrees_of_freedom]
    keys = sorted(_T_TABLE)
    if degrees_of_freedom > keys[-1]:
        return 1.960
    lower = max(entry for entry in keys if entry < degrees_of_freedom)
    upper = min(entry for entry in keys if entry > degrees_of_freedom)
    # interpola em 1/gl
    f = (1.0 / degrees_of_freedom - 1.0 / lower) / (1.0 / upper - 1.0 / lower)
    return _T_TABLE[lower] + f * (_T_TABLE[upper] - _T_TABLE[lower])


def mean_with_ci95(values):
    values = np.asarray([value for value in values
                         if value is not None and not np.isnan(value)], float)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        # Uma observacao nao permite estimar variancia. Devolver 0 fingiria
        # precisao infinita; NaN deixa a lacuna visivel na tabela.
        return float(values[0]), float("nan")
    return (float(values.mean()),
            float(critical_t(len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))))


def paired_ci95(first, second):
    """IC95 da diferenca a - b, pareada elemento a elemento."""
    shared_index = first.index.intersection(second.index)
    differences = (first.loc[shared_index].astype(float) - second.loc[shared_index].astype(float)).dropna()
    if len(differences) < 2:
        return float("nan"), float("nan"), len(differences)
    mean, half_width = mean_with_ci95(differences.to_numpy())
    return mean, half_width, len(differences)


def loss_from_sequence_gaps(data):
    """Perda ESTIMADA pelas lacunas na sequencia recebida."""
    if data is None or data.empty or "seq" not in data.columns:
        return float("nan")
    sequence = data.seq.to_numpy()
    expected = int(sequence.max() - sequence.min()) + 1
    if expected <= 0:
        return float("nan")
    return 100.0 * (expected - len(np.unique(sequence))) / expected


def loss_from_counters(summary):
    """Perda CONTADA: denominador = pacotes que o cliente realmente enviou,
    registrado pelo proprio simulador em summary<N>.csv."""
    if summary is None or summary.empty:
        return float("nan")
    if not {"data_sent", "data_received"} <= set(summary.columns):
        return float("nan")
    sent = float(summary.data_sent.iloc[0])
    received = float(summary.data_received.iloc[0])
    if sent <= 0:
        return float("nan")
    return 100.0 * (sent - received) / sent


def reordering_fraction(data):
    """Fracao (%) de pacotes que chegaram fora de ordem."""
    if data is None or data.empty or "seq" not in data.columns:
        return float("nan")
    ordered = data.sort_values("time_s") if "time_s" in data.columns else data
    sequence = ordered.seq.to_numpy()
    if sequence.size < 2:
        return float("nan")
    running_max = np.maximum.accumulate(sequence)
    out_of_order = int(np.sum(sequence[1:] < running_max[:-1]))
    return 100.0 * out_of_order / sequence.size


def game_traffic_jitter(data):
    """Jitter do trafego da aplicacao: media do modulo da diferenca entre RTTs
    consecutivos, em ms. Devolve (total, intra).
    """
    if data is None or data.empty or "rtt_ms" not in data.columns:
        return float("nan"), float("nan")
    ordered = data.sort_values("seq") if "seq" in data.columns else data
    round_trips = ordered.rtt_ms.to_numpy(dtype=float)
    if round_trips.size < 2:
        return float("nan"), float("nan")

    deltas = np.abs(np.diff(round_trips))
    if not np.isfinite(deltas).any():
        return float("nan"), float("nan")
    overall = float(np.nanmean(deltas))

    if "path_id" not in ordered.columns:
        return overall, float("nan")
    paths = ordered.path_id.to_numpy()
    same_path = paths[1:] == paths[:-1]
    if not same_path.any() or not np.isfinite(deltas[same_path]).any():
        return overall, float("nan")
    return overall, float(np.nanmean(deltas[same_path]))


def metrics_for_seed(policy_dir, seed):
    """Metricas de UMA replicacao. Arquivo ausente vira NaN, nao excecao:
    diretorios parciais e politicas sem switches.csv sao normais."""
    def read_csv(name):
        path = os.path.join(policy_dir, name.format(seed=seed))
        if not os.path.isfile(path):
            return None
        try:
            frame = pd.read_csv(path)
            return frame if not frame.empty else None
        except Exception:
            return None

    metrics = {"seed": seed}

    summary = read_csv("summary{seed}.csv")

    client = read_csv("client_data{seed}.csv")
    if client is not None and "rtt_ms" in client.columns:
        client = client.sort_values("time_s")
        metrics["latency"] = float(client.rtt_ms.mean())
        metrics["p95"] = float(client.rtt_ms.quantile(0.95))
        metrics["p99"] = float(client.rtt_ms.quantile(0.99))
        metrics["reorder"] = reordering_fraction(client)

        counted = loss_from_counters(summary)
        if np.isfinite(counted):
            metrics["loss"] = counted
            metrics["loss_source"] = "counted"
        else:
            metrics["loss"] = loss_from_sequence_gaps(client)
            metrics["loss_source"] = "gap"

        metrics["jitter"], metrics["jitter_intra"] = game_traffic_jitter(client)

        if "gap_ms" in client.columns and len(client) > 2:
            gaps = client.gap_ms.to_numpy(dtype=float)
            index = int(np.nanargmax(gaps))
            metrics["outage_s"] = float(gaps[index]) / 1000.0
            if index > 0 and "seq" in client.columns:
                sequence_numbers = client.seq.to_numpy()
                last_before = int(sequence_numbers[:index].max())
                first_after = int(sequence_numbers[index])

                if first_after <= last_before:
                    after = sequence_numbers[index:]
                    later = after[after > last_before]
                    first_after = (int(later.min()) if later.size
                                   else last_before + 1)
                    
                received = set(sequence_numbers.tolist())
                metrics["lost_in_event"] = sum(
                    1 for number in range(last_before + 1, first_after)
                    if number not in received)
                
            if "path_id" in client.columns and index > 0:
                metrics["path_before"] = int(client.path_id.iloc[index - 1])
                metrics["path_after"] = int(client.path_id.iloc[index])

    paths = os.path.join(policy_dir, "switches{seed}.csv".format(seed=seed))
    if not os.path.isfile(paths):
        print(f"[aviso] {paths} ausente; trocas = NaN nesta replicacao",
              file=sys.stderr)
        metrics["switches"] = float("nan")
    else:
        switches_frame = read_csv("switches{seed}.csv")
        metrics["switches"] = 0 if switches_frame is None else int(len(switches_frame))

    if summary is not None and "cpu_ga_max_us" in summary.columns:
        metrics["cpu_ga_mean_us"] = float(summary.cpu_ga_mean_us.iloc[0])
        metrics["cpu_ga_max_us"] = float(summary.cpu_ga_max_us.iloc[0])
        if "cpu_ga_p95_us" in summary.columns:
            metrics["cpu_ga_p95_us"] = float(summary.cpu_ga_p95_us.iloc[0])
    return metrics


def collect_scenario(directory, policies=None):

    if not os.path.isdir(directory):
        print(f"[aviso] {directory} nao e um diretorio; pulado.", file=sys.stderr)
        return {}
    result = {}
    subdirs = sorted(entry for entry in os.listdir(directory)
                  if os.path.isdir(os.path.join(directory, entry)))
    if policies:
        subdirs = [entry for entry in subdirs if entry in policies]
    for policy in subdirs:
        policy_dir = os.path.join(directory, policy)
        seeds = sorted({int(match.group(1)) for path in
                           glob.glob(os.path.join(policy_dir, "client_data*.csv"))
                           for match in [re.search(r"(\d+)\.csv$", path)] if match})
        if not seeds:
            continue
        result[policy] = pd.DataFrame([metrics_for_seed(policy_dir, seed) for seed in seeds]
                                ).set_index("seed")

        result[policy].attrs["policy_dir"] = policy_dir
    return result


def sort_policies(policies):
    return ([policy for policy in POLICY_ORDER if policy in policies]
            + sorted(policy for policy in policies
                     if policy not in POLICY_ORDER))


def print_outage_table(name, findings, threshold_s=0.5):
    policies = sort_policies(findings.keys())
    relevant = [policy for policy in policies
           if "outage_s" in findings[policy].columns
           and mean_with_ci95(findings[policy]["outage_s"])[0] > threshold_s]
    
    if not relevant:
        return
    width = max(len(POLICY_LABEL.get(policy, policy)) for policy in relevant) + 2
    print(f"\n--- {name}: interrupcao de servico ---")
    header = (f"{'Politica':<{width}}{'maior interrupcao':>22}"
           f"{'pacotes perdidos':>20}{'voltou pelo caminho':>30}")
    print(header)
    print("-" * len(header))

    for policy in relevant:
        frame = findings[policy]
        outage_mean, outage_ci = mean_with_ci95(frame["outage_s"])
        loss_mean, loss_ci = (mean_with_ci95(frame["lost_in_event"])
                  if "lost_in_event" in frame.columns else (np.nan, np.nan))
        if "path_after" in frame.columns:
            arrivals = frame["path_after"].dropna()
            counts = arrivals.astype(int).value_counts()
            total = int(counts.sum())
            return_path = ", ".join(
                f"{path} ({100*count/total:.0f}%)"
                for path, count in counts.items()) if total else "-"
            consistency = ""
        else:
            return_path, consistency = "-", ""
        print(f"{POLICY_LABEL.get(policy, policy):<{width}}"
              f"{outage_mean:>15.2f} ±{outage_ci:<5.2f} s"
              f"{loss_mean:>14.1f} ±{loss_ci:<4.1f}"
              f"{return_path + consistency:>30}")
    print("\n  'voltou pelo caminho' e o path_id da primeira chegada apos a")
    print("  interrupcao, com a fracao das replicacoes em cada caminho, da")
    print("  mais frequente para a menos. 0 = direto, 1 e 2 = relays.")


def print_scenario_table(name, findings, with_p95=False):
    policies = sort_policies(findings.keys())
    if not policies:
        print(f"\n=== {name}: nenhum resultado encontrado ===")
        return

    reference_latency = mean_with_ci95(findings["direct"]["latency"])[0] if "direct" in findings else None
    width = max(len(POLICY_LABEL.get(policy, policy)) for policy in policies) + 2

    print(f"\n=== {name} ===")
    header = f"{'Politica':<{width}}{'n':>4}{'Latencia media':>20}"
    if with_p95:
        header += f"{'p95':>18}{'p99':>18}{'reord.':>14}"
    header += f"{'Jitter':>14}{'Perda':>15}{'Trocas':>14}{'Ganho':>9}"
    print(header)
    print("-" * len(header))

    sources = set()
    for policy in policies:
        frame = findings[policy]
        latency_mean, latency_ci = mean_with_ci95(frame["latency"]) if "latency" in frame else (np.nan, np.nan)
        loss_mean, loss_ci = mean_with_ci95(frame["loss"]) if "loss" in frame else (np.nan, np.nan)
        switch_mean, switch_ci = mean_with_ci95(frame["switches"]) if "switches" in frame else (np.nan, np.nan)
        row = f"{POLICY_LABEL.get(policy, policy):<{width}}{len(frame):>4}"
        row += f"{latency_mean:>12.1f} ±{latency_ci:<6.1f}"
        if with_p95:
            value, ci = mean_with_ci95(frame["p95"]) if "p95" in frame else (np.nan, np.nan)
            row += f"{value:>11.1f} ±{ci:<5.1f}"
            value, ci = mean_with_ci95(frame["p99"]) if "p99" in frame else (np.nan, np.nan)
            row += f"{value:>11.1f} ±{ci:<5.1f}"
            value, ci = mean_with_ci95(frame["reorder"]) if "reorder" in frame else (np.nan, np.nan)
            row += f"{value:>7.2f}% ±{ci:<4.2f}"
        jitter_mean, jitter_ci = mean_with_ci95(frame["jitter"]) if "jitter" in frame else (np.nan, np.nan)
        row += f"{jitter_mean:>8.2f} ±{jitter_ci:<4.2f}"
        row += f"{loss_mean:>8.2f}% ±{loss_ci:<4.2f}"
        row += f"{switch_mean:>8.1f} ±{switch_ci:<4.1f}"
        if reference_latency and policy != "direct" and np.isfinite(latency_mean):
            row += f"{100*(latency_mean/reference_latency - 1):>+8.0f}%"
        else:
            row += f"{'--':>9}"
        print(row)
        if "loss_source" in frame:
            sources |= set(frame["loss_source"].dropna().unique())

    if sources == {"gap"}:
        print("\n  [perda estimada por lacuna na sequencia: o summary<N>.csv nao\n   existe ou tem as colunas antigas (data_enviados/data_recebidos em vez\n   de data_sent/data_received). Subestima a perda no inicio e no fim da\n   execucao -- confira o cabecalho antes de usar estes numeros.]")
    elif len(sources) > 1:
        print("\n  [ATENCAO: a perda vem de fontes DIFERENTES entre replicacoes")
        print(f"   ({', '.join(sorted(sources))}). Reexecute a campanha inteira")
        print("   com o mesmo binario antes de usar estes numeros.]")


POLICY_COLOR = {
    "direct":   "#CC79A7",
    "static1":  "#E69F00",
    "static2":  "#56B4E9",
    "static":   "#56B4E9",
    "greedy":   "#D55E00",
    "greedy-h": "#009E73",
    "ga":       "#0072B2",
}
POLICY_DASH = {
    "direct":   (0, (1, 1.4)),
    "static1":  (0, (5, 2)),
    "static2":  (0, (5, 2, 1, 2)),
    "static":   (0, (5, 2, 1, 2)),
    "greedy":   (0, (3, 1.4)),
    "greedy-h": (0, (1, 1.2, 4, 1.2)),
    "ga":       (0, ()),
}
DYNAMIC_POLICIES = ["greedy", "greedy-h", "ga"]
SMOOTH_PACKETS = 20          # 1 s de dados, para a serie temporal
POLICY_CHART_LABEL = {
    "direct":   "Sem overlay",
    "static1":  "Desvio fixo (relay 1)",
    "static2":  "Desvio fixo (relay 2)",
    "static":   "Desvio fixo",
    "greedy":   "Seleção gulosa",
    "greedy-h": "Gulosa com histerese",
    "ga":       "Seleção por AG",
}
POLICY_SHORT = {"greedy": "Gulosa", "greedy-h": "Gulosa com histerese",
                "ga": "Ag"}


def _chart_label(policy):
    return POLICY_CHART_LABEL.get(policy, POLICY_LABEL.get(policy, policy))


def _scenario_title(name):
    pretty = re.sub(r"^res[-_]?", "", name).replace("-", " ").replace("_", " ")
    return pretty.capitalize() if pretty else name


def _apply_paper_style(pyplot):
    """Figura para artigo."""
    pyplot.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "lines.linewidth": 1.4,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
    })


def _read_round_trips(policy_dir, seed=None):
    """Amostras de RTT dos client_data<N>.csv de uma politica.
    """
    if seed is not None:
        path = os.path.join(policy_dir, f"client_data{seed}.csv")
        if not os.path.isfile(path):
            return None
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    samples = []
    for path in sorted(glob.glob(os.path.join(policy_dir, "client_data*.csv"))):
        try:
            frame = pd.read_csv(path, usecols=["rtt_ms"])
        except Exception:
            continue
        samples.append(frame.rtt_ms.to_numpy(dtype=float))
    if not samples:
        return None
    values = np.concatenate(samples)
    return values[np.isfinite(values)]


def chart_latency_cdf(name, findings, path):
    """Distribuicao acumulada do RTT por politica.
    """
    import matplotlib.pyplot as pyplot
    _apply_paper_style(pyplot)
    figure, axes = pyplot.subplots(figsize=(6.3, 3.3))
    quantiles = np.linspace(0.0, 1.0, 1200)
    upper, lower, drawn = 0.0, float("inf"), 0
    for policy in sort_policies(findings.keys()):
        policy_dir = findings[policy].attrs.get("policy_dir")
        if not policy_dir:
            continue
        values = _read_round_trips(policy_dir)
        if values is None or values.size == 0:
            continue
        axes.plot(np.quantile(values, quantiles), quantiles,
                  color=POLICY_COLOR.get(policy, "#444444"),
                  linestyle=POLICY_DASH.get(policy, (0, ())),
                  label=_chart_label(policy))
        upper = max(upper, float(np.quantile(values, 0.99)))
        lower = min(lower, float(np.quantile(values, 0.002)))
        drawn += 1
    if not drawn:
        pyplot.close(figure)
        return None
    margin = 0.03 * (upper - lower)
    left = max(0.0, lower - margin)
    axes.axhline(0.95, color="#666666", linewidth=0.6, linestyle=(0, (2, 2)))
    axes.annotate("p95", xy=(left, 0.95), xytext=(3, 3),
                  textcoords="offset points", ha="left", fontsize=7,
                  color="#666666")
    axes.set_xlim(left, upper + margin)
    axes.set_ylim(0, 1.0)
    axes.set_xlabel("Tempo de ida e volta (ms)")
    axes.set_ylabel("Fração das respostas")
    axes.legend(loc="lower right", frameon=False)
    figure.savefig(path)
    pyplot.close(figure)
    return path


def chart_failure_timeline(name, findings, path, marks=(35, 45, 55)):
    """RTT recebido ao longo de uma replicacao, caminho direto contra AG.
    """
    if "direct" not in findings or "ga" not in findings:
        return None
    reference = findings["direct"]
    if "outage_s" not in reference.columns:
        return None
    outages = reference["outage_s"].dropna()
    if outages.empty:
        return None
    seed = int((outages - outages.median()).abs().idxmin())

    import matplotlib.pyplot as pyplot
    _apply_paper_style(pyplot)
    figure, axes = pyplot.subplots(figsize=(6.3, 3.0))
    drawn, spans, samples = 0, [], []
    for policy in ("direct", "ga"):
        policy_dir = findings[policy].attrs.get("policy_dir")
        frame = (_read_round_trips(policy_dir, seed=seed)
                 if policy_dir else None)
        if frame is None or "rtt_ms" not in frame.columns:
            continue
        frame = frame.sort_values("time_s")
        time = frame.time_s.to_numpy(dtype=float)
        round_trip = (frame.rtt_ms.rolling(SMOOTH_PACKETS, center=True,
                                           min_periods=1).median()
                      .to_numpy(dtype=float))
        holes = np.flatnonzero(np.diff(time) > 0.2) + 1
        if holes.size:
            time = np.insert(time, holes, np.nan)
            round_trip = np.insert(round_trip, holes, np.nan)
            widest = int(np.argmax(np.diff(frame.time_s.to_numpy(float))))
            spans.append((policy,
                          float(frame.time_s.iloc[widest]),
                          float(frame.time_s.iloc[widest + 1])))
        samples.append(round_trip[np.isfinite(round_trip)])
        axes.plot(time, round_trip,
                  color=POLICY_COLOR[policy], linestyle=POLICY_DASH[policy],
                  linewidth=1.2, label=_chart_label(policy))
        drawn += 1
    if drawn < 2:
        pyplot.close(figure)
        return None

    for policy, start, end in spans:
        axes.axvspan(start, end, color=POLICY_COLOR[policy], alpha=0.12,
                     zorder=0, linewidth=0)
    if spans:
        policy, start, end = max(spans, key=lambda item: item[2] - item[1])
        axes.annotate(f"{end - start:.2f} s sem resposta",
                      xy=((start + end) / 2, 0.93),
                      xycoords=("data", "axes fraction"),
                      ha="center", fontsize=7, color=POLICY_COLOR[policy],
                      bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                edgecolor="none", alpha=0.85))
    if samples:
        axes.set_ylim(0, float(np.quantile(np.concatenate(samples), 0.995)))
    for mark in marks:
        axes.axvline(mark, color="#888888", linewidth=0.6,
                     linestyle=(0, (2, 2)), zorder=0)
        axes.annotate(f"{mark} s",
                      xy=(mark, 0.0), xycoords=("data", "axes fraction"),
                      xytext=(2, 4), textcoords="offset points",
                      fontsize=7, color="#888888")
    axes.set_xlabel("Tempo de simulação (s)")
    axes.set_ylabel("Tempo de ida e volta (ms)")
    axes.legend(loc="upper left", frameon=False)
    figure.savefig(path)
    pyplot.close(figure)
    return (path, seed)


def chart_switch_latency(scenarios, path):
    """Trocas contra latencia nas tres politicas dinamicas, um painel por
    cenario.
    """
    usable = [(name, findings) for name, findings in scenarios
              if any(policy in findings for policy in DYNAMIC_POLICIES)]
    if not usable:
        return None

    import matplotlib.pyplot as pyplot
    _apply_paper_style(pyplot)
    figure, axes_row = pyplot.subplots(
        1, len(usable), figsize=(6.3, 2.6), squeeze=False)
    for axes, (name, findings) in zip(axes_row[0], usable):
        placed = []
        for policy in DYNAMIC_POLICIES:
            if policy not in findings:
                continue
            frame = findings[policy]
            if "switches" not in frame or "latency" not in frame:
                continue
            switch_mean, switch_ci = mean_with_ci95(frame["switches"])
            latency_mean, latency_ci = mean_with_ci95(frame["latency"])
            if not (np.isfinite(switch_mean) and np.isfinite(latency_mean)):
                continue
            axes.errorbar(switch_mean, latency_mean,
                          xerr=switch_ci, yerr=latency_ci,
                          marker="o", markersize=5, capsize=2.5,
                          linewidth=1.0, color=POLICY_COLOR[policy],
                          label=_chart_label(policy))
            placed.append((policy, switch_mean, latency_mean))
        axes.margins(x=0.30, y=0.30)
        axes.set_title(_scenario_title(name))
        axes.set_xlabel("Trocas de caminho")
        left, right = axes.get_xlim()
        for policy, x, y in placed:
            position = (x - left) / (right - left) if right > left else 0.5
            align = ("left" if position < 0.34
                     else "right" if position > 0.66 else "center")
            offset = (3, 9) if align == "left" else (
                (-3, 9) if align == "right" else (0, 9))
            axes.annotate(POLICY_SHORT.get(policy, policy),
                          xy=(x, y), xytext=offset,
                          textcoords="offset points", ha=align, fontsize=7,
                          color=POLICY_COLOR[policy])
    axes_row[0][0].set_ylabel("Latência média (ms)")
    figure.savefig(path)
    pyplot.close(figure)
    return path


def write_charts(scenarios, outdir):
    """Grava os tres graficos em PDF."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401
    except Exception:
        print("[erro] --chart precisa do matplotlib. Instale com "
              "'pip install matplotlib' e rode de novo.", file=sys.stderr)
        return []

    os.makedirs(outdir, exist_ok=True)
    written = []

    name, findings = scenarios[0]
    result = chart_latency_cdf(name, findings,
                               os.path.join(outdir, "cdf-latencia.pdf"))
    if result:
        written.append(result)
        print(f"[ok] {result}  (CDF do RTT, cenario {name})")

    def worst_outage(findings):
        values = [mean_with_ci95(frame["outage_s"])[0]
                  for frame in findings.values()
                  if "outage_s" in frame.columns]
        values = [value for value in values if np.isfinite(value)]
        return max(values) if values else float("-inf")

    failure = max(scenarios, key=lambda item: worst_outage(item[1]))
    if np.isfinite(worst_outage(failure[1])):
        result = chart_failure_timeline(
            failure[0], failure[1],
            os.path.join(outdir, "serie-falha.pdf"))
        if result:
            written.append(result[0])
            print(f"[ok] {result[0]}  (serie temporal, cenario "
                  f"{failure[0]}, semente {result[1]})")

    result = chart_switch_latency(
        scenarios, os.path.join(outdir, "trocas-latencia.pdf"))
    if result:
        written.append(result)
        print(f"[ok] {result}  (trocas contra latencia, "
              f"{len(scenarios)} cenario(s))")
    return written


PROBE_INTERVAL_US = 500_000.0


def print_cpu_table(name, findings):
    """Custo de CPU do AG por rodada de sondagem, do summary<N>.csv.
    """
    policies = [policy for policy in sort_policies(findings.keys())
                if "cpu_ga_mean_us" in findings[policy].columns
                and findings[policy]["cpu_ga_mean_us"].notna().any()]
    if not policies:
        return
    width = max(len(POLICY_LABEL.get(policy, policy)) for policy in policies) + 2
    print(f"\n--- {name}: custo de CPU do AG por rodada (us) ---")
    header = (f"{'Replicacoes de':<{width}}{'media':>16}{'media dos p95':>18}"
              f"{'pior rodada':>14}{'pior / 500 ms':>16}")
    print(header)
    print("-" * len(header))
    worst_overall = float("nan")
    for policy in policies:
        frame = findings[policy]
        mean_value, mean_ci = mean_with_ci95(frame["cpu_ga_mean_us"])
        if "cpu_ga_p95_us" in frame.columns:
            p95_value = float(frame["cpu_ga_p95_us"].mean())
        else:
            p95_value = float("nan")
        worst = float(frame["cpu_ga_max_us"].max())
        worst_overall = (worst if not np.isfinite(worst_overall)
                         else max(worst_overall, worst))
        row = f"{POLICY_LABEL.get(policy, policy):<{width}}"
        row += f"{mean_value:>9.1f} ±{mean_ci:<5.1f}"
        row += (f"{p95_value:>18.1f}" if np.isfinite(p95_value)
                else f"{'--':>18}")
        row += f"{worst:>14.1f}"
        row += f"{100 * worst / PROBE_INTERVAL_US:>15.3f}%"
        print(row)

    print("\n  Tempo de relogio real, fora do relogio simulado. O cronometro")
    print("  envolve AddRound, que executa as geracoes do AG sobre a janela")
    print("  de historico, e AddRound roda em TODA replicacao, mesmo quando")
    print("  o AG nao decide. Portanto todas as linhas medem o custo do AG,")
    print("  nao o custo da politica que nomeia a linha, e a tabela NAO")
    print("  compara AG e gulosa -- a regra gulosa fica fora do cronometro.")
    print("  'media dos p95' e a media dos percentis 95 de cada execucao, e")
    print("  nao o percentil 95 do conjunto de todas as rodadas.")
    if np.isfinite(worst_overall):
        print(f"\n  Pior rodada do cenario: {worst_overall:.1f} us, "
              f"{100 * worst_overall / PROBE_INTERVAL_US:.3f}% dos 500 ms "
              f"entre sondagens.")


def print_paired_comparison(scenarios, with_p95=False, reference="greedy"):

    usable = [(name, findings) for name, findings in scenarios if "ga" in findings and reference in findings]
    if not usable:
        return
    reference_label = POLICY_LABEL.get(reference, reference)
    print(f"\n\n=== Selecao por AG contra {reference_label.lower()} "
          f"(diferencas pareadas por semente) ===")

    metric_rows = [("latency",  "latencia (ms)", "{:+8.2f}"),
                   ("switches", "trocas",        "{:+8.2f}"),
                   ("loss",     "perda (%)",     "{:+8.3f}"),
                   ("jitter",   "jitter (ms)",   "{:+8.3f}")]
    if with_p95:
        metric_rows.insert(1, ("p95", "p95 (ms)", "{:+8.2f}"))
        metric_rows.append(("reorder", "reordenacao (%)", "{:+8.3f}"))

    header = (f"{'Cenario':<16}{'Metrica':<18}{'dif. (AG - ref)':>18}"
              f"{'IC95':>12}{'n':>5}  veredito")
    print(header)
    print("-" * (len(header) + 10))

    for name, findings in usable:
        first_row = True
        for column, label, fmt in metric_rows:
            if column not in findings["ga"] or column not in findings[reference]:
                continue
            mean, half_width, count = paired_ci95(findings["ga"][column],
                                                  findings[reference][column])
            if not np.isfinite(mean):
                continue
            if np.isfinite(half_width) and abs(mean) > half_width:
                verdict = "AG MELHOR" if mean < 0 else "AG PIOR"
            else:
                verdict = "sem evidencia de diferenca"
            print(f"{(name if first_row else ''):<16}{label:<18}"
                  + fmt.format(mean) + f"{half_width:>11.3f}{count:>5}  {verdict}")
            first_row = False
        print()

    print("  Diferenca negativa = o AG entregou menos (melhor em todas as")
    print("  metricas acima, todas do tipo 'quanto menor, melhor').")
    print("  'AG MELHOR'/'AG PIOR' = o IC95 da diferenca pareada nao contem")
    print("  zero. 'sem evidencia de diferenca' e exatamente isso, e NAO")
    print("  equivale a 'as politicas sao equivalentes': para afirmar")
    print("  equivalencia seria preciso um teste proprio (TOST) com uma")
    print("  margem de indiferenca definida ANTES de olhar os dados.")


def main():
    parser = argparse.ArgumentParser(
        description="Compara politicas lendo os CSVs brutos de cada rodada, "
                    "dentro de um cenario e entre cenarios.")
    parser.add_argument("directories", nargs="+",
                    help="um ou mais diretorios de resultados "
                         "(ex.: res-final res-final-perda)")
    parser.add_argument("--politicas", default=None, dest="policies",
                    help="subconjunto, separado por espaco (ex.: 'greedy ga')")
    parser.add_argument("--p95", action="store_true",
                    help="inclui p95, p99 e reordenacao (cauda da latencia e "
                         "efeito das trocas sobre a ordem dos pacotes)")
    parser.add_argument("--referencia", default="greedy", dest="reference",
                    help="politica de referencia na comparacao pareada "
                         "(default greedy; use greedy-h para a gulosa com "
                         "histerese fixa)")
    parser.add_argument("--limiar-falha", type=float, default=0.5,
                    dest="failure_threshold",
                    help="segundos acima dos quais a maior lacuna entre "
                         "chegadas conta como interrupcao de servico "
                         "(default 0.5); abaixo disso a tabela de falha nem "
                         "aparece")
    parser.add_argument("--chart", nargs="?", const="figuras", default=None,
                    metavar="DIR",
                    help="grava tres graficos em PDF no diretorio informado "
                         "(default 'figuras'), a CDF do RTT, a serie temporal "
                         "da falha e trocas contra latencia")
    parser.add_argument("--cpu", action="store_true",
                    help="inclui a tabela de custo de CPU do AG por rodada de "
                         "sondagem, lida do summary<N>.csv")
    parser.add_argument("--csv", default=None,
                    help="grava as metricas por semente e cenario num CSV")
    args = parser.parse_args()

    policies = args.policies.split() if args.policies else None
    scenarios = []
    for directory in args.directories:
        findings = collect_scenario(directory.rstrip("/"), policies)
        if findings:
            scenarios.append((os.path.basename(directory.rstrip("/")), findings))

    if not scenarios:
        sys.exit("ERRO: nenhum client_data<N>.csv encontrado nos diretorios "
                 "informados.")

    for name, findings in scenarios:
        print_scenario_table(name, findings, args.p95)
        print_outage_table(name, findings, args.failure_threshold)
        if args.cpu:
            print_cpu_table(name, findings)
    if any("ga" in findings for _, findings in scenarios):
        print_paired_comparison(scenarios, args.p95, args.reference)
        if (args.reference != "greedy-h"
                and any("greedy-h" in findings for _, findings in scenarios)):
            print_paired_comparison(scenarios, args.p95, "greedy-h")

    if args.chart:
        write_charts(scenarios, args.chart)

    if args.csv:
        frames = [frame.assign(policy=policy, scenario=name)
                  for name, findings in scenarios for policy, frame in findings.items()]
        pd.concat(frames).reset_index().to_csv(args.csv, index=False)
        print(f"\n[ok] metricas por semente salvas em {args.csv}")


if __name__ == "__main__":
    main()