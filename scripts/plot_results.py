import csv
import math
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "algo": row["algo"],
                # a veces viene con decimales desde el csv
                "alpha": int(round(float(row["alpha"]))),
                "k": int(row["k"]),
                "ef": int(row["ef_search"]),
                "recall": float(row["recall"]),
                "qps": float(row["qps"]),
                "build_ms": float(row["build_ms"]),
                "mem_mb": float(row["mem_mb"]),
                "aod": float(row["aod"]),
                "max_level": int(row["max_level"]),
            })
    return rows


def save_fig(fig, base_path):
    fig.savefig(base_path + ".png", dpi=300)
    fig.savefig(base_path + ".pdf")
    plt.close(fig)


def plot_hnsw_vs_nssg(rows, dataset_title, out_base):
    hnsw_rows = [r for r in rows if r["algo"] == "HNSW"]
    hnsw_max_level = hnsw_rows[0]["max_level"] if hnsw_rows else 0

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    styles = {
        "HNSW": {"color": "#1f77b4", "marker": "o", "label": f"USearch-HNSW (max_level={hnsw_max_level})"},
        "NSSG": {"color": "#d62728", "marker": "s", "label": "USearch-NSSG (nivel 0, α=60°)"},
    }

    for ax, k in zip(axes, (10, 100)):
        for algo in ("HNSW", "NSSG"):
            pts = sorted(
                (r for r in rows if r["algo"] == algo and r["k"] == k),
                key=lambda r: r["ef"],
            )
            ax.plot(
                [p["recall"] for p in pts],
                [p["qps"] for p in pts],
                linewidth=1.8,
                markersize=6,
                **styles[algo],
            )

        ax.set_title(f"{dataset_title} - Recall@{k} vs QPS")
        ax.set_xlabel(f"Recall@{k}")
        ax.set_ylabel("QPS (consultas/s)")
        ax.set_yscale("log")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, out_base)


def plot_alpha_curves(rows, dataset_title, out_base):
    by_alpha = defaultdict(list)
    for r in rows:
        if r["k"] == 10:
            by_alpha[r["alpha"]].append(r)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    markers = ["o", "s", "^", "D", "v"]

    for marker, alpha in zip(markers, sorted(by_alpha)):
        pts = sorted(by_alpha[alpha], key=lambda r: r["ef"])
        aod = pts[0]["aod"]
        ax.plot(
            [p["recall"] for p in pts],
            [p["qps"] for p in pts],
            marker=marker,
            linewidth=1.8,
            markersize=6,
            label=f"α = {alpha}° (AOD = {aod:.1f})",
        )

    ax.set_title(f"Sensibilidad de α en USearch-NSSG ({dataset_title}, Recall@10)")
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("QPS (consultas/s)")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, out_base)


def plot_alpha_tradeoff(rows, dataset_title, out_base):
    pts = sorted(
        (r for r in rows if r["k"] == 10 and r["ef"] == 64),
        key=lambda r: r["alpha"],
    )
    alphas = [p["alpha"] for p in pts]
    aods = [p["aod"] for p in pts]
    qps = [p["qps"] for p in pts]
    recalls = [p["recall"] * 100.0 for p in pts]

    fig, (ax_aod, ax_qps) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax_aod.plot(alphas, aods, marker="o", color="#2ca02c", linewidth=2)
    for x, y in zip(alphas, aods):
        ax_aod.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax_aod.set_title(f"{dataset_title} - AOD vs α")
    ax_aod.set_xlabel("Ángulo de poda α (°)")
    ax_aod.set_ylabel("AOD (vecinos por nodo)")
    ax_aod.set_xticks(alphas)
    ax_aod.set_ylim(0, max(aods) * 1.18)
    ax_aod.grid(True, linestyle="--", alpha=0.35)

    line_qps = ax_qps.plot(alphas, qps, marker="s", color="#1f77b4", linewidth=2, label="QPS (ef=64)")
    ax_qps.set_title(f"{dataset_title} - QPS vs Recall@10 (ef=64)")
    ax_qps.set_xlabel("Ángulo de poda α (°)")
    ax_qps.set_ylabel("QPS (consultas/s)", color="#1f77b4")
    ax_qps.tick_params(axis="y", labelcolor="#1f77b4")
    ax_qps.set_xticks(alphas)
    ax_qps.grid(True, linestyle="--", alpha=0.35)

    ax_rec = ax_qps.twinx()
    line_rec = ax_rec.plot(alphas, recalls, marker="^", linestyle="--", color="#d62728", linewidth=2, label="Recall@10 (%)")
    ax_rec.set_ylabel("Recall@10 (%)", color="#d62728")
    ax_rec.tick_params(axis="y", labelcolor="#d62728")
    rec_min = max(0, math.floor(min(recalls) - 2))
    ax_rec.set_ylim(rec_min, 100.5)

    lines = line_qps + line_rec
    ax_qps.legend(lines, [l.get_label() for l in lines], loc="center left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, out_base)


def main():
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)

    datasets = [
        ("sift1m", "SIFT-1M (128D)", "results/benchmark_sift1m.csv", "results/alpha_sift1m.csv"),
        ("fmnist", "Fashion-MNIST (784D)", "results/benchmark_fmnist.csv", "results/alpha_fmnist.csv"),
    ]

    for suffix, title, bench_csv, alpha_csv in datasets:
        bench_rows = load_rows(bench_csv)
        alpha_rows = load_rows(alpha_csv)

        plot_hnsw_vs_nssg(bench_rows, title, os.path.join(out_dir, f"fig1_hnsw_vs_nssg_{suffix}"))
        plot_alpha_curves(alpha_rows, title, os.path.join(out_dir, f"fig2_alpha_recall_qps_{suffix}"))
        plot_alpha_tradeoff(alpha_rows, title, os.path.join(out_dir, f"fig3_alpha_tradeoff_{suffix}"))
        print(f"listo {suffix} en {out_dir}")


if __name__ == "__main__":
    main()
