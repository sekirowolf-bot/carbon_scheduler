"""
Generates additional model and algorithm comparison charts from the saved
controlled benchmark results (experiments/results/benchmark_results.json
and lstm_mae.json) and saves them to docs/ml2_figures/.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "ml2_figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

with open(os.path.join(RESULTS_DIR, "benchmark_results.json"), "r") as f:
    results = json.load(f)

with open(os.path.join(RESULTS_DIR, "lstm_mae.json"), "r") as f:
    lstm_mae = json.load(f)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

COLORS = ["#64748B", "#0EA5E9", "#F59E0B", "#10B981", "#6366F1", "#EC4899"]


def plot_pareto_tradeoff():
    """Fig 4: Carbon Emissions vs. Deadline Violation Rate (Pareto Trade-off)."""
    fig, ax = plt.subplots(figsize=(9.5, 6))

    carbons = [r["total_carbon_kg"] for r in results]
    violations = [r["violation_rate_pct"] for r in results]
    names = [r["strategy"] for r in results]
    throughputs = [r["throughput_jobs_per_hr"] for r in results]

    for i, (c, v, name, tp) in enumerate(zip(carbons, violations, names, throughputs)):
        ax.scatter(v, c, s=tp * 220, color=COLORS[i], edgecolor="#0F172A", linewidth=1.4, alpha=0.9, zorder=4, label=name)
        offset_x = 1.2 if v < 38 else -7.5
        offset_y = 1.4 if i % 2 == 0 else -2.6
        if name == "Spatial Shifting":
            offset_x, offset_y = 1.4, -1.0
        elif name == "PPO RL Agent":
            offset_x, offset_y = -11.5, 1.8
        ax.annotate(
            f"{name}\n({c:.1f} kg, {v:.1f}%)",
            xy=(v, c),
            xytext=(v + offset_x, c + offset_y),
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )

    # Pareto frontier (Spatial Shifting -> Combined Heuristic -> Combined + Migration)
    pareto_pts = sorted(
        [(results[1]["violation_rate_pct"], results[1]["total_carbon_kg"]),
         (results[3]["violation_rate_pct"], results[3]["total_carbon_kg"]),
         (results[5]["violation_rate_pct"], results[5]["total_carbon_kg"])],
        key=lambda x: x[0],
    )
    px, py = zip(*pareto_pts)
    ax.plot(px, py, linestyle="--", color="#DC2626", linewidth=2.0, zorder=3, label="Empirical Pareto Frontier")

    ax.set_xlabel("Deadline Violation Rate (%) — Lower is Better", fontweight="bold")
    ax.set_ylabel("Total Carbon Emissions (kg CO2) — Lower is Better", fontweight="bold")
    ax.set_title("Carbon vs. SLA Trade-Off Across Scheduling Models (Bubble Size = Throughput)", fontweight="bold", pad=12)
    ax.set_xlim(-3, 48)
    ax.set_ylim(28, 75)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_carbon_vs_sla_pareto.png"), dpi=300)
    plt.close()


def plot_radar_comparison():
    """Fig 5: Multi-Metric Normalized Radar Chart comparing all 6 strategies."""
    categories = [
        "Carbon\nEfficiency",
        "SLA\nCompliance",
        "Throughput",
        "Completion\nSpeed",
        "Low Sched.\nOverhead",
    ]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    max_c = max(r["total_carbon_kg"] for r in results)
    min_c = min(r["total_carbon_kg"] for r in results)
    max_v = max(r["violation_rate_pct"] for r in results)
    max_tp = max(r["throughput_jobs_per_hr"] for r in results)
    max_ct = max(r["avg_completion_time_hr"] for r in results)
    max_oh = max(r["avg_sched_overhead_ms"] for r in results) + 1e-6

    fig, ax = plt.subplots(figsize=(8.5, 8), subplot_kw=dict(polar=True))

    for i, r in enumerate(results):
        # Score in [0.15, 1.0] where 1.0 is best
        s_carbon = 1.0 - (r["total_carbon_kg"] - min_c) / (max_c - min_c + 1e-6) * 0.8
        s_sla = 1.0 - (r["violation_rate_pct"] / (max_v + 1e-6)) * 0.85
        s_tp = (r["throughput_jobs_per_hr"] / max_tp)
        s_speed = 1.0 - (r["avg_completion_time_hr"] / (max_ct + 1e-6)) * 0.85
        s_oh = 1.0 - (r["avg_sched_overhead_ms"] / max_oh) * 0.8

        vals = [s_carbon, s_sla, s_tp, s_speed, s_oh]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2.2, color=COLORS[i], label=r["strategy"])
        ax.fill(angles, vals, color=COLORS[i], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="#64748B")
    ax.set_title("Normalized Multi-Objective Performance Profile (1.0 = Best)", fontweight="bold", pad=22, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), frameon=True, facecolor="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_multi_metric_radar.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_improvement_heatmap():
    """Fig 6: Relative % Improvement vs. Carbon-Unaware Baseline Heatmap."""
    base = results[0]
    strats = [r["strategy"] for r in results[1:]]
    metrics = ["Carbon\nSaved (%)", "Violation\nReduction (%)", "Throughput\nGain (%)", "Speedup\n(Comp. Time %)"]

    matrix = []
    for r in results[1:]:
        c_imp = (base["total_carbon_kg"] - r["total_carbon_kg"]) / base["total_carbon_kg"] * 100.0
        v_imp = (base["violation_rate_pct"] - r["violation_rate_pct"]) / base["violation_rate_pct"] * 100.0
        tp_imp = (r["throughput_jobs_per_hr"] - base["throughput_jobs_per_hr"]) / base["throughput_jobs_per_hr"] * 100.0
        ct_imp = (base["avg_completion_time_hr"] - r["avg_completion_time_hr"]) / base["avg_completion_time_hr"] * 100.0
        matrix.append([c_imp, v_imp, tp_imp, ct_imp])

    data = np.array(matrix)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    im = ax.imshow(data, cmap="RdYlGn", vmin=-100, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(strats)))
    ax.set_xticklabels(metrics, fontweight="bold", fontsize=10)
    ax.set_yticklabels(strats, fontweight="bold", fontsize=10)

    for i in range(len(strats)):
        for j in range(len(metrics)):
            val = data[i, j]
            txt_color = "white" if abs(val) > 65 else "#0F172A"
            ax.text(j, i, f"{val:+.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("% Improvement Over Baseline (+ Better / - Worse)", fontweight="bold")
    ax.set_title("Relative Performance Gains vs. Carbon-Unaware Baseline (%)", fontweight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_baseline_improvement_heatmap.png"), dpi=300)
    plt.close()


def plot_lstm_mae():
    """Fig 7: Fixed PyTorch CarbonLSTM 24h Forecast Error (MAE) by Region."""
    regions = list(lstm_mae.keys())
    maes = [lstm_mae[r] for r in regions]
    region_labels = {
        "IN-SO": "South India\n(Coal + Solar)",
        "DK-DK1": "Denmark West\n(Wind)",
        "IS": "Iceland\n(Geothermal)",
        "DE": "Germany\n(Mixed)",
    }
    labels = [region_labels.get(r, r) for r in regions]
    reg_colors = ["#EA580C", "#0284C7", "#10B981", "#EAB308"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, maes, color=reg_colors, edgecolor="#1E293B", width=0.5)
    for bar, m in zip(bars, maes):
        ax.annotate(f"{m:.2f} gCO2/kWh", xy=(bar.get_x() + bar.get_width() / 2, m), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    ax.set_ylabel("24-Hour Forecast MAE (g CO2 / kWh)", fontweight="bold")
    ax.set_title("Fixed PyTorch CarbonLSTM 24h Forecasting Error by Grid Region", fontweight="bold", pad=12)
    ax.set_ylim(0, max(maes) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_lstm_regional_mae.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_pareto_tradeoff()
    plot_radar_comparison()
    plot_improvement_heatmap()
    plot_lstm_mae()
    print("Generated fig4, fig5, fig6, fig7 in docs/ml2_figures/")
