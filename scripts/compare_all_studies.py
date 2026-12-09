"""Compare all FJSP studies simultaneously using a global reference front for IGD+ and pairwise C(A,B)."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vendor"))

from moead_framework.tool.fjsp_experiments import (  # noqa: E402
    igd_plus,
    set_coverage,
)
from comparison_metrics import pooled_pareto_front, reference_pareto_front, sample_std  # noqa: E402
from study_io import RUN_NAME, read_case  # noqa: E402


def _load_compact_study(study_dir):
    """Verify checksums while keeping only seed, objective_vectors, and final_hv in RAM."""
    study_dir = Path(study_dir).resolve()
    manifest_path = study_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {study_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bounds = manifest["bounds"]
    runs_dir = study_dir / "runs"
    if not runs_dir.is_dir():
        raise ValueError(f"Missing runs/ directory in {study_dir}")

    cases_by_instance = defaultdict(list)
    for path in sorted(runs_dir.glob("*.json")):
        match = RUN_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected run filename: {path.name}")
        identifier, seed = match.group(1), int(match.group(2))
        case = read_case(path, identifier, seed)
        cases_by_instance[identifier].append({
            "seed": case["seed"],
            "objective_vectors": case["objective_vectors"],
            "final_hv": case["final_hv"] if "final_hv" in case else case["run"]["hv"],
        })
    for cases in cases_by_instance.values():
        cases.sort(key=lambda c: c["seed"])
    return dict(cases_by_instance), bounds, manifest


def discover_studies(results_dir, study_names=None):
    """Find valid study directories (having manifest.json and runs/) excluding helper folders."""
    results_dir = Path(results_dir).resolve()
    target_names = set(study_names) if study_names else None
    studies = {}
    for path in sorted(results_dir.iterdir()):
        if not path.is_dir() or path.name.startswith("_"):
            continue
        if target_names is not None and path.name not in target_names:
            continue
        if (path / "manifest.json").is_file() and (path / "runs").is_dir():
            studies[path.name] = _load_compact_study(path)
    if target_names is not None:
        missing = [s for s in study_names if s not in studies]
        if missing:
            raise ValueError(f"Unknown studies: {missing}")
        return {s: studies[s] for s in study_names}
    if len(studies) < 2:
        raise ValueError(f"Need at least 2 valid study directories in {results_dir}")
    return studies


def _write_csv(path, rows, fieldnames=None):
    fields = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rank_values(values_by_study, higher_is_better=False):
    """Assign 1-based competition ranks across studies for one instance."""
    ordered = sorted(values_by_study.items(), key=lambda kv: kv[1], reverse=higher_is_better)
    ranks = {}
    for idx, (name, val) in enumerate(ordered, start=1):
        if idx > 1 and abs(val - ordered[idx - 2][1]) <= 1e-12:
            ranks[name] = ranks[ordered[idx - 2][0]]
        else:
            ranks[name] = idx
    return ranks


def compare_all(results_dir, output_dir, study_names=None, make_plot=True):
    """Compute global-front IGD+, final HV, and pairwise C(A,B) matrix across all studies."""
    studies = discover_studies(results_dir, study_names=study_names)

    names = list(studies)
    first_cases, ref_bounds, _ = studies[names[0]]
    instances = sorted(first_cases)

    # Kiểm tra các study dùng chung tập instance và bounds.
    for name in names[1:]:
        cases_map, bounds_map, _ = studies[name]
        if set(cases_map) != set(instances):
            raise ValueError(f"Instance set mismatch in study {name}")
        for inst in instances:
            if bounds_map.get(inst) != ref_bounds.get(inst):
                raise ValueError(f"Bounds mismatch for {inst} in study {name}")

    per_seed_rows = []
    igd_inst_rows = []
    igd_means_by_study = {name: [] for name in names}
    hv_means_by_study = {name: [] for name in names}
    igd_ranks_by_study = {name: [] for name in names}
    hv_ranks_by_study = {name: [] for name in names}
    wins_igd = {name: 0 for name in names}
    wins_hv = {name: 0 for name in names}
    cov_sum = {(a, b): 0.0 for a in names for b in names}

    for inst in instances:
        # Tạo mặt Pareto tham chiếu chung từ nghiệm của tất cả các kết hợp.
        global_ref = reference_pareto_front(*(
            studies[name][0][inst] for name in names
        ))
        bounds = ref_bounds[inst]

        inst_igd_row = {"instance": inst, "ref_front_size": len(global_ref)}
        inst_igd_mean_map = {}
        inst_hv_mean_map = {}
        pooled_by_study = {}

        for name in names:
            cases = studies[name][0][inst]
            igd_vals = [igd_plus(c["objective_vectors"], global_ref, bounds) for c in cases]
            hv_vals = [c["final_hv"] if "final_hv" in c else c["run"]["hv"] for c in cases]
            igd_m = mean(igd_vals)
            igd_s = sample_std(igd_vals)
            hv_m = mean(hv_vals)

            inst_igd_mean_map[name] = igd_m
            inst_hv_mean_map[name] = hv_m
            igd_means_by_study[name].append(igd_m)
            hv_means_by_study[name].append(hv_m)
            inst_igd_row[f"{name}_mean"] = igd_m
            inst_igd_row[f"{name}_std"] = igd_s

            pooled_by_study[name] = pooled_pareto_front(cases)
            for c, val in zip(cases, igd_vals):
                per_seed_rows.append({
                    "instance": inst,
                    "study": name,
                    "seed": c["seed"],
                    "igd_plus": val,
                })

        igd_inst_rows.append(inst_igd_row)

        ranks_igd = _rank_values(inst_igd_mean_map, higher_is_better=False)
        ranks_hv = _rank_values(inst_hv_mean_map, higher_is_better=True)
        for name in names:
            igd_ranks_by_study[name].append(ranks_igd[name])
            hv_ranks_by_study[name].append(ranks_hv[name])
            if ranks_igd[name] == 1:
                wins_igd[name] += 1
            if ranks_hv[name] == 1:
                wins_hv[name] += 1

        for a in names:
            for b in names:
                if a != b:
                    cov_sum[(a, b)] += set_coverage(pooled_by_study[a], pooled_by_study[b])

    num_inst = len(instances)
    cov_matrix_rows = []
    avg_cov_out = {}
    avg_cov_in = {}
    for a in names:
        row = {"study": a}
        out_vals = []
        in_vals = []
        for b in names:
            if a == b:
                row[b] = "-"
            else:
                val = cov_sum[(a, b)] / num_inst
                row[b] = round(val, 6)
                out_vals.append(val)
                in_vals.append(cov_sum[(b, a)] / num_inst)
        avg_cov_out[a] = mean(out_vals)
        avg_cov_in[a] = mean(in_vals)
        cov_matrix_rows.append(row)

    overall_rows = []
    for name in names:
        overall_rows.append({
            "study": name,
            "instances": num_inst,
            "igd_plus_mean": mean(igd_means_by_study[name]),
            "igd_plus_std_across_inst": sample_std(igd_means_by_study[name]),
            "avg_rank_igd": mean(igd_ranks_by_study[name]),
            "wins_igd": wins_igd[name],
            "final_hv_mean": mean(hv_means_by_study[name]),
            "final_hv_std_across_inst": sample_std(hv_means_by_study[name]),
            "avg_rank_hv": mean(hv_ranks_by_study[name]),
            "wins_hv": wins_hv[name],
            "mean_c_out": avg_cov_out[name],
            "mean_c_in": avg_cov_in[name],
        })
    overall_rows.sort(key=lambda r: (r["igd_plus_mean"], -r["final_hv_mean"]))
    for rank, row in enumerate(overall_rows, start=1):
        row["rank_by_igd"] = rank

    ordered_overall_fields = [
        "rank_by_igd", "study", "instances",
        "igd_plus_mean", "igd_plus_std_across_inst", "avg_rank_igd", "wins_igd",
        "final_hv_mean", "final_hv_std_across_inst", "avg_rank_hv", "wins_hv",
        "mean_c_out", "mean_c_in",
    ]

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "overall_ranking.csv", overall_rows, fieldnames=ordered_overall_fields)
    _write_csv(output_dir / "igd_plus_by_instance.csv", igd_inst_rows)
    _write_csv(output_dir / "coverage_matrix.csv", cov_matrix_rows, fieldnames=["study"] + names)
    _write_csv(output_dir / "per_seed_igd_plus.csv", per_seed_rows)

    short_labels = {name: f"M{i+1}" for i, name in enumerate(names)}
    md = [
        f"# So sánh tổng thể {len(names)} kết hợp trên {num_inst} bài toán",
        "",
        "IGD+ tính theo mặt Pareto tham chiếu chung (càng nhỏ càng tốt). "
        "`mean_c_out` là tỉ lệ trung bình các nghiệm của phương pháp khác bị phương pháp này chi phối yếu (càng cao càng tốt).",
        "",
        "## 1. Bảng xếp hạng tổng thể (sắp theo IGD+ trung bình)",
        "",
        "| Hạng | Kết hợp | IGD+ mean | Rank TB (IGD+) | Thắng (IGD+) | Final HV mean | Rank TB (HV) | Thắng (HV) | C_out TB | C_in TB |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in overall_rows:
        md.append(
            f"| {r['rank_by_igd']} | {r['study']} | {r['igd_plus_mean']:.6f} | "
            f"{r['avg_rank_igd']:.2f} | {r['wins_igd']} | {r['final_hv_mean']:.6f} | "
            f"{r['avg_rank_hv']:.2f} | {r['wins_hv']} | {r['mean_c_out']:.4f} | {r['mean_c_in']:.4f} |"
        )

    md += [
        "",
        "## 2. Ma trận độ bao phủ trung bình C(A, B) qua 84 bài toán",
        "",
        "Hàng là A, cột là B. Ký hiệu viết tắt:",
        "",
    ]
    for name in names:
        md.append(f"- **{short_labels[name]}**: `{name}`")
    md.append("")
    header = "| A \\ B | " + " | ".join(short_labels[b] for b in names) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in names) + " |"
    md.extend([header, sep])
    for row in cov_matrix_rows:
        a = row["study"]
        cells = [short_labels[a]] + [
            "-" if a == b else f"{row[b]:.3f}" for b in names
        ]
        md.append("| " + " | ".join(cells) + " |")

    (output_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if make_plot:
        plot_comparison_charts(output_dir)
    print(f"Wrote multi-study comparison ({len(names)} studies x {num_inst} instances) to {output_dir}", flush=True)
    return overall_rows


def _study_group_color(name):
    """Assign consistent group colors by algorithm family."""
    if name.startswith("dqce_micro_") and ("qlearning" in name or "hybrid" in name):
        return "#1b7837"
    if name.startswith("micro_"):
        return "#2166ac"
    if name.startswith("dqce_") and ("qlearning" in name or "hybrid" in name):
        return "#e08214"
    return "#b2182b"


def _add_abbreviation_footer(fig):
    """Add an abbreviation legend box at the bottom of a comparison figure."""
    note = (
        "Chú thích:  baseline = MOEA/D-FJSP gốc  |  "
        "dqce = Deep Q-learning Co-evolution (tìm kiếm cục bộ DQN + quần thể ký sinh)  |  "
        "micro_gwo = Quần thể vi mô (4 cá thể/nhóm) + Grey Wolf\n"
        "micro_random = Quần thể vi mô + chọn cha mẹ ngẫu nhiên  |  "
        "qlearning = Khởi tạo Q-learning  |  "
        "hybrid_q_random = Khởi tạo kết hợp (80% Q-learning + 20% ngẫu nhiên)"
    )
    fig.text(
        0.5, 0.015, note, ha="center", va="bottom", fontsize=8.3, color="#222222",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f8fa", "edgecolor": "#cccccc"},
    )


def plot_comparison_charts(output_dir):
    """Render summary PNG charts from CSV outputs in output_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np

    output_dir = Path(output_dir).resolve()
    overall = list(csv.DictReader((output_dir / "overall_ranking.csv").open(encoding="utf-8")))
    cov_rows = list(csv.DictReader((output_dir / "coverage_matrix.csv").open(encoding="utf-8")))
    inst_rows = list(csv.DictReader((output_dir / "igd_plus_by_instance.csv").open(encoding="utf-8")))

    studies_ranked = [r["study"] for r in overall]
    n = len(studies_ranked)
    y_pos = np.arange(n)
    has_combos = any(s.startswith("dqce_micro_") for s in studies_ranked)
    if has_combos:
        colors = [_study_group_color(s) for s in studies_ranked]
        legend_handles = [
            Patch(facecolor="#1b7837", label="DQCE + Micro + Q-init/Hybrid"),
            Patch(facecolor="#2166ac", label="Micro + Q-init/Hybrid (no DQCE)"),
            Patch(facecolor="#e08214", label="DQCE + Q-init/Hybrid (no Micro)"),
            Patch(facecolor="#b2182b", label="DQCE + Micro (no Q-init) / Baseline"),
        ]
    else:
        single_colors = {
            "qlearning": "#1b7837",
            "hybrid_q_random": "#1b7837",
            "dqce": "#e08214",
            "micro_gwo": "#2166ac",
            "micro_random": "#2166ac",
            "baseline": "#b2182b",
        }
        colors = [single_colors.get(s, "#666666") for s in studies_ranked]
        legend_handles = [
            Patch(facecolor="#1b7837", label="Khởi tạo Q-learning / Hybrid"),
            Patch(facecolor="#e08214", label="Tìm kiếm cục bộ DQCE"),
            Patch(facecolor="#2166ac", label="Quần thể vi mô (Micro)"),
            Patch(facecolor="#b2182b", label="Baseline (MOEA/D gốc)"),
        ]

    # 1. Ranking overview: Final HV mean only
    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    hv_vals = [float(r["final_hv_mean"]) for r in overall]

    ax.barh(y_pos, hv_vals, color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"#{r['rank_by_igd']}  {r['study']}" for r in overall], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Final HV mean (lớn hơn là tốt hơn)")
    ax.set_title("Normalized HV trung bình qua 84 bài toán")
    ax.set_xlim(min(hv_vals) - 0.01, max(hv_vals) + 0.012)
    ax.grid(axis="x", alpha=0.25)
    for idx, val in enumerate(hv_vals):
        ax.text(val + 0.0008, idx, f"{val:.6f}", va="center", fontsize=8.5)

    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Xếp hạng tổng thể {n} kết hợp trên 84 bài toán FJSP", y=0.985, fontsize=12, fontweight="bold")
    _add_abbreviation_footer(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.89))
    fig.savefig(output_dir / "ranking_overview.png", dpi=160)
    plt.close(fig)

    # 2. Coverage C(A, B) heatmap (strongest on top, anti-diagonal /)
    cov_map = {r["study"]: r for r in cov_rows}
    studies_x = list(reversed(studies_ranked))
    mat = np.zeros((n, n), dtype=float)
    for i, a in enumerate(studies_ranked):
        for j, b in enumerate(studies_x):
            mat[i, j] = np.nan if a == b else float(cov_map[a][b])

    fig, ax = plt.subplots(figsize=(12.2, 10.6))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#eeeeee")
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(studies_x, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(studies_ranked, fontsize=8.5)
    ax.set_xlabel("B (bị chi phối)")
    ax.set_ylabel("A (chi phối)")
    ax.set_title("Ma trận độ bao phủ trung bình C(A, B) qua 84 bài toán (sắp theo hạng)", pad=12, fontweight="bold")
    for i, a in enumerate(studies_ranked):
        for j, b in enumerate(studies_x):
            if a == b:
                ax.text(j, i, "-", ha="center", va="center", color="#666666", fontsize=8.5)
            else:
                val = mat[i, j]
                txt_color = "white" if val >= 0.55 else "#111111"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="C(A, B)")
    _add_abbreviation_footer(fig)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(output_dir / "coverage_heatmap.png", dpi=160)
    plt.close(fig)

    # 3. IGD+ boxplot across 84 instances
    data_per_study = [[float(row[f"{s}_mean"]) for row in inst_rows] for s in studies_ranked]
    fig, ax = plt.subplots(figsize=(12.2, 7.4))
    bp = ax.boxplot(data_per_study, orientation="horizontal", patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 4, "alpha": 0.45})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    for median in bp["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.5)
    ax.set_yticks(np.arange(1, n + 1))
    ax.set_yticklabels([f"#{r['rank_by_igd']}  {r['study']}" for r in overall], fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("IGD+ theo từng bài toán (thang log, nhỏ hơn là tốt hơn)")
    ax.grid(axis="x", which="both", alpha=0.25)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Phân bố IGD+ của {n} kết hợp trên 84 bài toán", y=0.985, fontsize=12, fontweight="bold")
    _add_abbreviation_footer(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 0.90))
    fig.savefig(output_dir / "igd_boxplot.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--studies", nargs="+", default=None, help="Optional subset of study folder names")
    parser.add_argument("--output", type=Path, default=ROOT / "results/comparison_all")
    parser.add_argument("--plot-only", action="store_true", help="Only render PNG charts from existing CSVs")
    parser.add_argument("--no-plot", action="store_true", help="Skip rendering PNG charts")
    args = parser.parse_args()
    if args.plot_only:
        plot_comparison_charts(args.output)
        print(f"Rendered comparison charts in {Path(args.output).resolve()}", flush=True)
    else:
        compare_all(args.results_dir, args.output, study_names=args.studies, make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
