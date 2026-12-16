#!/usr/bin/env python3
"""Phase 7 validation: rayon parallelism, aggregation AMG, adaptive dt.

Sections:
1. Performance matrix (steady SIMPLE fixed outer iterations, release):
   cavity128 (16,384 cells), cylinder25k (24,768 Tri3), cylinder50k
   (81,648 Tri3) x {ic0, amg} x threads {1, 2, 4}, median of 3 reps.
   Baseline = ic0 + 1 thread in the current code, which reproduces
   the v0.7.1 algorithm (same SIMPLE, IC(0) refactorised every
   pressure solve, serial operators); the only serial-path changes
   are summation-order-identical operator fusions. Also a
   to-convergence cavity128 comparison (tol 1e-6).
2. Variable-step BDF2 startup Couette order (prescribed dt sequence).
3. Adaptive-dt cylinder Re=100 (target CFL control, dt/CFL history).
4. Optional Phase 4 Karman regression statistics from an existing
   run directory (--karman-dir cases/phase7_karman), window t in
   [120, 150], same definitions as scripts/validate_phase4.py.

Writes validation/phase7.json and figures/phase7_speedup.png.
Usage: .venv/bin/python scripts/validate_phase7.py [--only bench|couette|adaptive]
       [--karman-dir DIR] [--reps 3]
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"


def run_json(cmd):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {cmd}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def build_examples():
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    subprocess.run(
        ["cargo", "build", "--release", "-q", "-p", "cfd-cli",
         "--example", "phase7_bench", "--example", "phase7_validation"],
        cwd=ROOT, env=env, check=True,
    )
    return (ROOT / "target/release/examples/phase7_bench",
            ROOT / "target/release/examples/phase7_validation")


def bench_section(bench: Path, reps: int):
    print("[bench] steady throughput matrix (fixed outer iterations)")
    cases = [("cavity128", 200), ("cylinder25k", 100), ("cylinder50k", 50)]
    configs = [("ic0", 1), ("ic0", 2), ("ic0", 4),
               ("amg", 1), ("amg", 2), ("amg", 4), ("auto", 0)]
    matrix = {}
    for case, max_iter in cases:
        matrix[case] = {}
        for precond, threads in configs:
            runs = []
            for _ in range(reps):
                runs.append(run_json([str(bench), case, precond, str(threads),
                                      str(max_iter), "1e-12"]))
            median = statistics.median(r["seconds"] for r in runs)
            best = min(runs, key=lambda r: r["seconds"])
            entry = dict(best)
            entry["seconds_median"] = median
            entry["seconds_all"] = [r["seconds"] for r in runs]
            matrix[case][f"{precond}-{threads}t"] = entry
            print(f"  {case} {precond} {threads}t: median {median:.3f}s "
                  f"p_inner={best['pressure_inner_iterations']} "
                  f"rss={best['peak_rss_mb']:.0f}MB")
        baseline = matrix[case]["ic0-1t"]["seconds_median"]
        for key, entry in matrix[case].items():
            entry["speedup_vs_ic0_1t"] = baseline / entry["seconds_median"]
    print("[bench] cavity128 to convergence (tol 1e-6)")
    converged = {}
    for precond, threads in [("ic0", 1), ("amg", 2), ("auto", 0)]:
        run = run_json([str(bench), "cavity128", precond, str(threads),
                        "5000", "1e-6"])
        converged[f"{precond}-{threads}t"] = run
        print(f"  {precond} {threads}t: {run['seconds']:.3f}s "
              f"outer={run['iterations']} converged={run['converged']}")
    base = converged["ic0-1t"]["seconds"]
    for entry in converged.values():
        entry["speedup_vs_ic0_1t"] = base / entry["seconds"]
    return {"matrix": matrix, "cavity128_to_convergence": converged,
            "reps": reps,
            "baseline_note": "ic0 + 1 thread in current code reproduces the "
                             "v0.7.1 algorithm (serial operators, IC(0) "
                             "refactorised every pressure solve); fixed outer "
                             "iterations, identical case/tolerance per row"}


def couette_section(example: Path):
    print("[couette] variable-step BDF2 order")
    data = run_json([str(example), "couette-var"])
    runs = data["runs"]
    x = np.log([r["mean_dt"] for r in runs])
    y = np.log([r["l2_error"] for r in runs])
    order = float(np.polyfit(x, y, 1)[0])
    data["fitted_order_vs_mean_dt"] = order
    for r in runs:
        print(f"  base_dt={r['base_dt']} steps={r['steps']} "
              f"dt=[{r['dt_min']:.4f},{r['dt_max']:.4f}] l2={r['l2_error']:.4e}")
    print(f"  fitted order = {order:.3f}")
    return data


def adaptive_section(example: Path):
    print("[adaptive] cylinder Re=100 target CFL=8, t in [0,10]")
    mesh = ROOT / "validation/phase4/cylinder_full.msh"
    data = run_json([str(example), "adaptive-cylinder", "--mesh", str(mesh),
                     "--end", "10", "--target-cfl", "8"])
    print(f"  steps={data['steps']} dt=[{data['dt_min']:.4f},{data['dt_max']:.4f}] "
          f"cfl_mean={data['cfl_mean_after_step20']:.2f} "
          f"cfl_max={data['cfl_max']:.2f} elapsed={data['elapsed_seconds']:.1f}s")
    return data


def karman_section(karman_dir: Path):
    print(f"[karman] Phase 4 regression statistics from {karman_dir}")
    summary = json.loads((karman_dir / "stdout.json").read_text())
    history = json.loads((karman_dir / "force_history.json").read_text())
    samples = history["samples"]
    t = np.array([s["time"] for s in samples])
    cd = np.array([s["cd"] for s in samples])
    cl = np.array([s["cl"] for s in samples])
    mask = (t >= 120.0) & (t <= 150.0)
    tw, cdw, clw = t[mask], cd[mask], cl[mask]
    crossings = []
    for i in range(len(tw) - 1):
        if clw[i] < 0.0 <= clw[i + 1]:
            frac = -clw[i] / (clw[i + 1] - clw[i])
            crossings.append(tw[i] + frac * (tw[i + 1] - tw[i]))
    periods = np.diff(crossings)
    stats = {
        "window": [120.0, 150.0],
        "samples_in_window": int(mask.sum()),
        "cd_mean": float(cdw.mean()),
        "cl_amplitude_half_range": float((clw.max() - clw.min()) / 2.0),
        "strouhal_zero_crossing": float(1.0 / np.mean(periods)),
        "periods_counted": int(len(periods)),
    }
    print(f"  St={stats['strouhal_zero_crossing']:.4f} Cd={stats['cd_mean']:.4f} "
          f"Cl_amp={stats['cl_amplitude_half_range']:.4f} "
          f"elapsed={summary['elapsed_seconds']:.1f}s")
    return {"summary": summary, "statistics": stats,
            "phase4_reference": {"strouhal": 0.1648, "cd_mean": 1.3551,
                                 "cl_amplitude": 0.3301,
                                 "elapsed_seconds_approx": 1650}}


def figure(matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = list(matrix.keys())
    configs = ["ic0-2t", "ic0-4t", "amg-1t", "amg-2t", "amg-4t", "auto-0t"]
    labels = ["IC0 2t", "IC0 4t", "AMG 1t", "AMG 2t", "AMG 4t", "auto"]
    x = np.arange(len(cases))
    width = 0.13
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (cfg, label) in enumerate(zip(configs, labels)):
        values = [matrix[c][cfg]["speedup_vs_ic0_1t"] for c in cases]
        bars = ax.bar(x + (i - 2.5) * width, values, width, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(1.0, color="k", linewidth=0.8)
    ax.axhline(2.5, color="r", linestyle="--", linewidth=0.8)
    ax.text(len(cases) - 0.5, 2.53, "2.5x target", color="r", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({matrix[c]['ic0-1t']['cells']:,} cells)"
                        for c in cases])
    ax.set_ylabel("speedup vs IC(0) single-thread (median of reps)")
    ax.set_title("Phase 7 steady SIMPLE speedup: AMG + rayon")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "phase7_speedup.png"
    fig.savefig(out, dpi=150)
    print(f"  figure: {out}")
    return str(out.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["bench", "couette", "adaptive"])
    parser.add_argument("--karman-dir", type=Path)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    bench, example = build_examples()
    results = {"phase": 7, "version": "0.8.0",
               "machine": {"cpus": os.cpu_count()}}
    if args.only in (None, "bench"):
        results["performance"] = bench_section(bench, args.reps)
        results["figure"] = figure(results["performance"]["matrix"])
    if args.only in (None, "couette"):
        results["couette_variable_bdf2"] = couette_section(example)
    if args.only in (None, "adaptive"):
        results["adaptive_cylinder"] = adaptive_section(example)
    if args.karman_dir:
        results["karman_regression"] = karman_section(args.karman_dir)

    # Gates (honest pass/fail, printed and stored).
    gates = {}
    if "performance" in results:
        large = results["performance"]["matrix"]["cylinder50k"]
        best = max(e["speedup_vs_ic0_1t"] for e in large.values())
        gates["large_mesh_speedup_ge_2p5"] = {"value": best, "pass": best >= 2.5}
    if "couette_variable_bdf2" in results:
        order = results["couette_variable_bdf2"]["fitted_order_vs_mean_dt"]
        gates["couette_order_approx_2"] = {"value": order,
                                           "pass": 1.8 <= order <= 2.2}
    if "adaptive_cylinder" in results:
        data = results["adaptive_cylinder"]
        gates["adaptive_end_time_exact"] = {
            "value": data["end_time"], "pass": abs(data["end_time"] - 10.0) < 1e-9}
        gates["adaptive_cfl_controlled"] = {
            "value": data["cfl_mean_after_step20"],
            "pass": 0.5 * 8.0 <= data["cfl_mean_after_step20"] <= 1.5 * 8.0}
    if "karman_regression" in results:
        stats = results["karman_regression"]["statistics"]
        gates["karman_st_gate"] = {"value": stats["strouhal_zero_crossing"],
                                   "pass": 0.162 <= stats["strouhal_zero_crossing"] <= 0.175}
        gates["karman_cd_gate"] = {"value": stats["cd_mean"],
                                   "pass": 1.32 <= stats["cd_mean"] <= 1.45}
        gates["karman_cl_gate"] = {"value": stats["cl_amplitude_half_range"],
                                   "pass": 0.30 <= stats["cl_amplitude_half_range"] <= 0.38}
    results["gates"] = gates
    for name, gate in gates.items():
        print(f"  gate {name}: {gate['value']} -> {'PASS' if gate['pass'] else 'FAIL'}")

    out = ROOT / "validation/phase7.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
