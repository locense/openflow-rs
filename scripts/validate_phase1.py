#!/usr/bin/env python3
"""Phase 1 quantitative validation for openflow-rs.

Drives the Rust example `phase1_validation` (release build), compares the
lid-driven cavity centreline profiles against Ghia, Ghia & Shin (1982),
checks the skewed / AR=8 / Poiseuille gates, writes
`validation/phase1.json` and representative figures under `figures/`.

Usage (from the repository root):
    .venv/bin/python scripts/validate_phase1.py

Reference data: Ghia, U., Ghia, K. N. & Shin, C. T. (1982), "High-Re
solutions for incompressible flow using the Navier-Stokes equations and a
multigrid method", J. Comput. Phys. 48, 387-411, Tables I-II.
Re=100/1000 values transcribed from the PetIBM data file
(examples/data/ghia_et_al_1982_lid_driven_cavity.dat) which reproduces
Tables I-II. Re=400 values agree digit-for-digit between two published
transcriptions of Tables I-II: gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
(u) and gist.github.com/Chaztikov/efbbd7cdbb28d4ad30fd2f7405a0d1a3 (v),
and github.com/Ehsan-Roohi/FlowMLLab references/ghia/published_samples.csv
(the latter states it cross-checked the original tables and the gists, so
the two are not fully independent; key extrema u_min=-0.32726,
v_min=-0.44993, v_max=0.30203, u(0.5)=-0.11477 are additionally confirmed
by independent secondary sources).
The Ghia Re=400 v-velocity entry at x=0.9063 is a known anomalous point
(inconsistent with its neighbours, flagged e.g. by Smith et al. 2024);
statistics are reported both including and excluding it, and the gate
uses the excluding-anomaly statistics with this disclosure.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Ghia stations and centreline values. Boundary stations (0 and 1) are
# prescribed by the boundary conditions and excluded from error statistics.
Y_STATIONS = [0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531,
              0.5, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0]
X_STATIONS = [0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344,
              0.5, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0]

GHIA_U = {
    100: [0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662,
          -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722,
          0.78871, 0.84123, 1.0],
    400: [0.0, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726,
          -0.17119, -0.11477, 0.02135, 0.16256, 0.29093, 0.55892, 0.61756,
          0.68439, 0.75837, 1.0],
    1000: [0.0, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805,
           -0.10648, -0.06080, 0.05702, 0.18719, 0.33304, 0.46604, 0.51117,
           0.57492, 0.65928, 1.0],
}
GHIA_V = {
    100: [0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527,
          0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864,
          -0.07391, -0.05906, 0.0],
    # Note: v(0.9063) = -0.23827 is the printed Ghia value and a known
    # isolated table anomaly (probable misprint; smooth profile ~-0.38).
    400: [0.0, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203, 0.30174,
          0.05186, -0.38598, -0.44993, -0.23827, -0.22847, -0.19254,
          -0.15663, -0.12146, 0.0],
    1000: [0.0, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075, 0.32235,
           0.02426, -0.31966, -0.42665, -0.51550, -0.39188, -0.33714,
           -0.27669, -0.21388, 0.0],
}


def error_stats(computed, reference, stations, exclude_station=None):
    diffs = []
    for c, r, s in zip(computed, reference, stations):
        if s == 0.0 or s == 1.0:
            continue
        if exclude_station is not None and abs(s - exclude_station) < 1e-12:
            continue
        diffs.append(c - r)
    max_abs = max(abs(d) for d in diffs)
    rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    return {"max_abs": max_abs, "rms": rms, "n_points": len(diffs)}


def main() -> int:
    env = dict(os.environ)
    env["PATH"] = str(Path.home() / ".cargo" / "bin") + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(
        ["cargo", "run", "--release", "-q", "-p", "cfd-cli",
         "--example", "phase1_validation"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("phase1_validation example failed", file=sys.stderr)
        return 1
    raw = json.loads(proc.stdout)

    gates = []
    comparison = {}
    for path in ("unstructured", "structured"):
        for re in (100, 400, 1000):
            case = raw["ghia"][f"{path}_re{re}"]
            cl = case["centreline"]
            stats_u = error_stats(cl["u_centreline"], GHIA_U[re], Y_STATIONS)
            stats_v = error_stats(cl["v_centreline"], GHIA_V[re], X_STATIONS)
            entry = {"u": stats_u, "v": stats_v}
            gate_v = stats_v
            if re == 400:
                stats_v_excl = error_stats(
                    cl["v_centreline"], GHIA_V[re], X_STATIONS,
                    exclude_station=0.9063)
                entry["v_excluding_anomalous_x0.9063"] = stats_v_excl
                gate_v = stats_v_excl
            comparison[f"{path}_re{re}"] = entry
            ok = (
                case["converged"]
                and case["final_residual"] < 1e-6
                and stats_u["max_abs"] <= 0.02 and stats_u["rms"] <= 0.01
                and gate_v["max_abs"] <= 0.02 and gate_v["rms"] <= 0.01
            )
            gates.append({
                "gate": f"ghia_{path}_re{re}",
                "passed": bool(ok),
                "criterion": "converged, residual<1e-6, max|du|,|dv|<=0.02 and "
                             "RMS<=0.01 vs Ghia (96x96, boundary stations excluded"
                             + (", Re=400 v excluding anomalous x=0.9063 point"
                                if re == 400 else "") + ")",
                "measured": {
                    "iterations": case["iterations"],
                    "final_residual": case["final_residual"],
                    "max_abs_u": stats_u["max_abs"], "rms_u": stats_u["rms"],
                    "max_abs_v": stats_v["max_abs"], "rms_v": stats_v["rms"],
                    **({"max_abs_v_excl_anomaly": gate_v["max_abs"],
                        "rms_v_excl_anomaly": gate_v["rms"]} if re == 400 else {}),
                },
            })

    skew = raw["skewed_cavity"]
    gates.append({
        "gate": "skewed_38.7deg_cavity",
        "passed": bool(skew["converged"] and skew["final_residual"] < 1e-6
                       and abs(skew["max_non_orthogonality_deg"] - 38.6598) < 0.1),
        "criterion": "38.7deg skewed cavity Re=100 converges to residual<1e-6",
        "measured": {k: skew[k] for k in
                     ("max_non_orthogonality_deg", "iterations", "final_residual",
                      "non_orthogonal_correctors_used")},
    })

    ar = raw["ar8_cavity"]
    ratio = (ar["jacobi_tol_0.01"]["pressure_inner_per_outer"]
             / ar["ic0_tol_0.05"]["pressure_inner_per_outer"])
    ar["inner_iteration_ratio_jacobi_over_ic0"] = ratio
    gates.append({
        "gate": "ar8_anisotropic_ic0_acceleration",
        "passed": bool(ar["ic0_tol_0.05"]["converged"]
                       and ar["jacobi_tol_0.01"]["converged"]
                       and ar["ic0_tol_0.05"]["final_residual"] < 1e-6
                       and ar["jacobi_tol_0.01"]["final_residual"] < 1e-6
                       and ratio >= 10.0),
        "criterion": "AR=8 cavity Re=100 both converge <1e-6; IC(0)+tol0.05 "
                     "inner iterations per outer >=10x fewer than Jacobi+tol0.01",
        "measured": {
            "ic0_inner_per_outer": ar["ic0_tol_0.05"]["pressure_inner_per_outer"],
            "jacobi_inner_per_outer": ar["jacobi_tol_0.01"]["pressure_inner_per_outer"],
            "ratio": ratio,
            "ic0_outer": ar["ic0_tol_0.05"]["outer_iterations"],
            "jacobi_outer": ar["jacobi_tol_0.01"]["outer_iterations"],
        },
    })

    pois = raw["poiseuille"]
    fx_err = abs(pois["fx_total"] - pois["fx_analytic_total"]) / pois["fx_analytic_total"]
    gates.append({
        "gate": "poiseuille_wall_force",
        "passed": bool(pois["converged"] and pois["fx_total"] > 0.0
                       and pois["fx_bottom"] > 0.0 and pois["fx_top"] > 0.0
                       and fx_err <= 0.02
                       and pois["mass_balance"]["relative_imbalance"] < 1e-6
                       and pois["backflow"]["backflow_faces"] == 0),
        "criterion": "Poiseuille Fx>0 on both walls, total within 2% of analytic "
                     "0.48, mass imbalance<1e-6, zero outlet backflow",
        "measured": {
            "fx_bottom": pois["fx_bottom"], "fx_top": pois["fx_top"],
            "fx_total": pois["fx_total"], "fx_analytic": pois["fx_analytic_total"],
            "fx_relative_error": fx_err,
            "mass_relative_imbalance": pois["mass_balance"]["relative_imbalance"],
            "backflow_faces": pois["backflow"]["backflow_faces"],
        },
    })

    summary = {
        "phase": 1,
        "date": "2026-12-15",
        "reference": {
            "ghia": "Ghia, Ghia & Shin (1982) J. Comput. Phys. 48, 387-411, "
                    "Tables I-II (centreline u/v). Re=100/1000 transcribed from "
                    "PetIBM examples/data/ghia_et_al_1982_lid_driven_cavity.dat; "
                    "Re=400 cross-checked against independent transcriptions "
                    "(see script header). Re=400 v at x=0.9063 is a known "
                    "anomalous Ghia point; statistics reported with and without it.",
            "poiseuille": "analytic parabolic profile u=6y(1-y), tau_w=6 mu U_mean/H, "
                          "Fx_total=2*tau_w*L=0.48 for mu=0.01, L=4, H=1",
        },
        "gates": gates,
        "all_gates_passed": all(g["passed"] for g in gates),
        "ghia_comparison": comparison,
        "raw": raw,
    }
    (ROOT / "validation").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    with open(ROOT / "validation" / "phase1.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_figures(raw)
    for g in gates:
        print(f"{'PASS' if g['passed'] else 'FAIL'}  {g['gate']}: {g['measured']}")
    print("ALL GATES PASSED" if summary["all_gates_passed"] else "SOME GATES FAILED")
    return 0 if summary["all_gates_passed"] else 1


def make_figures(raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Ghia centreline profiles, both paths.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for re, color in [(100, "tab:blue"), (400, "tab:orange"), (1000, "tab:red")]:
        un = raw["ghia"][f"unstructured_re{re}"]["centreline"]
        st = raw["ghia"][f"structured_re{re}"]["centreline"]
        axes[0].plot(un["u_profile"], un["u_profile_y"], color=color,
                     label=f"unstructured Re={re}")
        axes[0].plot(st["u_profile"], st["u_profile_y"], color=color,
                     linestyle="--", linewidth=1.0,
                     label=f"structured Re={re}")
        axes[0].plot(GHIA_U[re], Y_STATIONS, "o", color=color, markersize=4,
                     markerfacecolor="none", label=f"Ghia Re={re}")
        axes[1].plot(un["v_profile_x"], un["v_profile"], color=color,
                     label=f"unstructured Re={re}")
        axes[1].plot(st["v_profile_x"], st["v_profile"], color=color,
                     linestyle="--", linewidth=1.0)
        axes[1].plot(X_STATIONS, GHIA_V[re], "o", color=color, markersize=4,
                     markerfacecolor="none")
    axes[0].set_xlabel("u / U_lid")
    axes[0].set_ylabel("y / L")
    axes[0].set_title("u along vertical centreline x=0.5 (96x96)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    # Mark the known anomalous Ghia Re=400 point v(0.9063) = -0.23827.
    axes[1].plot([0.9063], [-0.23827], "x", color="tab:orange", markersize=10,
                 markeredgewidth=2)
    axes[1].annotate("Ghia Re=400 anomalous\npoint x=0.9063",
                     xy=(0.9063, -0.23827), xytext=(0.55, -0.18),
                     fontsize=7,
                     arrowprops={"arrowstyle": "->", "color": "tab:orange"})
    axes[1].set_xlabel("x / L")
    axes[1].set_ylabel("v / U_lid")
    axes[1].set_title("v along horizontal centreline y=0.5 (96x96)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase1_ghia_centreline.png", dpi=150)
    plt.close(fig)

    # Residual histories + AR=8 inner iterations + Poiseuille profile.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    series = [
        ("Ghia unstructured Re=1000",
         raw["ghia"]["unstructured_re1000"]["residual_history"]),
        ("skewed 38.7deg Re=100", raw["skewed_cavity"]["residual_history"]),
        ("AR=8 IC(0)/0.05", raw["ar8_cavity"]["ic0_tol_0.05"]["residual_history"]),
        ("AR=8 Jacobi/0.01", raw["ar8_cavity"]["jacobi_tol_0.01"]["residual_history"]),
        ("Poiseuille", raw["poiseuille"]["residual_history"]),
    ]
    for label, hist in series:
        axes[0].semilogy(hist["iteration"], hist["overall"], label=label)
    axes[0].axhline(1e-6, color="k", linestyle=":", linewidth=1)
    axes[0].set_xlabel("outer iteration")
    axes[0].set_ylabel("normalised residual")
    axes[0].set_title("Residual histories")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)

    labels = ["IC(0)\ntol=0.05", "Jacobi\ntol=0.01"]
    values = [raw["ar8_cavity"]["ic0_tol_0.05"]["pressure_inner_per_outer"],
              raw["ar8_cavity"]["jacobi_tol_0.01"]["pressure_inner_per_outer"]]
    axes[1].bar(labels, values, color=["tab:green", "tab:gray"])
    for i, val in enumerate(values):
        axes[1].text(i, val, f"{val:.1f}", ha="center", va="bottom")
    axes[1].set_ylabel("pressure PCG iterations / outer iteration")
    axes[1].set_title("AR=8 anisotropic cavity: inner iterations")
    axes[1].grid(alpha=0.3, axis="y")

    prof = raw["poiseuille"]["outlet_profile"]
    axes[2].plot([p["u"] for p in prof], [p["y"] for p in prof], "o-",
                 label="computed (outlet column)")
    axes[2].plot([p["u_exact"] for p in prof], [p["y"] for p in prof], "--",
                 label="analytic 6y(1-y)")
    axes[2].set_xlabel("u")
    axes[2].set_ylabel("y")
    axes[2].set_title("Poiseuille outlet profile")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase1_cases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
