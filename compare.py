"""
compare.py - report figure: avoidance only AT the time steps (Richards 2002) versus
inter-sample avoidance (Richards & Turnbull 2015 + the path-bending margin).

Every case in CASES is solved twice:
    step   intersample off, obstacles grown by the case's heuristic margin (the old way)
    inter  intersample on, no heuristic margin
Each solution is then checked on its TRUE path (the exact dynamics, CHECK_SUBSTEPS points
per time step) against the REAL boxes, i.e. without any margin:
    obstacle penetration     how deep a vehicle gets inside an obstacle
    safety-box penetration   how deep a vehicle gets inside another vehicle's +-r box
    plume penetration        how deep a vehicle gets inside a firing plume
"Penetration" = distance from the point to the nearest face of the box, 0 if never inside.

The results are cached in results/intersample_comparison.json, so the figure can be
redrawn without solving again (the plume cases take a few minutes each).

Usage (run from the repo root):
    python compare.py                       # cached results if they exist, else solve
    python compare.py --resolve             # solve every case again
    python compare.py --save results/fig.png --no-show
Note: the cases use the vehicles in config.yaml / config_3d.yaml, so if those change,
run with --resolve.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src import config, dynamics, model, plotting
from src.model import plume_box


# ---- Files ------------------------------------------------------------------
CONFIG_2D = config.PATH                                   # config.yaml in the repo root
CONFIG_3D = config.PATH.parent / "config_3d.yaml"
RESULTS_PATH = config.PATH.parent / "results" / "intersample_comparison.json"
FIGURE_PATH = "results/intersample_comparison.pdf"       # vector, for LaTeX

# ---- Cases ------------------------------------------------------------------
# A 0.1 m thin wall across the 2-D no_obstacle path (start x = 0, goal x = 10):
# with avoidance only at the steps, the vehicle jumps straight through it.
THIN_WALL = [{"lower": [4.95, -3.0], "upper": [5.05, 3.0]}]

# label: shown in the figure; step_margin: heuristic obstacle margin of the "step" method
CASES = [
    {"label": "2-D thin wall\n1 vehicle", "config": CONFIG_2D, "scenario": "no_obstacle",
     "multi_vehicle": False, "plumes": False, "step_margin": 0.0, "obstacles": THIN_WALL},
    {"label": "2-D no obstacle\n3 vehicles", "config": CONFIG_2D, "scenario": "no_obstacle",
     "multi_vehicle": True, "plumes": False, "step_margin": 0.1},
    {"label": "2-D no obstacle\n3 vehicles + plumes", "config": CONFIG_2D, "scenario": "no_obstacle",
     "multi_vehicle": True, "plumes": True, "step_margin": 0.1},
    {"label": "2-D multi-obstacle\n3 vehicles + plumes", "config": CONFIG_2D, "scenario": "multi_obstacle",
     "multi_vehicle": True, "plumes": True, "step_margin": 0.1},
    {"label": "3-D one obstacle\n1 vehicle", "config": CONFIG_3D, "scenario": "one_obstacle",
     "multi_vehicle": False, "plumes": False, "step_margin": 0.15},
    {"label": "3-D gate slalom\n1 vehicle", "config": CONFIG_3D, "scenario": "multi_obstacle",
     "multi_vehicle": False, "plumes": False, "step_margin": 0.15},
]

METHODS = ["step", "inter"]

# ---- Checking the true path -------------------------------------------------
CHECK_SUBSTEPS = 50          # points per time step on the true path
FIRING_THRESHOLD = 1e-4      # a thruster counts as firing above this fraction of u_max

# ---- Figure style (colours checked for colour-blind separation) ---------------
METHOD_COLORS = {"step": "#257de0", "inter": "#f47230"}
METHOD_NAMES = {"step": "Avoidance at the time steps only (heuristic margin)",
                "inter": "Inter-sample avoidance (no heuristic margin)"}
TEXT_COLOR = "#191919"
QUIET_TEXT = "#666666"
GRID_COLOR = "#e4e3dd"
BAR_HEIGHT = 0.36


# =============================================================================
# Solving and checking
# =============================================================================

def solve_case(case, method):
    """Solve one case with one method. Returns (cfg, result)."""
    cfg = config.get_config(case["config"], case["scenario"], case["multi_vehicle"], case["plumes"])

    if method == "inter":
        cfg["general"]["intersample"] = True
        cfg["general"]["obstacle_margin"] = 0.0
    else:
        cfg["general"]["intersample"] = False
        cfg["general"]["obstacle_margin"] = case["step_margin"]

    if "obstacles" in case:
        cfg["obstacles"] = case["obstacles"]

    Ad, Bd = dynamics.get_discrete_model(cfg)
    result = model.build_and_solve(cfg, Ad, Bd)
    return cfg, result


def penetration(points, lower, upper):
    """
    How deep the deepest of `points` lies inside the box [lower, upper] [m]:
    the distance to the nearest face of the box, 0 if no point is ever inside.
    points has shape (..., dims).
    """
    depth = np.minimum(points - np.array(lower), np.array(upper) - points).min(axis=-1)
    return max(float(depth.max()), 0.0)


def true_path_violations(result, cfg):
    """
    Penetrations of the true path into the real boxes, in mm.
    None when the check does not apply (no obstacles, one vehicle, plumes off).
    """
    S = CHECK_SUBSTEPS
    positions = plotting._fine_positions(result, cfg, S)     # (V, T*S + 1, dims)
    U = result["U"]
    V, T, dims = U.shape
    u_max = cfg["general"]["u_max"]

    # Obstacles: every vehicle, every obstacle, the whole path
    obstacle = None
    if len(cfg["obstacles"]) > 0:
        obstacle = max(penetration(positions, ob["lower"], ob["upper"]) for ob in cfg["obstacles"])

    # Safety boxes: separation of every pair against +-r
    safety = None
    if cfg["vehicle_avoidance"]:
        r = np.array(cfg["safety_distance"])
        safety = 0.0
        for p in range(V):
            for q in range(p + 1, V):
                safety = max(safety, penetration(positions[p] - positions[q], -r, r))

    # Plumes: during step i the thrust of step i is on, for all points of that step
    plume = None
    if cfg["plumes"]:
        length = cfg["plume"]["length"]
        half_width = cfg["plume"]["half_width"]
        plume = 0.0
        for i in range(T):
            frames = slice(i * S, (i + 1) * S + 1)
            for p in range(V):                      # firing vehicle
                for n in range(dims):
                    if abs(U[p, i, n]) <= FIRING_THRESHOLD * u_max:
                        continue
                    sign = 1 if U[p, i, n] > 0 else -1
                    lower, upper = plume_box(n, sign, length, half_width, dims)
                    for q in range(V):
                        if q != p:
                            relative = positions[q, frames] - positions[p, frames]
                            plume = max(plume, penetration(relative, lower, upper))

    def to_mm(value):
        return None if value is None else 1000 * value

    return {"obstacle_mm": to_mm(obstacle), "safety_mm": to_mm(safety), "plume_mm": to_mm(plume)}


def run_all():
    """Solve and check every case with both methods. Returns a list of records."""
    records = []
    for case in CASES:
        for method in METHODS:
            print(f"\n==== {case['label'].replace(chr(10), ' ')}  [{method}] ====")
            cfg, result = solve_case(case, method)
            record = {
                "case": case["label"],
                "method": method,
                "status": result["status"],
                "delta_v": result["delta_v"],
                "n_binaries": result["n_binaries"],
                "runtime": result["runtime"],
                "mip_gap": result["mip_gap"],
            }
            record.update(true_path_violations(result, cfg))
            records.append(record)
    return records


def load_or_run(resolve):
    """Cached records if they exist (and resolve is False), else solve and cache them."""
    if RESULTS_PATH.exists() and not resolve:
        print(f"Using cached results: {RESULTS_PATH}  (pass --resolve to solve again)")
        return json.loads(RESULTS_PATH.read_text())

    records = run_all()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(records, indent=2))
    print(f"Saved results: {RESULTS_PATH}")
    return records


# =============================================================================
# Figure
# =============================================================================

def _value_label(value):
    """Short label for a bar: one decimal below 100, none above."""
    if value == 0:
        return "0"
    if value < 100:
        return f"{value:.1f}"
    return f"{value:.0f}"


def plot_comparison(records, save_path=None, show=True):
    """
    One row per case, one panel per quantity: three penetration panels (violations on the
    true path) and the total delta-v (the cost of the guarantee). Each case has two bars:
    step-only and inter-sample.
    """
    labels = list(dict.fromkeys(record["case"] for record in records))      # case order
    lookup = {(record["case"], record["method"]): record for record in records}

    panels = [("obstacle_mm", "Obstacle penetration [mm]", True),
              ("safety_mm", "Safety-box penetration [mm]", True),
              ("plume_mm", "Plume penetration [mm]", True),
              ("delta_v", r"Total $\Delta V$ [m/s]", False)]

    fig, axes = plt.subplots(1, len(panels), figsize=(9.0, 4.4), sharey=True)
    y = np.arange(len(labels))

    for ax, (key, title, label_values) in zip(axes, panels):
        largest = max((lookup[(c, m)][key] or 0) for c in labels for m in METHODS)
        x_max = largest * 1.35 if largest > 0 else 1.0

        for k, method in enumerate(METHODS):
            offset = (k - 0.5) * (BAR_HEIGHT + 0.04)        # step above, inter below, small gap
            for j, case in enumerate(labels):
                value = lookup[(case, method)][key]
                if value is None:
                    if k == 0:                               # one "n/a" per case
                        ax.text(0.02 * x_max, y[j], "n/a", va="center", ha="left",
                                fontsize=8, color=QUIET_TEXT)
                    continue

                ax.barh(y[j] + offset, value, height=BAR_HEIGHT, color=METHOD_COLORS[method])
                if label_values:
                    ax.text(value + 0.02 * x_max, y[j] + offset, _value_label(value),
                            va="center", ha="left", fontsize=7.5, color=TEXT_COLOR)

        ax.set_xlim(0, x_max)
        ax.set_title(title, fontsize=9, color=TEXT_COLOR, loc="left")
        ax.tick_params(axis="both", labelsize=8, colors=QUIET_TEXT, length=0)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID_COLOR)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8, color=TEXT_COLOR)
    axes[0].invert_yaxis()                                   # first case at the top

    handles = [Patch(color=METHOD_COLORS[m], label=METHOD_NAMES[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
        print(f"Saved figure: {save_path}")
    if show:
        plt.show()
    return fig


def print_table(records):
    """The same numbers as text, for checking the figure."""
    print(f"\n{'case':42s} {'method':6s} {'dV':>7s} {'bin':>6s} {'time':>7s} "
          f"{'obst':>7s} {'safety':>7s} {'plume':>7s}")
    for record in records:
        cells = [f"{record[key]:7.1f}" if record[key] is not None else "    n/a"
                 for key in ("obstacle_mm", "safety_mm", "plume_mm")]
        print(f"{record['case'].replace(chr(10), ' '):42s} {record['method']:6s} "
              f"{record['delta_v']:7.4f} {record['n_binaries']:6d} {record['runtime']:7.1f} "
              + " ".join(cells))


def main():
    parser = argparse.ArgumentParser(description="Step-only vs inter-sample avoidance figure")
    parser.add_argument("--resolve", action="store_true", help="solve every case again")
    parser.add_argument("--save", default=FIGURE_PATH, metavar="PATH",
                        help=f"where to save the figure (default {FIGURE_PATH})")
    parser.add_argument("--no-show", action="store_true", help="save only, do not open a window")
    args = parser.parse_args()

    records = load_or_run(args.resolve)
    print_table(records)
    plot_comparison(records, save_path=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
