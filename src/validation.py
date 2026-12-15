import numpy as np
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB
from scipy.linalg import expm

from src import dynamics
from src.model import plume_box

_trapezoid = getattr(np, "trapezoid", np.trapezoid)

def _best_box_face(pos: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """
    Pick the separating axis/direction with maximum clearance (Richards Sec. 4.4.1).
    Returns (axis, sign, bound, clearance) representing: sign * pos[axis] >= sign * bound.
    """
    best = (-np.inf, 0, 1, 0.0)
    for n in range(len(pos)):
        # Upper face: +pos[n] >= upper[n]
        c_hi = pos[n] - upper[n]
        if c_hi > best[0]:
            best = (c_hi, n, +1, upper[n])
        # Lower face: -pos[n] >= -lower[n]  (i.e. pos[n] <= lower[n])
        c_lo = lower[n] - pos[n]
        if c_lo > best[0]:
            best = (c_lo, n, -1, lower[n])
    clearance, axis, sign, bound = best
    return axis, sign, bound, clearance


import numpy as np
import gurobipy as gp
from gurobipy import GRB
from scipy.linalg import expm

from src import dynamics
from src.model import plume_box

_trapezoid = getattr(np, "trapezoid", np.trapezoid)


def _best_box_face(pos: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """
    Pick the separating axis/direction with maximum clearance (Richards Sec. 4.4.1).
    Returns (axis, sign, bound, clearance) representing: sign * pos[axis] >= sign * bound.
    """
    best = (-np.inf, 0, 1, 0.0)
    for n in range(len(pos)):
        c_hi = pos[n] - upper[n]
        if c_hi > best[0]:
            best = (c_hi, n, +1, upper[n])
        c_lo = lower[n] - pos[n]
        if c_lo > best[0]:
            best = (c_lo, n, -1, lower[n])
    clearance, axis, sign, bound = best
    return axis, sign, bound, clearance


def run_pmp_audit(
    result: dict,
    cfg: dict,
    Ad: np.ndarray,
    Bd: np.ndarray,
    substeps: int = 20,
    tol: float = 1e-6,
    metric: str = "dv_pct",
) -> dict:
    """
    Post-hoc continuous-time PMP validation on an already-solved MILP result.
    1. Locks active half-spaces & plume blocks from (result['X'], result['U']).
    2. Solves the fixed-corridor LP to recover exact discrete costates (.Pi).
    3. Propagates p(t) continuously via exp(Ac^T (t_{i+1} - t)) and computes the
       continuous-time switching functions S(t), per-step Hamiltonian deficit,
       and attaches result['ponty_traj'] with shape (V, T + 1, dims + 1).
    """
    gen = cfg["general"]
    dims = int(gen["dims"])
    T = int(gen["T"])
    dt = float(gen["dt"])
    mass = float(gen["mass"])
    vehicles = cfg["vehicles"]
    V = len(vehicles)
    nx, nu = 2 * dims, dims

    X_milp = result["X"]  # (V, T + 1, nx)
    U_milp = result["U"]  # (V, T, nu)

    x_max = np.asarray(gen["x_max"], dtype=float).reshape(nx)
    u_max_raw = gen["u_max"]
    u_max = (
        np.full(nu, float(u_max_raw))
        if np.isscalar(u_max_raw)
        else np.asarray(u_max_raw, dtype=float).reshape(nu)
    )
    u_ref = float(np.max(u_max))

    # Normalized matrices for crisp LP dual conditioning
    X_scale = np.diag(x_max)
    X_inv = np.diag(1.0 / x_max)
    U_scale = np.diag(u_max)
    Ad_hat = X_inv @ Ad @ X_scale
    Bd_hat = X_inv @ Bd @ U_scale
    u_weights = u_max / u_ref

    m = gp.Model("pmp_fixed_corridor_lp")
    m.Params.OutputFlag = 0

    Xh = m.addMVar((V, T + 1, nx), lb=-1.0, ub=1.0, name="Xh")
    Up = m.addMVar((V, T, nu), lb=0.0, ub=1.0, name="Up")
    Um = m.addMVar((V, T, nu), lb=0.0, ub=1.0, name="Um")

    # Track thruster blocks enforced by active plume constraints: shape (V, T, nu)
    pos_blocked = np.zeros((V, T, nu), dtype=bool)
    neg_blocked = np.zeros((V, T, nu), dtype=bool)

    dyn_constrs = [[None] * T for _ in range(V)]

    for p, veh in enumerate(vehicles):
        m.addConstr(Xh[p, 0, :] == X_inv @ np.asarray(veh["start"], dtype=float))
        m.addConstr(Xh[p, T, :] == X_inv @ np.asarray(veh["end"], dtype=float))
        for i in range(T):
            # Equality form: Xh[i+1] - Ad_hat Xh[i] - Bd_hat Uh[i] == 0
            dyn_constrs[p][i] = m.addConstr(
                Xh[p, i + 1, :] - Ad_hat @ Xh[p, i, :] - Bd_hat @ (Up[p, i, :] - Um[p, i, :]) == 0.0
            )

    # 1) Lock active static obstacle half-spaces (i = 1..T-1)
    margin = float(gen.get("obstacle_margin", 0.0))
    for obs in cfg.get("obstacles", []):
        lo = np.asarray(obs["lower"], dtype=float) - margin
        hi = np.asarray(obs["upper"], dtype=float) + margin
        for p in range(V):
            for i in range(1, T):
                axis, sign, bound, clr = _best_box_face(X_milp[p, i, :dims], lo, hi)
                if clr < -tol:
                    raise ValueError(f"MILP state violates obstacle at v={p}, i={i} (clr={clr:.2e})")
                if sign > 0:
                    m.addConstr(x_max[axis] * Xh[p, i, axis] >= bound)
                else:
                    m.addConstr(x_max[axis] * Xh[p, i, axis] <= bound)

    # 2) Lock active vehicle-vehicle separation half-spaces (i = 1..T-1)
    if cfg.get("vehicle_avoidance", False) and V > 1:
        r = np.asarray(cfg["safety_distance"], dtype=float)[:dims]
        for p in range(V):
            for q in range(p + 1, V):
                for i in range(1, T):
                    diff = X_milp[p, i, :dims] - X_milp[q, i, :dims]
                    axis, sign, bound, clr = _best_box_face(diff, -r, r)
                    if clr < -tol:
                        raise ValueError(f"MILP violates safety box ({p},{q}) at i={i}")
                    if sign > 0:
                        m.addConstr(x_max[axis] * (Xh[p, i, axis] - Xh[q, i, axis]) >= bound)
                    else:
                        m.addConstr(x_max[axis] * (Xh[p, i, axis] - Xh[q, i, axis]) <= bound)

    # 3) Lock active plume constraints (vehicle-on-vehicle)
    if cfg.get("plumes", False):
        P_len = float(cfg["plume"]["length"])
        W_hw = float(cfg["plume"]["half_width"])
        for p in range(V):
            for q in range(V):
                if q == p:
                    continue
                for n in range(dims):
                    for sign in (+1, -1):
                        lo_rel, hi_rel = plume_box(n, sign, P_len, W_hw, dims)
                        lo_rel, hi_rel = np.asarray(lo_rel), np.asarray(hi_rel)
                        for i in range(T):
                            rel = X_milp[q, i, :dims] - X_milp[p, i, :dims]
                            axis, fsign, bound, clr = _best_box_face(rel, lo_rel, hi_rel)
                            if clr >= -tol:
                                if fsign > 0:
                                    m.addConstr(x_max[axis] * (Xh[q, i, axis] - Xh[p, i, axis]) >= bound)
                                else:
                                    m.addConstr(x_max[axis] * (Xh[q, i, axis] - Xh[p, i, axis]) <= bound)
                            else:
                                if sign > 0:
                                    m.addConstr(Up[p, i, n] == 0.0)
                                    pos_blocked[p, i, n] = True
                                else:
                                    m.addConstr(Um[p, i, n] == 0.0)
                                    neg_blocked[p, i, n] = True

    # Normalized objective: J_lp = sum (u_weights * (Up + Um)) = J_phys / (u_ref * dt)
    m.setObjective(
        gp.quicksum(
            u_weights[j] * (Up[p, i, j].item() + Um[p, i, j].item())
            for p in range(V) for i in range(T) for j in range(nu)
        ),
        GRB.MINIMIZE,
    )
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Fixed-corridor LP failed (status={m.Status})")

    lp_dv = float(m.ObjVal) * u_ref * dt / mass
    milp_dv = float(result["delta_v"])

    # Recover physical costates p_{i+1} = (u_ref * dt) * X_inv @ pi_{i+1}
    Ac, Bc = dynamics.get_continuous_model(cfg)
    alpha = u_ref * dt

    tau_grid = np.linspace(0.0, dt, substeps + 1)
    Phi_back = np.array([expm(Ac.T * (dt - tau)) for tau in tau_grid])  # (substeps+1, nx, nx)

    t_fine = np.zeros(T * substeps + 1)
    S_fine = np.zeros((V, T * substeps + 1, nu))
    dH_fine = np.zeros((V, T * substeps + 1))
    costate_jumps = np.zeros((V, T - 1, nx))

    step_dv_loss = np.zeros((V, T), dtype=float)
    step_h_deficit = np.zeros((V, T), dtype=float)
    dv_discretization_bound = 0.0

    for p in range(V):
        p_end = np.zeros((T, nx))
        for i in range(T):
            pi_hat = np.asarray(dyn_constrs[p][i].Pi, dtype=float)
            p_end[i] = alpha * (X_inv @ pi_hat)

        # Costate jump at interior nodes i = 1..T-1: p(t_i^-) - p(t_i^+)
        Ad_T = expm(Ac.T * dt)
        for i in range(1, T):
            costate_jumps[p, i - 1] = p_end[i - 1] - Ad_T @ p_end[i]

        # Propagate S(t) = Bc^T p(t) across every interval and integrate Hamiltonian deficit
        for i in range(T):
            u_i = U_milp[p, i]
            p_seg = Phi_back @ p_end[i]          # (substeps+1, nx)
            S_seg = p_seg @ Bc                   # (substeps+1, nu)

            dH_seg = np.zeros(substeps + 1)
            for j in range(nu):
                u_hi = 0.0 if pos_blocked[p, i, j] else u_max[j]
                u_lo = 0.0 if neg_blocked[p, i, j] else -u_max[j]

                h_milp = abs(u_i[j]) + S_seg[:, j] * u_i[j]
                h_opt = np.minimum.reduce([
                    np.zeros_like(S_seg[:, j]),
                    abs(u_hi) + S_seg[:, j] * u_hi,
                    abs(u_lo) + S_seg[:, j] * u_lo,
                ])
                dH_seg += np.maximum(0.0, h_milp - h_opt)

            step_int = float(_trapezoid(dH_seg, tau_grid))
            step_dv_loss[p, i] = step_int / mass
            step_h_deficit[p, i] = step_int / (dt * float(np.sum(u_max)))
            dv_discretization_bound += step_dv_loss[p, i]

            s0, s1 = i * substeps, (i + 1) * substeps + 1
            t_fine[s0:s1] = i * dt + tau_grid
            S_fine[p, s0:s1] = S_seg
            dH_fine[p, s0:s1] = dH_seg

    # Select optimality column for result["ponty_traj"]
    if metric == "dv_pct":
        opt_col = 100.0 * step_dv_loss / max(milp_dv, 1e-12)   # % of total delta-V
    elif metric == "dv_loss":
        opt_col = step_dv_loss                                  # m/s
    elif metric == "h_norm":
        opt_col = step_h_deficit                                # dimensionless >= 0
    else:
        raise ValueError(f"Unknown metric '{metric}'. Use 'dv_pct', 'dv_loss', or 'h_norm'.")

    # Pack (V, T + 1, dims + 1): [x, y, (z,) optimality_deficit]
    ponty_traj = np.zeros((V, T + 1, dims + 1), dtype=float)
    ponty_traj[:, :, :dims] = X_milp[:, :, :dims]
    ponty_traj[:, :T, dims] = opt_col
    ponty_traj[:, T, dims] = 0.0  # No control action at terminal arrival node

    result["ponty_traj"] = ponty_traj

    return {
        "milp_dv": milp_dv,
        "fixed_lp_dv": lp_dv,
        "lp_milp_mismatch": abs(lp_dv - milp_dv),
        "dv_discretization_bound": dv_discretization_bound,
        "dv_discretization_pct_bound": 100.0 * dv_discretization_bound / max(milp_dv, 1e-12),
        "step_dv_loss": step_dv_loss,
        "step_h_deficit": step_h_deficit,
        "ponty_traj": ponty_traj,
        "t_fine": t_fine,
        "S_fine": S_fine,
        "dH_fine": dH_fine,
        "costate_jumps": costate_jumps,
    }

def plot_pmp_switching(audit: dict, result: dict, cfg: dict, vehicle_idx: int = 0):
    """Plot continuous switching functions S(t) against MILP thrust U(t) and costate jumps."""
    gen = cfg["general"]
    dims, T, dt = int(gen["dims"]), int(gen["T"]), float(gen["dt"])
    u_max = gen["u_max"]
    u_max_vec = np.full(dims, float(u_max)) if np.isscalar(u_max) else np.asarray(u_max)

    t_fine = audit["t_fine"]
    S = audit["S_fine"][vehicle_idx]
    U = result["U"][vehicle_idx]
    t_steps = np.arange(T + 1) * dt
    axis_names = ["x", "y", "z"][:dims]

    fig, axes = plt.subplots(dims, 1, figsize=(9, 2.8 * dims), sharex=True)
    if dims == 1:
        axes = [axes]

    for j, ax in enumerate(axes):
        # Continuous switching function S_j(t)
        ax.plot(t_fine, S[:, j], color="#2a78d6", linewidth=1.8, label=f"S_{axis_names[j]}(t)")
        ax.axhline(1.0, color="#6b6a63", linestyle="--", linewidth=0.9)
        ax.axhline(-1.0, color="#6b6a63", linestyle="--", linewidth=0.9)

        # Overlay normalized MILP thrust (flipped sign so +thrust aligns with S <= -1)
        u_norm = np.append(U[:, j] / u_max_vec[j], U[-1, j] / u_max_vec[j])
        ax.step(t_steps, -u_norm, where="post", color="#e34948", alpha=0.65,
                linewidth=1.5, label=f"-u_{axis_names[j]} / u_max (MILP)")

        ax.set_ylabel(f"{axis_names[j]}-axis")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", frameon=False)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle(
        f"Post-Hoc PMP Audit ({cfg['scenario']})  |  "
        f"ZOH delta-V bound <= {audit['dv_discretization_bound']:.2e} m/s "
        f"({audit['dv_discretization_pct_bound']:.2f}%)"
    )
    plt.tight_layout()
    plt.show()
    return fig, axes