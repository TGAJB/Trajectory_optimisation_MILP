import numpy as np
import gurobipy as gp
from gurobipy import GRB


def solve_nlp_base(
    cfg: dict,
    Ad: np.ndarray,
    Bd: np.ndarray,
    eps_reg: float = 0.0,
    verbose: bool = False,
) -> dict:
    """
    Convex base trajectory optimizer in gurobipy (no obstacles/plumes).
    Returns a result dict directly compatible with plotting.plot_2d / plot_3d / animate.
    """
    gen = cfg["general"]
    dims = int(gen["dims"])
    T = int(gen["T"])
    dt = float(gen["dt"])
    mass = float(gen["mass"])
    vehicles = cfg["vehicles"]
    V = len(vehicles)

    nx = 2 * dims
    nu = dims

    # Support scalar or per-axis u_max
    x_max = np.asarray(gen["x_max"], dtype=float).reshape(nx)
    u_max_raw = gen["u_max"]
    u_max = (
        np.full(nu, float(u_max_raw), dtype=float)
        if np.isscalar(u_max_raw)
        else np.asarray(u_max_raw, dtype=float).reshape(nu)
    )

    # Diagonal scaling so normalized states and controls lie in [-1, 1]
    X_scale = np.diag(x_max)
    X_inv = np.diag(1.0 / x_max)
    U_scale = np.diag(u_max)

    Ad_hat = X_inv @ Ad @ X_scale
    Bd_hat = X_inv @ Bd @ U_scale
    u_weights = u_max / np.max(u_max)

    m = gp.Model(f"nlp_base_{cfg.get('scenario', 'scenario')}")
    m.Params.OutputFlag = 1 if verbose else 0

    solver_cfg = gen.get("solver", {})
    if solver_cfg.get("time_limit") is not None:
        m.Params.TimeLimit = float(solver_cfg["time_limit"])
    if solver_cfg.get("mip_gap") is not None:
        m.Params.MIPGap = float(solver_cfg["mip_gap"])

    veh_vars = []
    total_obj = 0

    for p, veh in enumerate(vehicles):
        name = veh.get("name", f"v{p + 1}")
        x_start = np.asarray(veh["start"], dtype=float).reshape(nx)
        x_end = np.asarray(veh["end"], dtype=float).reshape(nx)

        # Normalized decision variables: Xh in [-1, 1], Up/Um in [0, 1]
        Xh = m.addMVar((nx, T + 1), lb=-1.0, ub=1.0, name=f"Xh_{name}")
        Up = m.addMVar((nu, T), lb=0.0, ub=1.0, name=f"Up_{name}")
        Um = m.addMVar((nu, T), lb=0.0, ub=1.0, name=f"Um_{name}")

        # Boundary conditions
        m.addConstr(Xh[:, 0] == X_inv @ x_start, name=f"start_{name}")
        m.addConstr(Xh[:, T] == X_inv @ x_end, name=f"end_{name}")

        # Discrete dynamics
        for k in range(T):
            m.addConstr(
                Xh[:, k + 1] == Ad_hat @ Xh[:, k] + Bd_hat @ (Up[:, k] - Um[:, k]),
                name=f"dyn_{name}_{k}",
            )

        # Smooth L1 fuel objective (+ optional tiny quadratic tie-breaker)
        total_obj += gp.quicksum(
            u_weights[j] * (Up[j, k].item() + Um[j, k].item())
            for j in range(nu)
            for k in range(T)
        )
        if eps_reg > 0.0:
            total_obj += eps_reg * gp.quicksum(
                (Up[j, k].item() - Um[j, k].item()) ** 2
                for j in range(nu)
                for k in range(T)
            )

        veh_vars.append((Xh, Up, Um))

    # --- Hook for nonlinear/bilinear obstacle constraints ---
    # if cfg.get("obstacles"):
    #     add_obstacles(m, veh_vars, cfg, X_scale)

    m.setObjective(total_obj, GRB.MINIMIZE)
    m.optimize()

    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi did not reach optimality (status={m.Status})")

    # Pack outputs in plotting.py's exact shapes: X -> (V, T+1, nx), U -> (V, T, dims)
    X_all = np.zeros((V, T + 1, nx))
    U_all = np.zeros((V, T, nu))
    max_rollout_err = 0.0

    for p, veh in enumerate(vehicles):
        Xh, Up, Um = veh_vars[p]
        X_phys = X_scale @ Xh.X                 # (nx, T + 1)
        U_phys = U_scale @ (Up.X - Um.X)        # (nu, T)

        # Independent forward propagation sanity check
        X_roll = np.zeros_like(X_phys)
        X_roll[:, 0] = np.asarray(veh["start"], dtype=float).reshape(nx)
        for k in range(T):
            X_roll[:, k + 1] = Ad @ X_roll[:, k] + Bd @ U_phys[:, k]
        max_rollout_err = max(max_rollout_err, float(np.max(np.abs(X_roll - X_phys))))

        X_all[p] = X_phys.T
        U_all[p] = U_phys.T

    total_fuel_cost = float(np.sum(np.abs(U_all)))
    total_delta_v = total_fuel_cost * dt / mass

    return {
        "X": X_all,
        "U": U_all,
        "delta_v": total_delta_v,
        "fuel_cost": total_fuel_cost,
        "max_rollout_error": max_rollout_err,
        "solve_time": float(m.Runtime),
    }