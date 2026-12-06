"""
model.py - build and solve the MILP (Richards 2002, Sec 2.2 base LP + Sec 2.3 avoidance).

TODO - base LP:
    [x] Variables indexed by vehicle p, time step i, axis n (even when V = 1):
        x[p, i, :] states, u_plus[p, i, n] >= 0, u_minus[p, i, n] >= 0
        (u = u_plus - u_minus; the split is needed later for plumes)
    [x] Dynamics: x[i+1] = Ad x[i] + Bd u[i]
    [x] Boundary conditions: x[0] = start, x[T] = end
    [x] Bounds: |x| <= x_max, u_plus/u_minus <= u_max
    [x] Objective: minimise sum(u_plus + u_minus)  (fuel / 1-norm)
#THIS TODO IS PG 26 IN ARTICLE
    
TODO - obstacles (Sec 2.3.1):
    [x] outside_box(model, point, lower, upper, M): reusable big-M helper
        - 2N binaries a_k
        - point_n >= upper_n - M a_n
        - point_n <= lower_n + M a_(n+N)
        - sum(a) <= 2N - 1
    [x] add_obstacles(...): call outside_box for every vehicle, obstacle (inflated
        by obstacle_margin), and time step i = 1..T-1

TODO - vehicle avoidance (Sec 2.3):
    [x] add_vehicle_avoidance(...): outside_box on x_p - x_q with box = +/- r, pairs q > p

TODO - plumes (Sec 2.3):
    [x] plume_box(...): plume of one thruster as a box relative to the firing vehicle
    [x] outside_plume(...): outside_box plus an extra "not firing" option
        (u_plus <= u_max c for forward thrusters, u_minus <= u_max c for reverse), 2N+1 binaries
    [x] add_plumes(...): every ordered pair p != q, steps 0..T-1, all 2N thrusters

TODO - inter-sample avoidance (Richards & Turnbull 2015):
    [x] general.intersample: the same side of the box must hold at step i AND step i+1,
        so the straight line between them is outside too (binaries shared by both steps)
    [x] grow every box by the path-bending margin d from dynamics.chord_deviation
        (d for obstacles, 2d for vehicle pairs and plumes: both vehicles bend)

TODO - solve:
    [x] build_and_solve(cfg, Ad, Bd): base LP -> obstacles -> (vehicles) -> (plumes)
    [x] Apply Gurobi params (TimeLimit, MIPGap)
    [x] Handle infeasible / time-limit status
    [x] Return trajectories, thrusts, fuel used, solve time, MIP gap, binary count
    [x] Print the binary count on every run
"""

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src import dynamics



# Base LP: fuel-optimal trajectory, no avoidance
#
# Index letters (used in general):
#   p  vehicle            0 .. V-1
#   i  time step          0 .. T   (states),  0 .. T-1 (thrusts)
#   k  state component    0 .. 2*dims-1   e.g. 2-D: [x, y, vx, vy]
#   j  state component, used as the column of Ad
#   n  thrust axis        0 .. dims-1

def add_base_lp(model, cfg, Ad, Bd):
    """
    Add the base fuel-optimal LP to `model`.

    Returns the variables so later steps (obstacles, solve) can use them:
        x[p, i, k]        state of vehicle p at time step i
        u_plus[p, i, n]   positive part of the thrust  (u = u_plus - u_minus)
        u_minus[p, i, n]  negative part of the thrust
    """
    #retrieve the data from the cfg
    general = cfg["general"]
    vehicles = cfg["vehicles"]

    V = len(vehicles)
    T = general["T"]
    dims = general["dims"]
    n_states = 2 * dims
    x_max = general["x_max"]
    u_max = general["u_max"]

    #VARIABLES AND BOUNDS
    # States: each component k has its own limit, so add them one by one.
    # Note: Gurobi's default lower bound is 0, so lb must be set explicitly.
    x = {}
    for p in range(V):
        for i in range(T + 1):
            for k in range(n_states):
                x[p, i, k] = model.addVar(lb=-x_max[k], ub=x_max[k], name=f"x[{p},{i},{k}]")

    # Thrusts: split u = u_plus - u_minus with both >= 0, so |u| = u_plus + u_minus
    # we dont want the solver to fires both at once, as it wastes fuel
    u_plus = model.addVars(V, T, dims, lb=0.0, ub=u_max, name="u_plus")
    u_minus = model.addVars(V, T, dims, lb=0.0, ub=u_max, name="u_minus")

    #Boundary conditions eq 1 and 2 from paper
    for p, vehicle in enumerate(vehicles):
        for k in range(n_states):
            model.addConstr(x[p, 0, k] == vehicle["start"][k], name=f"start[{p},{k}]")
            model.addConstr(x[p, T, k] == vehicle["end"][k], name=f"end[{p},{k}]")

    #Dynamics eq 3: x[i+1] = Ad x[i] + Bd u[i] (does it row by row)
    for p in range(V):
        for i in range(T):
            for k in range(n_states):
                drift = gp.quicksum(float(Ad[k, j]) * x[p, i, j] for j in range(n_states))
                thrust = gp.quicksum(float(Bd[k, n]) * (u_plus[p, i, n] - u_minus[p, i, n])
                                     for n in range(dims))
                model.addConstr(x[p, i + 1, k] == drift + thrust, name=f"dyn[{p},{i},{k}]")

    #Objective eq 7 and 8 -> MINIMIZE TOTAL FUEL -> sum of |u|
    model.setObjective(u_plus.sum() + u_minus.sum(), GRB.MINIMIZE)

    return x, u_plus, u_minus


# Avoidance constraints (Sec 2.3)

def outside_box(model, points, lower, upper, M, name):
    """
    Force every point in `points` to lie outside the box [lower, upper] (Richards eq. 12),
    using big-M, all on the SAME side of the box.

    points list of points; each point is a list of N Gurobi variables/expressions, one per axis
           (a position for obstacles, the separation x_p - x_q for vehicle avoidance).
           One point: the constraint at a single time step (Richards 2002).
           Two points (step i and step i+1): the whole straight line between them is
           outside too, because both ends are on the same side (Richards & Turnbull 2015).
    lower  N numbers, the box corner with the smallest coordinates
    upper  N numbers, the box corner with the largest coordinates

    "Outside" means at least one of these 2N conditions holds:
        point_n >= upper_n        (beyond the box on the positive side of axis n)
        point_n <= lower_n        (beyond the box on the negative side of axis n)

    Each condition gets a binary a. a = 0 enforces the condition; a = 1 switches it
    off by moving the bound M away. At most 2N-1 may be switched off, so at least
    one condition is enforced. The binaries are shared by all points.

    Returns the list of 2N binaries.
    """
    N = len(lower)
    a = model.addVars(2 * N, vtype=GRB.BINARY, name=name)

    for j, point in enumerate(points):
        for n in range(N):
            model.addConstr(point[n] >= upper[n] - M * a[n], name=f"{name}_above[{j},{n}]")
            model.addConstr(point[n] <= lower[n] + M * a[n + N], name=f"{name}_below[{j},{n}]")

    model.addConstr(a.sum() <= 2 * N - 1, name=f"{name}_one_side")

    return a


def avoidance_steps(T, intersample, first_step):
    """
    Which time steps get an avoidance constraint, and with which points.

    Returns a list of (name index, list of step indices whose points share one set of binaries):
        intersample off: (i, [i])       for i = first_step .. T-1   (only AT the steps)
        intersample on:  (i, [i, i+1])  for i = 0 .. T-1            (every step-to-step line)
    """
    if intersample:
        return [(i, [i, i + 1]) for i in range(T)]
    return [(i, [i]) for i in range(first_step, T)]


def add_obstacles(model, cfg, x, d):
    """
    Keep every vehicle outside every obstacle (Richards Sec 2.3.1).

    intersample off: only AT steps 1..T-1 (step 0 and step T are fixed by the start and
        end conditions, and config.py already checks those lie outside every obstacle).
        The vehicle can still cut corners between steps; obstacle_margin reduces that.
    intersample on: the straight line from step i to step i+1 stays outside, for every
        step (Richards & Turnbull 2015). The true path bends away from that line by at
        most d (dynamics.chord_deviation), so the box also grows by d.

    d  per-axis path-bending margin [m] (zeros when intersample is off)
    """
    general = cfg["general"]
    V = len(cfg["vehicles"])
    T = general["T"]
    dims = general["dims"]
    M = general["big_M"]
    margin = general.get("obstacle_margin", 0.0)
    intersample = general.get("intersample", False)

    for l, obstacle in enumerate(cfg["obstacles"]):
        # Inflated box
        lower = [obstacle["lower"][n] - margin - d[n] for n in range(dims)]
        upper = [obstacle["upper"][n] + margin + d[n] for n in range(dims)]

        for p in range(V):
            for i, steps in avoidance_steps(T, intersample, first_step=1):
                # Position of vehicle p at each step = the first `dims` state components
                positions = [[x[p, j, n] for n in range(dims)] for j in steps]
                outside_box(model, positions, lower, upper, M, name=f"obs[{p},{l},{i}]")


def add_vehicle_avoidance(model, cfg, x, d):
    """
    Keep every pair of vehicles at least safety_distance apart (Richards eq. 15).

    Same idea as an obstacle, but the box moves with the other vehicle: the
    separation x_p - x_q must lie outside the box [-r, +r], i.e. on at least one
    axis the two vehicles are at least r_n apart.

    Each pair is constrained once (q > p): p-q and q-p would be the same constraint.
    Steps as for obstacles. With intersample on, both vehicles' paths can bend by d,
    so the separation can bend by 2d: the box grows to +-(r + 2d).
    """
    general = cfg["general"]
    V = len(cfg["vehicles"])
    T = general["T"]
    dims = general["dims"]
    M = general["big_M"]
    r = cfg["safety_distance"]
    intersample = general.get("intersample", False)

    # Box of half-size r centred on zero separation
    lower = [-r[n] - 2 * d[n] for n in range(dims)]
    upper = [r[n] + 2 * d[n] for n in range(dims)]

    for p in range(V):
        for q in range(p + 1, V):
            for i, steps in avoidance_steps(T, intersample, first_step=1):
                # Position of p relative to q at each step (a Gurobi expression per axis)
                separations = [[x[p, j, n] - x[q, j, n] for n in range(dims)] for j in steps]
                outside_box(model, separations, lower, upper, M, name=f"veh[{p},{q},{i}]")


def plume_box(n, sign, length, half_width, dims):
    """
    Plume of one thruster, as a box relative to the vehicle that fires it.

    n     axis of the thruster
    sign  +1 for thrust in +n (u_plus): the exhaust goes out towards -n
          -1 for thrust in -n (u_minus): the exhaust goes out towards +n
    The box is `length` long in the exhaust direction, starting at the vehicle,
    and +-half_width wide on every other axis.

    Returns (lower, upper) relative to the firing vehicle.
    """
    lower = [-half_width] * dims
    upper = [half_width] * dims

    if sign > 0:
        lower[n] = -length
        upper[n] = 0.0
    else:
        lower[n] = 0.0
        upper[n] = length

    return lower, upper


def outside_plume(model, points, lower, upper, thrust, u_max, M, name):
    """
    Same as outside_box, plus one extra way to satisfy it: the thruster is off
    (Richards eqs. 18-19).

    points  positions of the other vehicle relative to the firing one (one point, or
            step i and step i+1 sharing the same binaries, as in outside_box)
    thrust  the thruster's variable (u_plus or u_minus of one axis), >= 0
            (constant over the whole step, so "off" covers the whole step)

    2N + 1 binaries: the 2N box sides, and c for "not firing":
        thrust <= u_max * c        c = 0 forces the thruster off
    At most 2N of the 2N+1 may be switched off, so the other vehicle is outside
    the plume OR the thruster does not fire.
    """
    N = len(lower)
    a = model.addVars(2 * N + 1, vtype=GRB.BINARY, name=name)

    for j, point in enumerate(points):
        for n in range(N):
            model.addConstr(point[n] >= upper[n] - M * a[n], name=f"{name}_above[{j},{n}]")
            model.addConstr(point[n] <= lower[n] + M * a[n + N], name=f"{name}_below[{j},{n}]")

    # Extra option: not firing. u_max is a big enough "M" here, the thrust never exceeds it
    model.addConstr(thrust <= u_max * a[2 * N], name=f"{name}_off")

    model.addConstr(a.sum() <= 2 * N, name=f"{name}_one_option")

    return a


def add_plumes(model, cfg, x, u_plus, u_minus, d):
    """
    No vehicle may fire a thruster whose plume would hit another vehicle (Richards Sec 2.3).

    Unlike vehicle avoidance, the pairs are ORDERED: p firing at q is not the same as
    q firing at p, so every p != q is constrained.
    Thrust u[i] is applied from step i to i+1, so steps 0..T-1 are checked:
        intersample off: using the positions at step i only (between-step caveat)
        intersample on:  the straight line from step i to step i+1, with the plume box
                         grown by 2d on every side (both vehicles' paths can bend by d)
    """
    general = cfg["general"]
    V = len(cfg["vehicles"])
    T = general["T"]
    dims = general["dims"]
    M = general["big_M"]
    u_max = general["u_max"]
    length = cfg["plume"]["length"]
    half_width = cfg["plume"]["half_width"]
    intersample = general.get("intersample", False)

    for p in range(V):                  # vehicle that fires
        for q in range(V):              # vehicle that must not be hit
            if q == p:
                continue

            for i, steps in avoidance_steps(T, intersample, first_step=0):
                # Position of q relative to p at each step
                separations = [[x[q, j, n] - x[p, j, n] for n in range(dims)] for j in steps]

                for n in range(dims):
                    # Two thrusters per axis: +n (u_plus) and -n (u_minus)
                    thrusters = [(u_plus[p, i, n], +1, "plus"),
                                 (u_minus[p, i, n], -1, "minus")]

                    for thrust, sign, label in thrusters:
                        lower, upper = plume_box(n, sign, length, half_width, dims)
                        lower = [lower[m] - 2 * d[m] for m in range(dims)]
                        upper = [upper[m] + 2 * d[m] for m in range(dims)]
                        outside_plume(model, separations, lower, upper, thrust, u_max, M,
                                      name=f"plume[{p},{q},{i},{n},{label}]")


#SOLVER

# Readable names for the Gurobi status codes we expect to see
STATUS_NAMES = {
    GRB.OPTIMAL: "optimal",
    GRB.TIME_LIMIT: "time limit reached",
    GRB.INFEASIBLE: "infeasible",
    GRB.INF_OR_UNBD: "infeasible or unbounded",
    GRB.UNBOUNDED: "unbounded",
}


def build_and_solve(cfg, Ad, Bd):
    """
    Build the MILP -> returns a solved dictionary
        X           states,  shape (V, T+1, 2*dims)
        U           thrusts, shape (V, T, dims)       (u_plus - u_minus)
        fuel        objective value, sum of |u| over all vehicles/steps/axes  [N]
        delta_v     total delta-v over all vehicles = fuel * dt / mass        [m/s]
        status      readable Gurobi status, e.g. "optimal"
        runtime     solve time [s]
        mip_gap     relative gap between best solution and best bound (0 for a pure LP)
        n_binaries  number of binary variables in the model
        intersample_margin  per-axis path-bending margin d [m] (zeros if intersample is off)
    """
    general = cfg["general"]
    solver = general.get("solver", {})

    model = gp.Model("trajectory")

    # Solver settings: leave Gurobi's default when the config value is null
    if solver.get("time_limit") is not None:
        model.Params.TimeLimit = solver["time_limit"]
    if solver.get("mip_gap") is not None:
        model.Params.MIPGap = solver["mip_gap"]

    # Inter-sample avoidance: how far the true path can bend away from the straight
    # line between two steps (zero margin when only the steps themselves are checked)
    if general.get("intersample", False):
        d = dynamics.chord_deviation(cfg)
    else:
        d = np.zeros(general["dims"])

    #base LP first, then the avoidance constraints that are switched on
    x, u_plus, u_minus = add_base_lp(model, cfg, Ad, Bd)

    if len(cfg["obstacles"]) > 0:
        add_obstacles(model, cfg, x, d)
    if cfg["vehicle_avoidance"]:
        add_vehicle_avoidance(model, cfg, x, d)
    if cfg["plumes"]:
        add_plumes(model, cfg, x, u_plus, u_minus, d)

    # Gurobi only counts the variables after an update
    model.update()
    print(f"Binary variables: {model.NumBinVars}")

    model.optimize()

    status = STATUS_NAMES.get(model.Status, f"Gurobi status code {model.Status}")

    # No solution at all (infeasible, or time limit hit before any solution was found)
    if model.SolCount == 0:
        raise RuntimeError(f"No solution found: {status}")

    # A solution exists but may not be optimal
    if model.Status == GRB.TIME_LIMIT:
        print(f"Time limit reached: returning best solution found, "
              f"within {100 * model.MIPGap:.2f}% of optimal")

    # Copy the solution into NumPy arrays
    V = len(cfg["vehicles"])
    T = general["T"]
    dims = general["dims"]
    n_states = 2 * dims

    X = np.zeros((V, T + 1, n_states))
    for p in range(V):
        for i in range(T + 1):
            for k in range(n_states):
                X[p, i, k] = x[p, i, k].X

    U = np.zeros((V, T, dims))
    for p in range(V):
        for i in range(T):
            for n in range(dims):
                U[p, i, n] = u_plus[p, i, n].X - u_minus[p, i, n].X

    # The MIP gap only exists once there are binaries (a pure LP has none)
    if model.IsMIP:
        mip_gap = model.MIPGap
    else:
        mip_gap = 0.0

    fuel = model.ObjVal
    delta_v = fuel * general["dt"] / general["mass"]

    return {
        "X": X,
        "U": U,
        "fuel": fuel,
        "delta_v": delta_v,
        "status": status,
        "runtime": model.Runtime,
        "mip_gap": mip_gap,
        "n_binaries": model.NumBinVars,
        "intersample_margin": d,
    }

