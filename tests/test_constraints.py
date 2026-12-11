import pytest
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from src import config, dynamics, model


@pytest.fixture
def base_cfg():
    cfg = config.get_config(
        path=config.PATH, scenario="no_obstacle",
        multi_vehicle=False, plumes=False
    )
    cfg["general"].update(
        dynamics="double_integrator", dims=2, mass=5.0,
        T=40, dt=15.0, u_max=0.001,
        x_max=[20, 20, 0.1, 0.1], intersample=False,
        solver={}
    )
    cfg["vehicles"][0]["start"] = [0, 0, 0, 0]
    cfg["vehicles"][0]["end"] = [10, 0, 0, 0]
    return cfg


def stationary_case(cfg):
    cfg["general"].update(T=2, dt=1.0)
    cfg["vehicles"][0]["start"] = [0, 0, 0, 0]
    cfg["vehicles"][0]["end"] = [0, 0, 0, 0]


def solve(cfg):
    Ad, Bd = dynamics.get_discrete_model(cfg)
    result = model.build_and_solve(cfg, Ad, Bd)
    assert result["status"] == "optimal"
    return result


def check_conflicting_state(cfg, step):
    stationary_case(cfg)
    Ad, Bd = dynamics.get_discrete_model(cfg)
    with gp.Model() as m:
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        x, up, um = model.add_base_lp(m, cfg, Ad, Bd)
        m.addConstr(x[0, step, 0] == 1.0)
        m.optimize()
        print("Solver status:", m.Status)
        assert m.Status == GRB.INFEASIBLE


def test_C01a(base_cfg):
    start = [1, -2, 0.005, -0.003]
    base_cfg["vehicles"][0]["start"] = start
    base_cfg["vehicles"][0]["end"] = [5, 2, 0, 0]
    result = solve(base_cfg)
    print("Initial state:", result["X"][0, 0])
    np.testing.assert_allclose(result["X"][0, 0], start, atol=1e-6, rtol=0)



def test_C01b(base_cfg):
    check_conflicting_state(base_cfg, 0)


def test_C02a(base_cfg):
    end = [5, 2, 0.01, 0]
    base_cfg["vehicles"][0]["end"] = end
    result = solve(base_cfg)
    print("Final state:", result["X"][0, -1])
    np.testing.assert_allclose(result["X"][0, -1], end, atol=1e-6, rtol=0)



def test_C02b(base_cfg):
    check_conflicting_state(base_cfg, 2)


def test_C03a(base_cfg):
    # Independent double-integrator solution with constant thrust per step.
    base_cfg["vehicles"][0]["end"] = [5, 2, 0, 0]
    result = solve(base_cfg)
    dt = base_cfg["general"]["dt"]
    mass = base_cfg["general"]["mass"]
    X, U = result["X"][0], result["U"][0]
    reference = np.zeros_like(X)
    reference[0] = base_cfg["vehicles"][0]["start"]
    for i, u in enumerate(U):
        s, v = reference[i, :2], reference[i, 2:]
        a = u / mass
        reference[i + 1, :2] = s + v * dt + 0.5 * a * dt**2
        reference[i + 1, 2:] = v + a * dt
    print("Maximum position error:", np.max(np.abs(X[:, :2] - reference[:, :2])))
    print("Maximum velocity error:", np.max(np.abs(X[:, 2:] - reference[:, 2:])))
    np.testing.assert_allclose(X, reference, atol=1e-6, rtol=0)



def test_C03b(base_cfg):
    stationary_case(base_cfg)
    Ad, Bd = dynamics.get_discrete_model(base_cfg)
    with gp.Model() as m:
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        x, up, um = model.add_base_lp(m, base_cfg, Ad, Bd)
        for key in up:
            m.addConstr(up[key] == 0)
            m.addConstr(um[key] == 0)
        m.addConstr(x[0, 1, 0] == 0.01)
        m.optimize()
        print("Solver status:", m.Status)
        assert m.Status == GRB.INFEASIBLE


def check_position_bounds(base_cfg, value, expected, axis):
    stationary_case(base_cfg)
    state = [0.0] * 4
    state[axis] = value
    base_cfg["vehicles"][0]["start"] = state.copy()
    base_cfg["vehicles"][0]["end"] = state.copy()
    Ad, Bd = dynamics.get_discrete_model(base_cfg)
    with gp.Model() as m:
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        x, up, um = model.add_base_lp(m, base_cfg, Ad, Bd)
        m.optimize()
        print("Position:", value, "Solver status:", m.Status)
        assert m.Status == expected


def check_velocity_bounds(base_cfg, value, expected, axis):
    stationary_case(base_cfg)
    start = [0.0] * 4
    start[axis + 2] = value
    end = start.copy()
    end[axis] = value * 2.0  # Constant velocity for two seconds.
    base_cfg["vehicles"][0]["start"] = start
    base_cfg["vehicles"][0]["end"] = end
    Ad, Bd = dynamics.get_discrete_model(base_cfg)
    with gp.Model() as m:
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        x, up, um = model.add_base_lp(m, base_cfg, Ad, Bd)
        m.optimize()
        print("Velocity:", value, "Solver status:", m.Status)
        assert m.Status == expected


def check_thrust_bounds(base_cfg, direction, factor, axis, expected):
    stationary_case(base_cfg)
    u_max = base_cfg["general"]["u_max"]
    Ad, Bd = dynamics.get_discrete_model(base_cfg)
    with gp.Model() as m:
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        x, up, um = model.add_base_lp(m, base_cfg, Ad, Bd)
        key = (0, 0, axis)
        tested, other = (up[key], um[key]) if direction == "plus" else (um[key], up[key])
        m.update()
        # Relax only the opposing variable so zero net thrust is possible.
        other.LB = -GRB.INFINITY
        other.UB = GRB.INFINITY
        m.addConstr(tested == factor * u_max)
        m.addConstr(other == tested)
        m.optimize()
        print("Thrust:", factor * u_max, "Solver status:", m.Status)
        assert m.Status == expected



@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C04a(base_cfg, axis):
    check_position_bounds(base_cfg, 20, GRB.OPTIMAL, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C04b(base_cfg, axis):
    check_position_bounds(base_cfg, 22, GRB.INFEASIBLE, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C05a(base_cfg, axis):
    check_position_bounds(base_cfg, -20, GRB.OPTIMAL, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C05b(base_cfg, axis):
    check_position_bounds(base_cfg, -22, GRB.INFEASIBLE, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C06a(base_cfg, axis):
    check_velocity_bounds(base_cfg, 0.1, GRB.OPTIMAL, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C06b(base_cfg, axis):
    check_velocity_bounds(base_cfg, 0.11, GRB.INFEASIBLE, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C07a(base_cfg, axis):
    check_velocity_bounds(base_cfg, -0.1, GRB.OPTIMAL, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C07b(base_cfg, axis):
    check_velocity_bounds(base_cfg, -0.11, GRB.INFEASIBLE, axis)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C08a(base_cfg, axis):
    check_thrust_bounds(base_cfg, "plus", -0.1, axis, GRB.INFEASIBLE)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C08b(base_cfg, axis):
    check_thrust_bounds(base_cfg, "plus", 1.1, axis, GRB.INFEASIBLE)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C08c(base_cfg, axis):
    check_thrust_bounds(base_cfg, "plus", 0, axis, GRB.OPTIMAL)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C08d(base_cfg, axis):
    check_thrust_bounds(base_cfg, "plus", 1, axis, GRB.OPTIMAL)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C09a(base_cfg, axis):
    check_thrust_bounds(base_cfg, "minus", -0.1, axis, GRB.INFEASIBLE)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C09b(base_cfg, axis):
    check_thrust_bounds(base_cfg, "minus", 1.1, axis, GRB.INFEASIBLE)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C09c(base_cfg, axis):
    check_thrust_bounds(base_cfg, "minus", 0, axis, GRB.OPTIMAL)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_C09d(base_cfg, axis):
    check_thrust_bounds(base_cfg, "minus", 1, axis, GRB.OPTIMAL)
