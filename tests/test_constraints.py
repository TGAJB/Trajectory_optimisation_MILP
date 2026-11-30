import pytest
import numpy as np
from src import config, dynamics, model

@pytest.fixture
def base_cfg():
    """
    Return a simple baseline configuration:
    - 2D
    - Double integrator dynamics
    - Single vehicle
    - No obstacles
    - No plume constraints
    """

    cfg = config.get_config(
        path=config.PATH,
        scenario="no_obstacle",
        multi_vehicle=False,
        plumes=False
    )

    return cfg

@pytest.fixture
def solve_model():
    """
    Solve the MILP for a given configuration.
    """

    def solve(cfg):

        Ad, Bd = dynamics.get_discrete_model(cfg)

        result = model.build_and_solve(cfg, Ad, Bd)

        return result

    return solve

# Test 1 – Initial state constraint
def test_base_C01(base_cfg, solve_model):
    # input: nonzero initial position and velocity
    start_state = [1, -2, 0.005, -0.003]
    end_state = [5, 2, 0, 0]
    base_cfg["vehicles"][0]["start"] = start_state
    base_cfg["vehicles"][0]["end"] = end_state
    # output: 
    result = solve_model(base_cfg)

    # test statement
    np.testing.assert_allclose(
        result["X"][0, 0, :],
        start_state,
        atol=1e-6
    )

# Test 2 – Terminal state constraint
def test_base_C02(base_cfg, solve_model):
    # input: nonzero final position and velocity
    start_state = [0, 0, 0, 0]
    end_state = [5, 2, 10, 0]
    base_cfg["vehicles"][0]["start"] = start_state
    base_cfg["vehicles"][0]["end"] = end_state
    # output: 
    result = solve_model(base_cfg)

    # test statement
    np.testing.assert_allclose(
        result["X"][0, -1, :],
        end_state,
        atol=1e-6
    )