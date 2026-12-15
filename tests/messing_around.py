# import pytest
# import numpy as np
# from src import config, dynamics, model

# @pytest.fixture
# def base_config():
#     # 2d, 1 vehicle, no obstacles
#     cfg = config.get_config(path=config.PATH, scenario="no_obstacle", multi_vehicle=False, plumes=False)
#     return cfg

# @pytest.fixture
# def solve_model():
#     def solve(cfg):
#         Ad, Bd = dynamics.get_discrete_model(cfg)
#         result = model.build_and_solve(cfg, Ad, Bd)
#         return result
#     return solve

# # if start and end position are the same, vehicle should not move
# def test_M01(base_config, solve_model):
#     # input
#     base_config["vehicles"][0]["start"] = [0, 0, 0, 0]
#     base_config["vehicles"][0]["end"] = [0, 0, 0, 0]
#     result = solve_model(base_config)

#     assert np.isclose(result["X"].all(), 0)
#     assert np.isclose(result["U"].all(), 0)
#     assert np.isclose(result["fuel"], 0)
#     assert np.isclose(result["delta_v"], 0)
#     assert result["status"] == "optimal"
    
