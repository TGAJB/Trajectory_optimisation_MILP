# Spacecraft Trajectory Optimisation with MILP

Reproduction and extension of A. Richards, *Trajectory Optimization Using Mixed-Integer Linear Programming* (S.M. thesis, MIT, 2002), which plans fuel-optimal spacecraft trajectories with obstacle avoidance using mixed-integer linear programming.

## Status

- [x] Reproduction of the original method (results match the thesis)
- [ ] Extension: Moving obstacles and detection between timesteps
- [ ] Validation against a nonlinear optimiser

## Usage

```bash
pip install -r requirements.txt
python main.py   # 2D case (config.yaml)
# 3D case: see config_3d.yaml
```

## Structure

- `src/` – MILP formulation and dynamics
- `tests/` – verification tests
