"""
dynamics.py - continuous-time models and zero-order-hold discretisation.

TODO:
    [x] double_integrator(dims, mass): continuous A, B for free space
        (state = [positions, velocities], input = thrust)
    [x] hill_cw(omega, mass, dims): continuous A, B for Hill's / Clohessy-Wiltshire
        equations (x radial, y in-track, z out-of-plane), see Richards eq. (2.4)
        - for dims = 2, use the in-plane (x, y) subset
    [x] discretise_zoh(A, B, dt): exact ZOH via the matrix exponential of
        the augmented matrix [[A, B], [0, 0]] * dt -> (Ad, Bd)
    [x] get_discrete_model(cfg): pick the model from config and return (Ad, Bd)
        (get_continuous_model(cfg) gives the (A, B) it starts from)
    [x] chord_deviation(cfg): how far the true path can bend away from the straight
        line between two steps (margin for inter-sample avoidance)
"""

import numpy as np
from scipy.linalg import expm


def double_integrator(dims, mass):
    """
    Continuous-time free-space model  x_dot = A x + B u.

    State x = [positions..., velocities...]   (length 2 * dims)
    Input u = [thrust per axis...]            (length dims)
    This is Hill's equations (Richards eq. 2.4) with omega = 0.
    """
    if mass <= 0:
        raise ValueError(f"Nonpositive mass: {mass}")

    n_states = 2 * dims
    n_inputs = dims
    identity = np.eye(dims)

    A = np.zeros((n_states, n_states))
    A[:dims, dims:] = identity               # gives the jordan ones in top right

    B = np.zeros((n_states, n_inputs))
    B[dims:, :] = identity / mass            # rows: velocities, columns: thrusts

    return A, B


def hill_cw(omega, mass, dims):
    #see pg25 of the article
    A, B = double_integrator(dims, mass)

    # Indices into the state vector (velocities start after the positions)
    x = 0
    vx, vy = dims, dims + 1 #row these terms have in the matrix

    # Radial acceleration: gravity gradient and Coriolis
    A[vx, x] = 3 * omega**2
    A[vx, vy] = 2 * omega

    # In-track acceleration: Coriolis
    A[vy, vx] = -2 * omega

    # Out-of-plane acceleration: restoring term (3-D only)
    if dims == 3:
        z = 2
        vz = dims + 2
        A[vz, z] = -omega**2

    return A, B

#zero order hold (u_i is held ct. over each step length dt)
def discretise_zoh(A, B, dt):
    n = A.shape[0]
    m = B.shape[1]
    M = np.zeros((n+m,n+m)) #M will house both A and B (shape is passed as one tuple)
    M[:n,:n] = A #A in top left block
    M[:n,n:] = B #B in top right block
    E = expm(M*dt) #exp(Mdt) basically
    Ad = E[:n,:n]
    Bd = E[:n,n:]
    return Ad,Bd #discretized blocks

def get_continuous_model(cfg):
    """Continuous (A, B) for the model chosen in the config (also used by the animation)."""
    general = cfg["general"]
    dims = general["dims"]
    mass = general["mass"]

    if general["dynamics"] == "double_integrator":
        A, B = double_integrator(dims, mass)
    elif general["dynamics"] == "hill":
        A, B = hill_cw(general["omega"], mass, dims)
    else:
        # config.validate() already checks this, but stop here too rather than
        # carrying on with no model
        raise ValueError(f"Unknown dynamics {general['dynamics']!r}")

    return A, B


def get_discrete_model(cfg):
    """Discrete (Ad, Bd) for one time step dt."""
    A, B = get_continuous_model(cfg)
    Ad, Bd = discretise_zoh(A, B, cfg["general"]["dt"])
    return Ad, Bd


def chord_deviation(cfg, n_samples=201):
    """
    How far the true path between two time steps can bend away from the straight
    line (chord) joining the two step positions. One number per axis [m].

    Inside a step the thrust is constant, so the true position at time t is
        p(t) = Phi(t) x_i + Gam(t) u_i                (position rows only)
    and the chord at the same fraction s = t / dt of the step is
        c(t) = (1 - s) x_i + s (Ad x_i + Bd u_i)
    Their difference K(t) [x_i; u_i] is linear in the state and thrust, so its
    largest possible size follows from the bounds |x| <= x_max and |u| <= u_max.

    Double integrator: only the thrust matters, the answer is (u_max / m) dt^2 / 8.
    """
    general = cfg["general"]
    dims = general["dims"]
    dt = general["dt"]
    n_states = 2 * dims

    A, B = get_continuous_model(cfg)
    Ad, Bd = discretise_zoh(A, B, dt)
    bounds = np.concatenate([general["x_max"], [general["u_max"]] * dims])

    worst = np.zeros(dims)
    for t in np.linspace(0.0, dt, n_samples):
        Phi, Gam = discretise_zoh(A, B, t)       # state and thrust effect after time t
        s = t / dt
        K_state = Phi - ((1 - s) * np.eye(n_states) + s * Ad)
        K_thrust = Gam - s * Bd
        K = np.hstack([K_state, K_thrust])[:dims]   # position rows only
        worst = np.maximum(worst, np.abs(K) @ bounds)

    return worst

