"""
Exact solution and finite-volume solver shared by the evaluation scripts.

Constant properties: the problem is linear and symmetric, so the temperature
expands on the Robin eigenfunctions cos[mu_n (z/L - 1/2)], where
    mu_n tan(mu_n / 2) = Bi,   Bi = h_end L / K0.
Each amplitude is known in closed form for a triangular braking power.

Temperature-dependent properties: finite volumes, Crank-Nicolson, with
    k(T) = K0 (1 - 4e-4 (T - T_amb)),   cp(T) = CP0 (1 + 8e-4 (T - T_amb)).

A scenario is p = (E [MJ], t_brake [s], T_init [C], h_lat, h_end [W/m2K]).
Run this file to compare the two solutions.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------------------------------------------------------------- constants
N_DISC, E_DISC = 9, 0.025
L = N_DISC * E_DISC
R_EXT, R_INT = 0.20, 0.12
A_SEC = np.pi * (R_EXT**2 - R_INT**2)
PERIM = 2 * np.pi * (R_EXT + R_INT)
RHO, K0, CP0 = 1750.0, 15.0, 1000.0
ALPHA = K0 / (RHO * CP0)
M_STACK = RHO * A_SEC * L
T_AMB = 20.0                                       # C
SIGMA_Q = 2.0e-3                                   # width of the friction sources, m
Z_INT = np.arange(1, N_DISC) * E_DISC              # friction interfaces
ALPHA_K, ALPHA_CP = -4e-4, 8e-4                    # 1/K
Z_CENTER, Z_END = 4.5 * E_DISC, 0.5 * E_DISC       # sensor: middle of the stack / first disc
REFERENCE = (12.0, 40.0, 20.0, 15.0, 20.0)


# ---------------------------------------------------------------- exact solution
def robin_roots(biot, n_modes=120):
    """Roots of mu tan(mu/2) = biot, one per interval [2 n pi, (2n+1) pi], by bisection."""
    n = np.arange(n_modes)
    lo = 2 * np.pi * n + 1e-9
    hi = lo + np.pi - 2e-9
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = mid * np.sin(mid / 2) < biot * np.cos(mid / 2)
        below = np.where(n % 2 == 0, below, ~below)     # sin and cos change sign for odd n
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def decay_rates(mu, h_lat):
    """Decay rate of each mode, 1/s."""
    return ALPHA * mu**2 / L**2 + h_lat * PERIM / (A_SEC * RHO * CP0)


def slowest_rate(h_lat, h_end):
    return decay_rates(robin_roots(h_end * L / K0, 1), h_lat)[0]


def mode_shapes(mu):
    """Norm, projection of the 8 friction sources, projection of a uniform field."""
    norm = 0.5 + np.sin(mu) / (2 * mu)
    source = (np.cos(mu[None] * (Z_INT[:, None] / L - 0.5)).mean(axis=0)
              * np.exp(-0.5 * (mu * SIGMA_Q / L)**2))
    uniform = 2 * np.sin(mu / 2) / mu
    return norm, source, uniform


def braking_response(rate, t, t_brake):
    """Response of a mode of given decay rate to the power profile (1 - t/t_brake)."""
    u = np.minimum(t, t_brake)
    e_u, e_t = np.exp(-rate * (t - u)), np.exp(-rate * t)
    i1 = (e_u - e_t) / rate
    i2 = u * e_u / rate - i1 / rate
    return i1 - i2 / t_brake


def exact(p, z, t):
    """T(t, z) in C, constant properties. z in m, t in s."""
    energy, t_brake, t_init, h_lat, h_end = p
    t = np.asarray(t, dtype=float)[:, None]
    z = np.atleast_1d(z) / L
    mu = robin_roots(h_end * L / K0)
    rate = decay_rates(mu, h_lat)
    norm, source, uniform = mode_shapes(mu)
    q0 = 2 * energy * 1e6 / t_brake / (M_STACK * CP0)                    # K/s at t = 0
    amplitude = (q0 * braking_response(rate, t, t_brake) * source
                 + (t_init - T_AMB) * uniform * np.exp(-rate * t)) / norm
    return T_AMB + amplitude @ np.cos(mu[:, None] * (z[None] - 0.5))


# ---------------------------------------------------------------- finite volumes
def friction_profile(z, dz):
    """Axial profile of the 8 sources, of integral 1 over the stack."""
    profile = np.zeros_like(z)
    for zi in Z_INT:
        g = np.exp(-0.5 * ((z - zi) / SIGMA_Q)**2)
        profile += g / (g.sum() * dz)
    return profile / len(Z_INT)


def fd_solve(p, t_end=7200.0, nz=450, dt_brake=0.1, dt_cool=5.0):
    """Constant properties. Returns z, t, T(t, z) in C. Independent from exact()."""
    energy, t_brake, t_init, h_lat, h_end = p
    dz = L / nz
    z = (np.arange(nz) + 0.5) * dz
    profile = friction_profile(z, dz)
    t = np.r_[np.arange(0, 90.0, dt_brake), np.arange(90.0, t_end + 1e-9, dt_cool)]
    power = lambda x: 2 * energy * 1e6 / t_brake * (1 - x / t_brake) if x < t_brake else 0.0

    cond = np.full(nz - 1, K0 / dz**2)
    diag = np.full(nz, -h_lat * PERIM / A_SEC)
    diag[:-1] -= cond
    diag[1:] -= cond
    diag[[0, -1]] -= h_end / dz
    operator = sp.diags([cond, diag, cond], [-1, 0, 1], format='csc')
    mass = sp.identity(nz, format='csc') * RHO * CP0

    out = np.empty((len(t), nz))
    out[0] = theta = np.full(nz, t_init - T_AMB)
    factorized = {}
    for n in range(1, len(t)):
        dt = round(t[n] - t[n - 1], 6)
        if dt not in factorized:
            factorized[dt] = (spla.splu((mass - 0.5 * dt * operator).tocsc()),
                              (mass + 0.5 * dt * operator).tocsr())
        lhs, rhs = factorized[dt]
        q = 0.5 * (power(t[n - 1]) + power(t[n])) * profile / A_SEC
        theta = lhs.solve(rhs @ theta + dt * q)
        out[n] = theta
    return z, t, T_AMB + out


if __name__ == '__main__':
    for nz in (450, 900):
        z, t, T = fd_solve(REFERENCE, nz=nz)
        X = exact(REFERENCE, z, t)
        print(f"{nz} cells: max |FV - exact| = {abs(T - X).max():.3f} K")
    print(f"peak {X.max():.0f} C, sensor peak {X[:, len(z) // 2].max():.0f} C, "
          f"slowest time constant {1 / slowest_rate(15, 20) / 60:.0f} min")
