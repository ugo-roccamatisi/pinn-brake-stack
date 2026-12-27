"""
Evaluation of the parametric PINN (sections 4.3 and 6 of the article).

  1. Accuracy on 200 random scenarios against the exact solution, with and
     without the network correction. RMSE is weighted by time over 2 h.
  2. Inverse problem: E, h_lat and h_end from a noisy sensor (3 K, one point
     every 30 s), with 100 noise draws, 3 starting points and bounded least
     squares. The PINN and the exact series are both used as forward models. The
     data come from the finite-volume solver, a third independent code.
  3. Cramer-Rao bound: the best standard deviation that the data allow.

Uses the trained weights brake_stack_pinn_param.pt. The network is evaluated
with numpy only. The full inverse study takes several minutes on CPU; lower
N_DRAWS for a quick look.
"""
import numpy as np
import torch
from scipy.optimize import least_squares
from brake_stack_exact import (A_SEC, CP0, K0, L, M_STACK, PERIM, REFERENCE, RHO, SIGMA_Q, T_AMB,
                               Z_CENTER, Z_END, Z_INT, exact, fd_solve, slowest_rate)

N_SCENARIOS, N_DRAWS, NOISE = 200, 100, 3.0
P_LO = np.array([4.0, 20.0, 20.0, 5.0, 5.0])          # E, t_brake, T_init, h_lat, h_end
P_HI = np.array([25.0, 60.0, 300.0, 40.0, 40.0])


# ---------------------------------------------------------------- parametric PINN (numpy)
class ParametricPINN:
    T_WINDOW, TAU_0, RAMP, N_MODES = 7200.0, 0.001, 0.01, 240
    DT_REF = 25e6 / (M_STACK * CP0)                   # largest braking energy, as in training

    def __init__(self, path='brake_stack_pinn_param.pt'):
        state = {k: v.double().numpy() for k, v in torch.load(path, map_location='cpu').items()}
        self.B = state['B']
        ids = sorted({int(k.split('.')[1]) for k in state if k.startswith('net.')})
        self.layers = [(state[f'net.{i}.weight'].T, state[f'net.{i}.bias']) for i in ids]
        n = np.arange(self.N_MODES)
        self.n_pi = np.pi * n
        g = (np.cos(self.n_pi[None] * Z_INT[:, None] / L).mean(axis=0)
             * np.exp(-0.5 * (self.n_pi * SIGMA_Q / L)**2))
        self.g = np.where(n == 0, 1.0, 2 * g)

    def series(self, p, z, t):
        """Analytic part: insulated ends. z = z/L (nz,), t = t/T_WINDOW (nt,)."""
        energy, t_brake, t_init, h_lat, _ = p
        tb = t_brake / self.T_WINDOW
        s = h_lat * PERIM / A_SEC * self.T_WINDOW / (RHO * CP0)
        rate = self.n_pi**2 * K0 / (RHO * CP0) * self.T_WINDOW / L**2 + s
        q0 = self.T_WINDOW / (RHO * CP0 * self.DT_REF) * 2 * energy * 1e6 / t_brake / (L * A_SEC)
        t = t[:, None]
        u = np.minimum(t, tb)
        e_u, e_t = np.exp(-rate * (t - u)), np.exp(-rate * t)
        i1 = (e_u - e_t) / rate
        i2 = u * e_u / rate - i1 / rate
        modes = q0 * (i1 - i2 / tb) * self.g
        return ((t_init - T_AMB) / self.DT_REF * np.exp(-s * t)
                + modes @ np.cos(self.n_pi[:, None] * z[None]))

    def network(self, p, z, t):
        tau = np.log1p(t / self.TAU_0) / np.log1p(1 / self.TAU_0)
        zz, tt = (a.ravel() for a in np.meshgrid(z, tau))
        f = 2 * np.pi * np.stack([zz, tt], axis=1) @ self.B
        pn = 2 * (np.asarray(p) - P_LO) / (P_HI - P_LO) - 1
        x = np.concatenate([(2 * zz - 1)[:, None], (2 * tt - 1)[:, None], np.sin(f), np.cos(f),
                            np.tile(pn, (len(zz), 1))], axis=1)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return (x @ w + b).reshape(len(t), len(z))

    def predict(self, p, z, t, correction=True):
        """T(t, z) in C. z in m, t in s."""
        z, t = np.atleast_1d(z) / L, np.asarray(t, dtype=float) / self.T_WINDOW
        theta = self.series(p, z, t)
        if correction:
            theta = theta + (1 - np.exp(-t / self.RAMP))[:, None] * self.network(p, z, t)
        return T_AMB + self.DT_REF * theta


# ---------------------------------------------------------------- 1. random scenarios
def random_scenarios(pinn):
    rng = np.random.default_rng(1)
    scenarios = P_LO + (P_HI - P_LO) * rng.random((N_SCENARIOS, 5))
    scenarios[0] = REFERENCE
    z = (np.arange(90) + 0.5) * L / 90
    t = np.r_[np.arange(0, 90, 1.0), np.geomspace(90, 7200, 80)]
    w = np.gradient(t)
    w /= w.sum()
    rmse = lambda e: np.sqrt((w[:, None] * e**2).sum() / len(z))
    rows = []
    for p in scenarios:
        ref, full = exact(p, z, t), pinn.predict(p, z, t)
        rows.append((rmse(full - ref), rmse(pinn.predict(p, z, t, correction=False) - ref),
                     abs(full.max() - ref.max())))
    rows = np.array(rows)
    print(f"RMSE over {N_SCENARIOS} scenarios (K): median | 90th percentile | worst")
    for name, col in (('PINN', 0), ('series only', 1)):
        print(f"  {name:12s}", np.round(np.percentile(rows[:, col], (50, 90, 100)), 1))
    print(f"  largest peak error of the PINN: {rows[:, 2].max():.2f} K")
    return scenarios, rows


# ---------------------------------------------------------------- 2. inverse problem
def full_scenario(x):
    """t_brake and T_init are assumed known."""
    return np.array([x[0], REFERENCE[1], REFERENCE[2], x[1], x[2]])


def inverse_study(pinn, z_sensor, t_sensor):
    z, t, T = fd_solve(REFERENCE)
    rows = np.searchsorted(t, t_sensor - 1e-6)
    clean = np.array([np.interp(z_sensor, z, T[i]) for i in rows])
    models = (('exact', lambda x, ts: exact(full_scenario(x), z_sensor, ts)[:, 0], 1e-4),
              ('PINN', lambda x, ts: pinn.predict(full_scenario(x), z_sensor, ts)[:, 0], 1e-2))
    bounds = (P_LO[[0, 3, 4]], P_HI[[0, 3, 4]])
    results = {}
    starts = ([14.5, 22.5, 22.5], [10, 10, 35.0], [18, 35, 10.0])
    for name, model, step in models:
        for minutes in (5, 20, 120):
            keep = t_sensor <= 60 * minutes
            found = []
            for k in range(N_DRAWS):
                y = clean[keep] + np.random.default_rng(1000 + k).normal(0, NOISE, keep.sum())
                fits = [least_squares(lambda x: (model(x, t_sensor[keep]) - y) / NOISE, x0,
                                      bounds=bounds, x_scale=[1, 5, 5], diff_step=step)
                        for x0 in starts]
                found.append(min(fits, key=lambda r: r.cost).x)
            results[name, minutes] = np.array(found)
            m, s = np.mean(found, axis=0), np.std(found, axis=0)
            print(f"  {name:5s} {minutes:3d} min: E = {m[0]:.2f} +/- {s[0]:.2f} MJ, "
                  f"h_lat = {m[1]:.1f} +/- {s[1]:.2f}, h_end = {m[2]:.1f} +/- {s[2]:.2f}", flush=True)
    return results


# ---------------------------------------------------------------- 3. Cramer-Rao bound
def cramer_rao(z_sensor, t_sensor):
    x0, steps = np.array([12.0, 15.0, 20.0]), np.array([0.01, 0.05, 0.05])
    model = lambda x: exact(full_scenario(x), z_sensor, t_sensor)[:, 0]
    J = np.stack([(model(x0 + d) - model(x0 - d)) / (2 * d.sum()) for d in np.diag(steps)], axis=1)
    rate = lambda x: slowest_rate(x[1], x[2])
    grad = np.array([(rate(x0 + d) - rate(x0 - d)) / (2 * d.sum()) for d in np.diag(steps)])
    for minutes in (5, 20, 120):
        keep = t_sensor <= 60 * minutes
        cov = np.linalg.inv(J[keep].T @ J[keep]) * NOISE**2
        s = np.sqrt(np.diag(cov))
        print(f"  bound {minutes:3d} min: E {s[0]:.2f} MJ, h_lat {s[1]:.1f}, h_end {s[2]:.1f}, "
              f"slowest cooling rate {100 * np.sqrt(grad @ cov @ grad) / rate(x0):.1f} %")


if __name__ == '__main__':
    pinn = ParametricPINN()
    random_scenarios(pinn)
    t_sensor = np.arange(30, 7201.0, 30)
    for name, z_sensor in (('center of the stack', Z_CENTER), ('end disc', Z_END)):
        print(f"\nSensor: {name} (true values: E = 12 MJ, h_lat = 15, h_end = 20)")
        cramer_rao(z_sensor, t_sensor)
        inverse_study(pinn, z_sensor, t_sensor)
