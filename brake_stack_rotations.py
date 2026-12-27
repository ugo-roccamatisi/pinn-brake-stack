"""
Chained flights (section 5 of the article): how long to wait before takeoff?

One rotation = 10 min taxi-out, flight, landing (first 5 min), 5 min taxi-in, gate.
The full axial field at the end of a segment is the initial state of the next one.

  constant properties : exact modal solution. h_end never changes, so the
                        eigenmodes stay the same and only their decay rates vary.
  k(T), cp(T)         : finite volumes, properties taken at the middle of the step.

The parametric PINN is not used here: its cooling drift would carry over from
one flight to the next (brake_stack_day.py shows that version).
Convection values are indicative.
"""
import copy
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from brake_stack_exact import (A_SEC, ALPHA_CP, ALPHA_K, CP0, K0, L, M_STACK, PERIM, RHO, T_AMB,
                               braking_response, decay_rates, friction_profile, mode_shapes,
                               robin_roots)

H_END, H_GROUND, H_FLIGHT, H_FANS = 20.0, 15.0, 35.0, 40.0      # W/m2K
DT_TAXI = 1.5e6 / (M_STACK * CP0)      # K, taxi braking (1.5 MJ per phase), uniform heating
T_LIMIT = 150.0                        # C, sensor temperature allowed at takeoff


class LinearStack:
    """Constant properties: exact amplitudes of the Robin modes."""

    def __init__(self):
        self.mu = robin_roots(H_END * L / K0)
        self.norm, self.source, self.uniform = mode_shapes(self.mu)
        self.amplitude = np.zeros_like(self.mu)          # starts at T_AMB

    def segment(self, duration, h_lat, energy=0.0, t_brake=40.0, taxi=0.0):
        """Advance by `duration` s. Returns t and the sensor temperature."""
        t = np.linspace(0, duration, 600)[:, None]
        rate = decay_rates(self.mu, h_lat)
        q0 = 2 * energy * 1e6 / t_brake / (M_STACK * CP0)
        decay = np.exp(-rate * t)
        a = (self.amplitude * decay
             + (q0 * braking_response(rate, t, t_brake) * self.source
                + taxi / duration * self.uniform * (1 - decay) / rate) / self.norm)
        self.amplitude = a[-1].copy()
        return t[:, 0], T_AMB + a.sum(axis=1)            # cos(0) = 1 at the center


class NonlinearStack:
    """Temperature-dependent k and cp: Crank-Nicolson finite volumes."""

    def __init__(self, nz=225, alpha_k=ALPHA_K, alpha_cp=ALPHA_CP):
        self.nz, self.dz = nz, L / nz
        self.alpha_k, self.alpha_cp = alpha_k, alpha_cp
        self.profile = friction_profile((np.arange(nz) + 0.5) * self.dz, self.dz)
        self.theta = np.zeros(nz)                        # T - T_AMB

    def _step(self, dt, q, h_lat, theta_mid):
        k = K0 * (1 + self.alpha_k * theta_mid)
        c = RHO * CP0 * (1 + self.alpha_cp * theta_mid) / dt
        cond = 0.5 * (k[1:] + k[:-1]) / self.dz**2
        diag = np.full(self.nz, -h_lat * PERIM / A_SEC)
        diag[:-1] -= cond
        diag[1:] -= cond
        diag[[0, -1]] -= H_END / self.dz
        flux = diag * self.theta
        flux[:-1] += cond * self.theta[1:]
        flux[1:] += cond * self.theta[:-1]
        bands = np.zeros((3, self.nz))
        bands[0, 1:] = bands[2, :-1] = -0.5 * cond
        bands[1] = c - 0.5 * diag
        return solve_banded((1, 1), bands, c * self.theta + 0.5 * flux + q)

    def segment(self, duration, h_lat, energy=0.0, t_brake=40.0, taxi=0.0):
        power = lambda x: 2 * energy * 1e6 / t_brake * (1 - x / t_brake) if x < t_brake else 0.0
        t, times, sensor = 0.0, [0.0], [self.theta[self.nz // 2]]
        while t < duration - 1e-9:
            dt = min(0.1 if energy and t < 90 else 5.0, duration - t)
            q = (0.5 * (power(t) + power(t + dt)) * self.profile / A_SEC
                 + taxi / duration * RHO * CP0)
            guess = self._step(dt, q, h_lat, self.theta)
            self.theta = self._step(dt, q, h_lat, 0.5 * (self.theta + guess))
            t += dt
            times.append(t)
            sensor.append(self.theta[self.nz // 2])
        return np.array(times), T_AMB + np.array(sensor)


def chain(stack, n_flights, energy, flight_min, gate_min=20, t_brake=40.0):
    """Identical rotations. Returns t, sensor T, and (T takeoff, T before landing, peak)."""
    t0, times, temps, summary = 0.0, [], [], []

    def run(duration, h_lat, **kw):
        nonlocal t0
        t, T = stack.segment(duration, h_lat, **kw)
        times.append(t0 + t)
        temps.append(T)
        t0 += duration
        return T

    for _ in range(n_flights):
        takeoff = run(600, H_GROUND, taxi=DT_TAXI)[-1]
        before_landing = run(60 * flight_min, H_FLIGHT)[-1]
        peak = run(300, H_GROUND, energy=energy, t_brake=t_brake).max()
        run(300, H_GROUND, taxi=DT_TAXI)
        run(60 * gate_min, H_GROUND)
        summary.append((takeoff, before_landing, peak))
    return np.concatenate(times), np.concatenate(temps), np.array(summary)


def gate_time(stack, energy, h_gate):
    """Gate time (min) after one landing on cold brakes to take off at T_LIMIT."""
    stack.segment(300, H_GROUND, energy=energy)
    stack.segment(300, H_GROUND, taxi=DT_TAXI)

    def excess(minutes):
        s = copy.deepcopy(stack)
        if minutes > 0:
            s.segment(60 * minutes, h_gate)
        return s.segment(600, H_GROUND, taxi=DT_TAXI)[1][-1] - T_LIMIT

    return 0.0 if excess(0) <= 0 else brentq(excess, 0, 300, xtol=0.05)


if __name__ == '__main__':
    models = (('constant properties', LinearStack, 'tab:blue'),
              ('T-dependent properties', NonlinearStack, 'tab:orange'))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, Stack, color in models:
        for flight in (75, 35):
            t, T, summary = chain(Stack(), 7, energy=13.5, flight_min=flight)
            print(f"\n{name}, {flight} min flights: T takeoff | T before landing | peak (C)")
            print(np.round(summary, 1))
        ax[0].plot(t / 3600, T, color=color, lw=1, label=name)
        energies = np.arange(6, 26)
        for h_gate, style, label in ((H_GROUND, '-', 'no fans'), (H_FANS, '--', 'fans')):
            wait = [gate_time(Stack(), e, h_gate) for e in energies]
            ax[1].plot(energies, wait, style, color=color, label=f'{name}, {label}')
            print(f"gate time, {label}: 12 MJ {wait[6]:.0f} min, 25 MJ {wait[-1]:.0f} min")
    ax[0].axhline(T_LIMIT, color='k', ls='--', lw=0.7)
    ax[0].set(xlabel='time (h)', ylabel='T at the sensor (C)', title='13.5 MJ, 35 min flights')
    ax[1].set(xlabel='E (MJ)', ylabel='gate time (min)', title=f'Gate time to take off at {T_LIMIT:.0f} C')
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()
