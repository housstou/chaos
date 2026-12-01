"""Système de Lorenz-63 et intégration numérique (RK4)."""
import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT = 0.01
TRANSITOIRE = 1000


def lorenz(s):
    """Dérivée ds/dt ; s a pour dimension (..., 3)."""
    x1, x2, x3 = s[..., 0], s[..., 1], s[..., 2]
    return np.stack([SIGMA * (x2 - x1),
                     x1 * (RHO - x3) - x2,
                     x1 * x2 - BETA * x3], axis=-1)


def pas_rk4(s, dt=DT):
    """Un pas de Runge-Kutta d'ordre 4."""
    k1 = lorenz(s)
    k2 = lorenz(s + dt / 2 * k1)
    k3 = lorenz(s + dt / 2 * k2)
    k4 = lorenz(s + dt * k3)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simuler(n_traj, n_etats, graine, dt=DT, transitoire=TRANSITOIRE):
    """Renvoie un tableau (n_traj, n_etats, 3), sans le régime transitoire."""
    rng = np.random.default_rng(graine)
    s = rng.uniform([-15, -15, 10], [15, 15, 40], size=(n_traj, 3))
    for _ in range(transitoire):
        s = pas_rk4(s, dt)
    traj = np.empty((n_traj, n_etats, 3))
    for t in range(n_etats):
        traj[:, t] = s
        s = pas_rk4(s, dt)
    return traj
