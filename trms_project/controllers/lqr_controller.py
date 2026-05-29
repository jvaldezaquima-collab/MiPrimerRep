"""
controllers/lqr_controller.py — Controlador LQR para TRMS 2-DOF
================================================================
Minimiza J = ∫₀^∞ [ xᵀQx + uᵀRu ] dt
Ganancia: K = R⁻¹BᵀP  donde P resuelve la ARE.
Ley de control: u = u_eq − K·(x − x_eq)
"""

import numpy as np
from scipy.linalg import solve_continuous_are
from params import (
    J_pitch, J_yaw, B_pitch, B_yaw,
    K_pp, K_py, K_yp, K_yy,
    m_heli, l_cm, g,
    V_pitch_max, V_pitch_min,
    V_yaw_max,   V_yaw_min,
)


def _saturate(u: np.ndarray) -> np.ndarray:
    return np.array([
        np.clip(u[0], V_pitch_min, V_pitch_max),   # Pitch: 0 a +24 V
        np.clip(u[1], V_yaw_min,   V_yaw_max),     # Yaw: -15 a +15 V  ← CORREGIDO
    ])


class LQRController:
    NAME = "LQR"

    def __init__(self, Q: np.ndarray = None, R: np.ndarray = None):
        self.Q = Q if Q is not None else np.diag([150.0, 1.0, 100.0, 1.0])
        self.R = R if R is not None else np.diag([0.05, 0.05])
        self._K    = None
        self._x_eq = None
        self._u_eq = None

    def _build_linear_model(self, theta_ref: float):
        a1 = (m_heli * g * l_cm * np.sin(theta_ref)) / J_pitch

        A = np.array([
            [0.0,  1.0,              0.0,  0.0],
            [a1,  -B_pitch / J_pitch, 0.0,  0.0],
            [0.0,  0.0,              0.0,  1.0],
            [0.0,  0.0,              0.0, -B_yaw / J_yaw],
        ])

        B = np.array([
            [0.0,            0.0           ],
            [K_pp / J_pitch, K_py / J_pitch],
            [0.0,            0.0           ],
            [K_yp / J_yaw,   K_yy / J_yaw ],
        ])

        u_eq_pitch = float(np.clip(
            (m_heli * g * l_cm * np.cos(theta_ref)) / K_pp,
            V_pitch_min, V_pitch_max
        ))
        u_eq = np.array([u_eq_pitch, 0.0])
        return A, B, u_eq

    def setup(self, setpoint: np.ndarray) -> None:
        theta_ref, psi_ref = setpoint
        A, B, u_eq = self._build_linear_model(theta_ref)
        P = solve_continuous_are(A, B, self.Q, self.R)
        self._K    = np.linalg.inv(self.R) @ B.T @ P
        self._u_eq = u_eq
        self._x_eq = np.array([theta_ref, 0.0, psi_ref, 0.0])

    def reset(self) -> None:
        pass

    def compute(self, x: np.ndarray, setpoint: np.ndarray, dt: float) -> np.ndarray:
        if self._K is None:
            self.setup(setpoint)
        delta_x = x - self._x_eq
        u = self._u_eq - self._K @ delta_x
        return _saturate(u)
