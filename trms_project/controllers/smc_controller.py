"""
controllers/smc_controller.py — Controlador SMC para TRMS 2-DOF
================================================================
Superficie deslizante:
    s_i = ė_i + λ_i · e_i

Anti-chattering con capa límite:
    sgn(s) → tanh(s/φ)

Ley de control:
    Vp = ff_grav + ξ_pitch · tanh(s_pitch / φ_pitch)
    Vy =           ξ_yaw   · tanh(s_yaw   / φ_yaw  )
"""

import numpy as np
from params import (
    K_pp, m_heli, g, l_cm,
    V_pitch_max, V_pitch_min,
    V_yaw_max,   V_yaw_min,
)


def _saturate(u: np.ndarray) -> np.ndarray:
    return np.array([
        np.clip(u[0], V_pitch_min, V_pitch_max),   # Pitch: 0 a +24 V
        np.clip(u[1], V_yaw_min,   V_yaw_max),     # Yaw: -15 a +15 V  ← CORREGIDO
    ])


class SMCController:
    NAME = "SMC"

    def __init__(
        self,
        lambda_pitch: float = 5.0,
        lambda_yaw:   float = 4.0,
        xi_pitch:     float = 9.0,
        xi_yaw:       float = 7.0,
        phi_pitch:    float = 0.05,
        phi_yaw:      float = 0.05,
    ):
        self.lam = np.array([lambda_pitch, lambda_yaw])
        self.xi  = np.array([xi_pitch,     xi_yaw])
        self.phi = np.array([phi_pitch,    phi_yaw])

    def reset(self) -> None:
        pass

    def compute(self, x: np.ndarray, setpoint: np.ndarray, _dt: float) -> np.ndarray:
        theta, theta_dot, psi, psi_dot = x
        theta_ref, psi_ref = setpoint

        s_pitch = -theta_dot + self.lam[0] * (theta_ref - theta)
        s_yaw   = -psi_dot   + self.lam[1] * (psi_ref   - psi)

        ff = (m_heli * g * l_cm * np.cos(theta_ref)) / K_pp

        Vp = ff + self.xi[0] * np.tanh(s_pitch / self.phi[0])
        Vy =      self.xi[1] * np.tanh(s_yaw   / self.phi[1])

        return _saturate(np.array([Vp, Vy]))

    def get_surfaces(self, x: np.ndarray, setpoint: np.ndarray) -> tuple:
        theta, theta_dot, psi, psi_dot = x
        s_p = -theta_dot + self.lam[0] * (setpoint[0] - theta)
        s_y = -psi_dot   + self.lam[1] * (setpoint[1] - psi)
        return s_p, s_y
