"""
controllers/pid_controller.py — Controlador PID para TRMS 2-DOF
================================================================
Ley de control:
    u(t) = Kp·e(t) + Ki·∫e(t)dt + Kd·ė(t)

Feedforward gravitacional en Pitch:
    Vp_ff = (m·g·lcm·cos(θ_ref)) / Kpp

Anti-windup: clamping del integrador cuando la salida satura.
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


class PIDController:
    NAME = "PID"

    def __init__(
        self,
        Kp_pitch: float = 8.0,
        Ki_pitch: float = 0.8,
        Kd_pitch: float = 2.5,
        Kp_yaw:   float = 6.0,
        Ki_yaw:   float = 0.5,
        Kd_yaw:   float = 2.0,
    ):
        self.Kp = np.array([Kp_pitch, Kp_yaw])
        self.Ki = np.array([Ki_pitch, Ki_yaw])
        self.Kd = np.array([Kd_pitch, Kd_yaw])
        self._integral   = np.zeros(2)
        self._prev_error = None

    def reset(self) -> None:
        self._integral   = np.zeros(2)
        self._prev_error = None

    def compute(self, x: np.ndarray, setpoint: np.ndarray, dt: float) -> np.ndarray:
        theta, theta_dot, psi, psi_dot = x
        theta_ref, psi_ref = setpoint

        e     = np.array([theta_ref - theta, psi_ref - psi])
        e_dot = np.array([-theta_dot, -psi_dot])

        integral_prev = self._integral.copy()
        self._integral += e * dt

        u_raw = self.Kp * e + self.Ki * self._integral + self.Kd * e_dot

        # Feedforward gravitacional Pitch
        u_raw[0] += (m_heli * g * l_cm * np.cos(theta_ref)) / K_pp

        # Anti-windup
        u_sat = _saturate(u_raw)
        for i in range(2):
            if u_raw[i] != u_sat[i]:
                self._integral[i] = integral_prev[i]

        return u_sat
