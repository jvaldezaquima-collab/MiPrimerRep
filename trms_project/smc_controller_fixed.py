"""
controllers/smc_controller.py — Controlador SMC para TRMS 2-DOF
================================================================
Superficie deslizante integral (ISMC):
    s_i = ė_i + λ_i · e_i + η_i · ∫e_i dt

El término integral η·∫e elimina el error estacionario causado por
perturbaciones constantes (torque gravitacional residual en Pitch).

Anti-chattering con capa límite:
    sgn(s) → tanh(s/φ)

Ley de control:
    Vp = ff_grav + ξ_pitch · tanh(s_pitch / φ_pitch)
    Vy =           ξ_yaw   · tanh(s_yaw   / φ_yaw  )

Referencia: Raghappriya & Kanthalakshmi (2022), Archives of Control Sciences;
            Ahmed et al. (2010), IEEE VSS Workshop.
"""

import numpy as np
from params import (
    K_pp, m_heli, g, l_cm,
    V_pitch_max, V_pitch_min,
    V_yaw_max,   V_yaw_min,
)


def _saturate(u: np.ndarray) -> np.ndarray:
    return np.array([
        np.clip(u[0], V_pitch_min, V_pitch_max),
        np.clip(u[1], V_yaw_min,   V_yaw_max),
    ])


class SMCController:
    """
    Controlador SMC con superficie integral para TRMS 2-DOF.

    Parámetros
    ----------
    lambda_pitch : pendiente de la superficie Pitch [rad/s]
    lambda_yaw   : pendiente de la superficie Yaw   [rad/s]
    eta_pitch    : ganancia integral Pitch (elimina error estacionario)
    eta_yaw      : ganancia integral Yaw
    xi_pitch     : ganancia de conmutación Pitch [V]
    xi_yaw       : ganancia de conmutación Yaw   [V]
    phi_pitch    : espesor de capa límite Pitch [rad/s]
    phi_yaw      : espesor de capa límite Yaw   [rad/s]
    """

    NAME = "SMC"

    def __init__(
        self,
        lambda_pitch: float = 5.0,
        lambda_yaw:   float = 4.5,
        eta_pitch:    float = 1.5,   # término integral Pitch
        eta_yaw:      float = 1.0,   # término integral Yaw
        xi_pitch:     float = 12.0,
        xi_yaw:       float = 10.0,
        phi_pitch:    float = 0.15,
        phi_yaw:      float = 0.12,
    ):
        self.lam = np.array([lambda_pitch, lambda_yaw])
        self.eta = np.array([eta_pitch,    eta_yaw])
        self.xi  = np.array([xi_pitch,     xi_yaw])
        self.phi = np.array([phi_pitch,    phi_yaw])

        # Estado integral
        self._integral = np.zeros(2)

    def reset(self) -> None:
        self._integral = np.zeros(2)

    def compute(
        self,
        x:        np.ndarray,
        setpoint: np.ndarray,
        dt:       float,
    ) -> np.ndarray:
        theta, theta_dot, psi, psi_dot = x
        theta_ref, psi_ref = setpoint

        # Errores de posición
        e = np.array([theta_ref - theta, psi_ref - psi])

        # Actualizar integral con anti-windup simple
        self._integral += e * dt
        self._integral = np.clip(self._integral, -10.0, 10.0)

        # Superficies deslizantes integrales
        # s = -ẋ + λ·e + η·∫e
        s_pitch = -theta_dot + self.lam[0] * e[0] + self.eta[0] * self._integral[0]
        s_yaw   = -psi_dot   + self.lam[1] * e[1] + self.eta[1] * self._integral[1]

        # Feedforward gravitacional Pitch
        ff = (m_heli * g * l_cm * np.cos(theta_ref)) / K_pp

        # Ley de control con tanh (anti-chattering)
        Vp = ff + self.xi[0] * np.tanh(s_pitch / self.phi[0])
        Vy =      self.xi[1] * np.tanh(s_yaw   / self.phi[1])

        return _saturate(np.array([Vp, Vy]))

    def get_surfaces(
        self,
        x:        np.ndarray,
        setpoint: np.ndarray,
    ) -> tuple:
        """Retorna (s_pitch, s_yaw) para visualización."""
        theta, theta_dot, psi, psi_dot = x
        e = np.array([setpoint[0] - theta, setpoint[1] - psi])
        s_p = -theta_dot + self.lam[0] * e[0] + self.eta[0] * self._integral[0]
        s_y = -psi_dot   + self.lam[1] * e[1] + self.eta[1] * self._integral[1]
        return s_p, s_y
