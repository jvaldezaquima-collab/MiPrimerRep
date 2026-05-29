"""
trms_model.py — Modelo físico TRMS 2-DOF + integrador RK4
===========================================================
Ecuaciones de Euler-Lagrange (Raghappriya & Kanthalakshmi, 2022):

  Pitch:
    J_pitch · θ̈ = Kpp·Vp + Kpy·Vy
                  − Bp·θ̇
                  − m·g·lcm·cos(θ)
                  − m·lcm²·sin(θ)cos(θ)·ψ̇²

  Yaw:
    J_yaw_eff · ψ̈ = Kyp·Vp + Kyy·Vy
                    − By·ψ̇
                    + 2·m·lcm²·sin(θ)cos(θ)·θ̇·ψ̇

  con J_yaw_eff = Jy + m·lcm²·cos²(θ)

Vector de estado:   x = [θ, θ̇, ψ, ψ̇]
Vector de entrada:  u = [Vp, Vy]
"""

import numpy as np
from params import (
    J_pitch, J_yaw, B_pitch, B_yaw,
    K_pp, K_py, K_yp, K_yy,
    m_heli, l_cm, g,
    V_pitch_max, V_pitch_min,
    V_yaw_max,   V_yaw_min,
    DT,
)


def clip_inputs(u: np.ndarray) -> np.ndarray:
    """Saturación de voltaje según límites físicos del hardware."""
    return np.array([
        np.clip(u[0], V_pitch_min, V_pitch_max),   # Pitch: 0 a +24 V
        np.clip(u[1], V_yaw_min,   V_yaw_max),     # Yaw: -15 a +15 V  ← CORREGIDO
    ])


def dynamics(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    theta, theta_dot, psi, psi_dot = x
    Vp, Vy = clip_inputs(u)

    J_yaw_eff       = J_yaw + m_heli * l_cm**2 * np.cos(theta)**2
    grav_torque     = m_heli * g * l_cm * np.cos(theta)
    centrif_torque  = m_heli * l_cm**2 * np.sin(theta) * np.cos(theta) * psi_dot**2
    coriolis_torque = 2 * m_heli * l_cm**2 * np.sin(theta) * np.cos(theta) * theta_dot * psi_dot

    theta_ddot = (
        K_pp * Vp + K_py * Vy
        - B_pitch * theta_dot
        - grav_torque
        - centrif_torque
    ) / J_pitch

    psi_ddot = (
        K_yp * Vp + K_yy * Vy
        - B_yaw * psi_dot
        + coriolis_torque
    ) / J_yaw_eff

    return np.array([theta_dot, theta_ddot, psi_dot, psi_ddot])


def rk4_step(x: np.ndarray, u: np.ndarray, dt: float = DT) -> np.ndarray:
    k1 = dynamics(x,                u)
    k2 = dynamics(x + dt / 2 * k1,  u)
    k3 = dynamics(x + dt / 2 * k2,  u)
    k4 = dynamics(x + dt      * k3,  u)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
