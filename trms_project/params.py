"""
params.py — Parámetros físicos del sistema TRMS 2-DOF
=======================================================
Fuentes:
  [1] Raghappriya & Kanthalakshmi (2022), Archives of Control Sciences
  [2] Fellag & Belhocine (2024), Studies in Engineering and Exact Sciences
  [3] Li et al. (2024), Journal of Vibration and Control

Convención de nombres:
  - Pitch (θ): eje de elevación, motor principal (front)
  - Yaw  (ψ): eje de rotación horizontal, motor de cola (rear)
"""

import numpy as np

# ─────────────────────────────────────────────
# PARÁMETROS FÍSICOS DEL SISTEMA
# ─────────────────────────────────────────────

# Momentos de inercia [kg·m²]
J_pitch = 0.0384
J_yaw   = 0.0432

# Amortiguamiento viscoso [N·m·s/rad]
B_pitch = 0.800
B_yaw   = 0.318

# Constantes de empuje [N·m/V]
K_pp = 0.204            # Torque en Pitch por motor Pitch
K_py = 0.0068           # Torque en Pitch por motor Yaw (cross-coupling)
K_yp = 0.0219           # Torque en Yaw   por motor Pitch (cross-coupling)
K_yy = 0.0572           # Torque en Yaw   por motor Yaw  — CORREGIDO: era 0.0072

# Parámetros del helicóptero
m_heli = 1.3872
l_cm   = 0.186
g      = 9.81

# Límites de voltaje [V]
V_pitch_max =  24.0
V_pitch_min =   0.0     # Pitch unidireccional
V_yaw_max   =  15.0
V_yaw_min   = -15.0     # Yaw bidireccional — CORREGIDO: era 0.0

# Retrocompatibilidad (código legacy que usa V_min)
V_min = V_pitch_min

# Setpoints de referencia
SETPOINT_PITCH_DEG = 20.0
SETPOINT_YAW_DEG   = 30.0

# Condición inicial [θ, θ̇, ψ, ψ̇]
X0 = np.array([0.0, 0.0, 0.0, 0.0])

# ─────────────────────────────────────────────
# PARÁMETROS DE SIMULACIÓN
# ─────────────────────────────────────────────
T_SIM = 15.0
DT    = 0.02
