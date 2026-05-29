"""
run_simulation.py — Simulador comparativo TRMS 2-DOF
=====================================================
USO desde la terminal (carpeta del proyecto):

    python run_simulation.py              # corre los 3 controladores
    python run_simulation.py --ctrl PID   # solo PID
    python run_simulation.py --ctrl LQR SMC  # LQR y SMC comparados

SALIDA:
    - Gráfica interactiva matplotlib (4 subplots)
    - Tabla de métricas en consola: RMSE Pitch, RMSE Yaw, T_establecimiento
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from params import (
    X0, DT, T_SIM,
    SETPOINT_PITCH_DEG, SETPOINT_YAW_DEG,
)
from trms_model import rk4_step
from controllers.controller_registry import CONTROLLERS

SETPOINT = np.array([
    np.deg2rad(SETPOINT_PITCH_DEG),
    np.deg2rad(SETPOINT_YAW_DEG),
])


def run_simulation(ctrl_name: str) -> dict:
    ControllerClass = CONTROLLERS[ctrl_name]
    ctrl = ControllerClass()

    if hasattr(ctrl, "setup"):
        ctrl.setup(SETPOINT)

    N = int(T_SIM / DT)
    t = np.arange(N) * DT

    pitch_hist   = np.zeros(N)
    yaw_hist     = np.zeros(N)
    Vp_hist      = np.zeros(N)
    Vy_hist      = np.zeros(N)
    s_pitch_hist = np.zeros(N)
    s_yaw_hist   = np.zeros(N)

    x = X0.copy().astype(float)

    for i in range(N):
        pitch_hist[i] = np.rad2deg(x[0])
        yaw_hist[i]   = np.rad2deg(x[2])

        u = ctrl.compute(x, SETPOINT, DT)
        Vp_hist[i] = u[0]
        Vy_hist[i] = u[1]

        if hasattr(ctrl, "get_surfaces"):
            s_pitch_hist[i], s_yaw_hist[i] = ctrl.get_surfaces(x, SETPOINT)

        x = rk4_step(x, u, DT)

    return {
        "name":    ctrl_name,
        "t":       t,
        "pitch":   pitch_hist,
        "yaw":     yaw_hist,
        "Vp":      Vp_hist,
        "Vy":      Vy_hist,
        "s_pitch": s_pitch_hist,
        "s_yaw":   s_yaw_hist,
    }


def compute_metrics(result: dict) -> dict:
    t     = result["t"]
    pitch = result["pitch"]
    yaw   = result["yaw"]

    sp_p = SETPOINT_PITCH_DEG
    sp_y = SETPOINT_YAW_DEG

    rmse_pitch = np.sqrt(np.mean((pitch - sp_p) ** 2))
    rmse_yaw   = np.sqrt(np.mean((yaw   - sp_y) ** 2))

    band_p = max(0.02 * abs(sp_p), 0.5)
    band_y = max(0.02 * abs(sp_y), 0.5)

    out_p = np.where(np.abs(pitch - sp_p) > band_p)[0]
    out_y = np.where(np.abs(yaw   - sp_y) > band_y)[0]

    ts_p = t[out_p[-1]] if len(out_p) > 0 else 0.0
    ts_y = t[out_y[-1]] if len(out_y) > 0 else 0.0
    t_settle = max(ts_p, ts_y)

    return {"rmse_pitch": rmse_pitch, "rmse_yaw": rmse_yaw, "t_settle": t_settle}


def print_table(results: list) -> None:
    line = "─" * 58
    print(f"\n{line}")
    print(f"  {'Controlador':<12} {'RMSE Pitch (°)':>15} {'RMSE Yaw (°)':>13} {'T_estab (s)':>12}")
    print(line)
    for r in results:
        m = compute_metrics(r)
        print(
            f"  {r['name']:<12}"
            f"  {m['rmse_pitch']:>13.3f}"
            f"  {m['rmse_yaw']:>13.3f}"
            f"  {m['t_settle']:>12.3f}"
        )
    print(f"{line}\n")


PALETTE = {
    "PID": ("#1f77b4", "-"),
    "LQR": ("#2ca02c", "--"),
    "SMC": ("#d62728", "-."),
}


def plot_results(results: list) -> None:
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(
        f"TRMS 2-DOF — Comparativa de controladores\n"
        f"Setpoint: Pitch = {SETPOINT_PITCH_DEG}°  |  Yaw = {SETPOINT_YAW_DEG}°  |  "
        f"T = {T_SIM}s  |  dt = {DT}s",
        fontsize=12,
    )

    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.32)
    ax_pitch = fig.add_subplot(gs[0, 0])
    ax_yaw   = fig.add_subplot(gs[0, 1])
    ax_vp    = fig.add_subplot(gs[1, 0])
    ax_vy    = fig.add_subplot(gs[1, 1])

    for r in results:
        name = r["name"]
        color, ls = PALETTE.get(name, ("gray", "-"))
        t = r["t"]
        ax_pitch.plot(t, r["pitch"], color=color, ls=ls, lw=2.0, label=name)
        ax_yaw.plot(  t, r["yaw"],   color=color, ls=ls, lw=2.0, label=name)
        ax_vp.plot(   t, r["Vp"],    color=color, ls=ls, lw=1.5, label=name)
        ax_vy.plot(   t, r["Vy"],    color=color, ls=ls, lw=1.5, label=name)

    ax_pitch.axhline(SETPOINT_PITCH_DEG, color="k", ls=":", lw=1.2, label=f"SP = {SETPOINT_PITCH_DEG}°")
    ax_yaw.axhline(  SETPOINT_YAW_DEG,   color="k", ls=":", lw=1.2, label=f"SP = {SETPOINT_YAW_DEG}°")

    _fmt(ax_pitch, "Ángulo Pitch [°]",  "Tiempo [s]", "Pitch")
    _fmt(ax_yaw,   "Ángulo Yaw [°]",    "Tiempo [s]", "Yaw")
    _fmt(ax_vp,    "Voltaje Vp [V]",    "Tiempo [s]", "Motor Pitch (Vp)")
    _fmt(ax_vy,    "Voltaje Vy [V]",    "Tiempo [s]", "Motor Yaw (Vy)")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


def _fmt(ax, ylabel, xlabel, title):
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, T_SIM])


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador TRMS 2-DOF")
    parser.add_argument(
        "--ctrl", nargs="+",
        choices=list(CONTROLLERS.keys()),
        default=list(CONTROLLERS.keys()),
        metavar="CTRL",
    )
    args = parser.parse_args()
    selected = args.ctrl

    print(f"\n{'='*58}")
    print(f"  SIMULACIÓN TRMS 2-DOF")
    print(f"  Setpoint → Pitch: {SETPOINT_PITCH_DEG}°  |  Yaw: {SETPOINT_YAW_DEG}°")
    print(f"  Duración: {T_SIM}s  |  dt: {DT}s  |  Pasos: {int(T_SIM/DT)}")
    print(f"  Controladores: {', '.join(selected)}")
    print(f"{'='*58}\n")

    results = []
    for name in selected:
        print(f"  ▶ Simulando {name} ...", end="", flush=True)
        r = run_simulation(name)
        results.append(r)
        print("  ✓")

    print_table(results)
    plot_results(results)


if __name__ == "__main__":
    main()
