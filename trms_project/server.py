"""
server.py — Backend en tiempo real para el simulador TRMS 2-DOF
================================================================
Ejecutar desde trms_project/:
    uvicorn server:app --port 8000 --reload

Abrir navegador: http://localhost:8000
"""
import asyncio
import json
import time
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from params import DT, SETPOINT_PITCH_DEG, SETPOINT_YAW_DEG, X0
from trms_model import rk4_step
from controllers.controller_registry import CONTROLLERS

app = FastAPI()


class SimEngine:
    """Estado y lógica de la simulación en tiempo real."""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.ctrl_name = "PID"
        self.reset()

    def reset(self):
        self.x = X0.copy().astype(float)
        self.t = 0.0
        self.u = np.zeros(2)
        self.setpoint = np.array([
            np.deg2rad(SETPOINT_PITCH_DEG),
            np.deg2rad(SETPOINT_YAW_DEG),
        ])
        self.paused = False
        self._init_ctrl(self.ctrl_name)

    def _init_ctrl(self, name: str):
        if name not in CONTROLLERS:
            return
        self.ctrl_name = name
        self.ctrl = CONTROLLERS[name]()
        if hasattr(self.ctrl, "setup"):
            self.ctrl.setup(self.setpoint)

    def handle(self, msg: dict):
        kind = msg.get("type", "")
        if kind == "set_controller":
            self._init_ctrl(msg["controller"])
        elif kind == "setpoint":
            self.setpoint = np.array([
                np.deg2rad(float(msg["pitch_deg"])),
                np.deg2rad(float(msg["yaw_deg"])),
            ])
            if hasattr(self.ctrl, "setup"):
                self.ctrl.setup(self.setpoint)
        elif kind == "perturb":
            axis = msg.get("axis", "pitch")
            kick = float(msg.get("kick", 1.0))
            idx = 1 if axis == "pitch" else 3
            self.x[idx] += kick
        elif kind == "reset":
            self.reset()
        elif kind == "pause":
            self.paused = not self.paused

    def step(self) -> dict:
        if not self.paused:
            self.u = self.ctrl.compute(self.x, self.setpoint, DT)
            self.x = rk4_step(self.x, self.u, DT)

            # Limitar Pitch a rango físico
            self.x[0] = np.clip(self.x[0], np.deg2rad(-85), np.deg2rad(85))

            # Yaw: envolvente circular pero acotada para evitar divergencia
            # Se mantiene en (-π, π] en lugar de (0, 2π) para que el
            # controlador siempre vea el error en la dirección más corta
            psi = self.x[2]
            self.x[2] = (psi + np.pi) % (2 * np.pi) - np.pi

            self.t += DT

        s_p = s_y = 0.0
        if hasattr(self.ctrl, "get_surfaces"):
            s_p, s_y = self.ctrl.get_surfaces(self.x, self.setpoint)

        return {
            "t":         round(self.t, 3),
            "theta_deg": round(float(np.rad2deg(self.x[0])), 3),
            "theta_dot": round(float(self.x[1]), 4),
            "psi_deg":   round(float(np.rad2deg(self.x[2])), 3),
            "psi_dot":   round(float(self.x[3]), 4),
            "Vp":        round(float(self.u[0]), 3),
            "Vy":        round(float(self.u[1]), 3),
            "s_pitch":   round(float(s_p), 4),
            "s_yaw":     round(float(s_y), 4),
            "ctrl":      self.ctrl_name,
            "sp_pitch":  round(float(np.rad2deg(self.setpoint[0])), 1),
            "sp_yaw":    round(float(np.rad2deg(self.setpoint[1])), 1),
            "paused":    self.paused,
        }


sim = SimEngine()


@app.websocket("/ws")
async def ws_handler(ws: WebSocket):
    await ws.accept()
    sim.clients.add(ws)
    try:
        while True:
            raw = await ws.receive_text()
            try:
                sim.handle(json.loads(raw))
            except (json.JSONDecodeError, KeyError):
                pass
    except (WebSocketDisconnect, Exception):
        sim.clients.discard(ws)


async def sim_loop():
    """Simula a 50 Hz; transmite a clientes cada 3 pasos (~16.7 Hz)."""
    next_tick = time.monotonic()
    bc_tick = 0
    while True:
        payload = json.dumps(sim.step())
        bc_tick += 1
        if bc_tick >= 3:
            bc_tick = 0
            dead: set[WebSocket] = set()
            for ws in list(sim.clients):
                try:
                    await ws.send_text(payload)
                except Exception:
                    dead.add(ws)
            sim.clients -= dead

        next_tick += DT
        sleep_t = next_tick - time.monotonic()
        if sleep_t > 0:
            await asyncio.sleep(sleep_t)


@app.on_event("startup")
async def startup():
    asyncio.create_task(sim_loop())


app.mount("/", StaticFiles(directory="web", html=True), name="web")
