# controllers/controller_registry.py
from controllers.pid_controller import PIDController
from controllers.lqr_controller import LQRController
from controllers.smc_controller import SMCController

CONTROLLERS = {
    "PID": PIDController,
    "LQR": LQRController,
    "SMC": SMCController,
}
