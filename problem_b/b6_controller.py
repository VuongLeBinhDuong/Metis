import numpy as np
from typing import Tuple


class IntradayPIController:
    """
    Step B6 (Medium Loop - Intraday 15-min): Proportional-Integral (PI) Feedback Controller.
    Track error between cumulative budget usage plan and actual consumption:
      e_k = cum_actual - cum_planned
      m_{k+1} = clip(1.0 - (Kp * e_k + Ki * sum_e), 0.75, 1.25)
    Max step change is constrained to +/- 25%.
    """
    def __init__(self, Kp: float = 0.05, Ki: float = 0.01, min_m: float = 0.75, max_m: float = 1.25):
        self.Kp = Kp
        self.Ki = Ki
        self.min_m = min_m
        self.max_m = max_m
        self.integral_error = 0.0
        self.current_m = 1.0

    def reset(self):
        self.integral_error = 0.0
        self.current_m = 1.0

    def update(self, cum_planned: float, cum_actual: float) -> float:
        """
        Updates controller at 15-min frame boundaries.
        Returns multiplier m_{k+1} bounded in [0.75, 1.25].
        """
        if cum_planned <= 0:
            return 1.0

        # Normalized error
        error = (cum_actual - cum_planned) / cum_planned
        self.integral_error += error

        raw_adj = -(self.Kp * error + self.Ki * self.integral_error)
        target_m = 1.0 + raw_adj

        # Constrain single step change to max +/- 25%
        step_clamped = np.clip(target_m, self.current_m - 0.25, self.current_m + 0.25)
        self.current_m = float(np.clip(step_clamped, self.min_m, self.max_m))

        return self.current_m
