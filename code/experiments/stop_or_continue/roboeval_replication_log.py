"""Add the policy's own pre-execution completion score to the archived boundary format."""

import numpy as np

from roboeval_plan_log import BoundaryLog as OriginalLog


class BoundaryLog(OriginalLog):
    def capture(self, step, observation, response, *args, **kwargs):
        super().capture(step, observation, response, *args, **kwargs)
        value = (response.get("values") or {}).get("completion_pred")
        self.rows[-1]["completion_pred"] = float(np.ravel(value)[0]) if value is not None else np.nan
