from collections import deque


class Metrics:
    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = deque(maxlen=100)
        self.latencies = deque(maxlen=1000)

    def record(self, latency, flagged=False, error=False, *, cancel_prediction=False):
        self.total_predictions += 1
        self.total_errors += int(error)
        if cancel_prediction and not error:
            self.cancel_flags.append(int(flagged))
        self.latencies.append(float(latency))

    def snapshot(self):
        import numpy as np
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_share_last_100": (
                sum(self.cancel_flags) / len(self.cancel_flags)
                if self.cancel_flags
                else 0.0
            ),
            "latency_ms": (
                np.percentile(list(self.latencies), [50, 95, 99]).tolist()
                if self.latencies
                else []
            ),
        }


metrics=Metrics()
