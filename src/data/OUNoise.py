import numpy as np

class OUSimulatedSmoothActuatorNoise:

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=float)
        self.theta = np.array([2.5, 3.5])
        self.sigma = np.array([0.11, 0.07])

    def step(self, dt: float) -> np.ndarray:
        shock = self.rng.normal(0.0, 1.0, size=2)
        self.state += -self.theta * self.state * dt + self.sigma * np.sqrt(dt) * shock
        return self.state

    def reset(self):
        self.state[:] = 0.0