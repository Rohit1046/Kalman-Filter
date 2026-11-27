import numpy as np
import matplotlib.pyplot as plt
from kalman import KalmanFilter

dt, steps = 0.1, 200
rng = np.random.default_rng(0)

F = np.array([[1, dt], [0, 1]])
H = np.array([[1, 0]])
Q = np.eye(2) * 0.01
R = np.array([[0.5]])

kalmanFilter = KalmanFilter(transition_matrix=F, noise_covariance=Q, measurement_matrix=H, measurement_noise=R, initial_state=[0, 0], initial_covariance=np.eye(2))

true_pos = 1.0 * dt * np.arange(steps)                 # constant velocity 1.0
meas = true_pos + rng.normal(0, np.sqrt(R[0, 0]), steps)

est = []
for z in meas:
    kalmanFilter.predict()
    kalmanFilter.update(z)
    est.append(kalmanFilter.state[0, 0])

plt.plot(true_pos, label="truth")
plt.plot(meas, ".", alpha=0.4, label="measurements")
plt.plot(est, label="estimate")
plt.legend(); plt.show()