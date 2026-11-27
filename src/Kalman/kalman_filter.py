import numpy as np

class KalmanFilter:
    def __init__(self, initial_state, initial_covariance, transition_matrix, noise_covariance, measurement_matrix, measurement_noise):
        self.state = np.array(initial_state, float).reshape(-1, 1)
        self.covariance = np.array(initial_covariance, float)
        self.F = np.array(transition_matrix, float)
        self.Q = np.array(noise_covariance, float)
        self.H = np.array(measurement_matrix, float)
        self.R = np.array(measurement_noise, float)
        
    def predict(self):
        self.state = self.F @ self.state
        self.covariance = self.F @ self.covariance @ self.F.T + self.Q
        
    def update(self, measurement):
        m = np.array(measurement, float).reshape(-1,1)
        residual = m - self.H @ self.state
        S = self.H @ self.covariance @self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.covariance).T
        self.state = self.state + K @ residual
        I = np.eye(self.covariance.shape[0])
        self.covariance = (I - K @ self.H) @ self.covariance @ (I - K @ self.H).T + K @ self.R @ K.T