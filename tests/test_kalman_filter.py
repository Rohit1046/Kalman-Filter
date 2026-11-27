import numpy as np
from kalman import KalmanFilter


def make_cv():
    dt = 0.1
    return KalmanFilter(
        transition_matrix=[[1, dt], [0, 1]], measurement_matrix=[[1, 0]],
        noise_covariance=np.eye(2) * 0.01, measurement_noise=[[0.5]],
        initial_state=[0, 0], initial_covariance=np.eye(2),
    )


def test_covariance_shrinks_with_measurements():
    kf = make_cv()
    p0 = np.trace(kf.covariance)
    for _ in range(50):
        kf.predict()
        kf.update([0.0])
    assert np.trace(kf.covariance) < p0


def test_covariance_stays_symmetric_psd():
    kf = make_cv()
    for z in np.random.default_rng(1).normal(size=100):
        kf.predict()
        kf.update([z])
    assert np.allclose(kf.covariance, kf.covariance.T)
    assert np.all(np.linalg.eigvalsh(kf.covariance) > -1e-9)


def test_converges_to_constant_state():
    kf = KalmanFilter(transition_matrix=[[1]], measurement_matrix=[[1]], noise_covariance=[[1e-5]], measurement_noise=[[1.0]], initial_state=[0], initial_covariance=[[10]])
    rng = np.random.default_rng(2)
    for z in 5.0 + rng.normal(0, 1, 500):
        kf.predict()
        kf.update([z])
    assert abs(kf.state[0, 0] - 5.0) < 0.2