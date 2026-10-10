import numpy as np
from filterpy.kalman import KalmanFilter

tracker = KalmanFilter(dim_x=4, dim_z=2)
dt = 1.
# time step 1 second
tracker.F = np.array([
[1, dt, 0, 0],
[0, 1, 0, 0],
[0, 0, 1, dt],
[0, 0, 0, 1]])


from scipy.linalg import block_diag
from filterpy.common import Q_discrete_white_noise
q = Q_discrete_white_noise(dim=2, dt=dt, var=0.001)
tracker.Q = block_diag(q, q)

tracker.H = np.array([[1/0.3048, 0, 0,
0],
[0,
0, 1/0.3048, 0]])
tracker.R = np.array([[5., 0],
[0, 5]])

tracker.x = np.array([[0, 0, 0, 0]]).T
tracker.P = np.eye(4) * 500.

Q = Q_discrete_white_noise(dim=2, dt=1., var=2.35)
print(Q)

from filterpy.stats import plot_covariance_ellipse

R_std = 0.35
Q_std = 0.04
def tracker1():
    tracker = KalmanFilter(dim_x=4, dim_z=2)
    dt = 1.0
    tracker.F = np.array([[1, dt, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, dt],
    [0, 0, 0, 1]])
    tracker.u = 0.
    tracker.H = np.array([[1/0.3048, 0, 0, 0],
    [0, 0, 1/0.3048, 0]])
    tracker.R = np.eye(2) * R_std**2
    q = Q_discrete_white_noise(dim=2, dt=dt, var=Q_std**2)
    tracker.Q = block_diag(q, q)
    tracker.x = np.array([[0, 0, 0, 0]]).T
    tracker.P = np.eye(4) * 500.
    return tracker