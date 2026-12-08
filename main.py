import numpy as np
import matplotlib.pyplot as plt

DT = 0.1
T = 50.0
N = int(T / DT)  # 500 steps
V = 1.0  # m/s, steady speed
Q = 0.01  # baseline, what the filter believes
R = 0.25  # baseline, what the filter believes
Qsim = 0.01  # truth, how much the real motion wobbles
Rsim = 0.25  # truth, how noisy the real readings are

np.random.seed(42)

x_true = np.zeros(N)
for k in range(1, N):
    x_true[k] = x_true[k - 1] + V * DT + np.sqrt(Qsim) * np.random.randn()

z = x_true + np.sqrt(Rsim) * np.random.randn(N)

x_hat = 0.0
P = 1.0
x_est = np.zeros(N)

for k in range(N):
    x_hat = x_hat + V * DT
    P = P + Q
    K = P / (P + R)
    x_hat = x_hat + K * (z[k] - x_hat)
    P = (1 - K) * P
    x_est[k] = x_hat

mse = np.mean((x_est - x_true) ** 2)
print("MSE:", mse)

def run_filter(Q, R, seed):
    np.random.seed(seed)
    x_true = np.zeros(N)
    for k in range(1, N):
        x_true[k] = x_true[k - 1] + V * DT + np.sqrt(Qsim) * np.random.randn()
    z = x_true + np.sqrt(Rsim) * np.random.randn(N)
    x_hat = 0.0
    P = 1.0
    x_est = np.zeros(N)
    for k in range(N):
        x_hat = x_hat + V * DT
        P = P + Q
        K = P / (P + R)
        x_hat = x_hat + K * (z[k] - x_hat)
        P = (1 - K) * P
        x_est[k] = x_hat
    return np.mean((x_est - x_true) ** 2)

for q_mult in [0.1, 1.0, 10.0]:
    for r_mult in [0.1, 1.0, 10.0]:
        mses = [run_filter(Q * q_mult, R * r_mult, seed) for seed in range(10)]
        print("Q x", q_mult, "R x", r_mult, "MSE:", np.mean(mses))

plt.plot(x_true, label="true")
plt.plot(x_est, label="estimated")
plt.legend()
plt.savefig("kalman_1d_trajectory.png")

def run_filter_nd(dim, V, Q, R, seed):
    np.random.seed(seed)
    I = np.eye(dim)
    x_true = np.zeros((N, dim))
    for k in range(1, N):
        x_true[k] = x_true[k - 1] + V * DT + np.sqrt(Qsim) * np.random.randn(dim)
    z = x_true + np.sqrt(Rsim) * np.random.randn(N, dim)
    x_hat = np.zeros(dim)
    P = np.eye(dim)
    x_est = np.zeros((N, dim))
    for k in range(N):
        x_hat = x_hat + V * DT
        P = P + Q * I
        S = P + R * I
        K = P @ np.linalg.inv(S)
        x_hat = x_hat + K @ (z[k] - x_hat)
        P = (I - K) @ P
        x_est[k] = x_hat
    mse = np.mean(np.sum((x_est - x_true) ** 2, axis=1))
    return mse, x_true, x_est

cases = [
    (1, np.array([1.0])),
    (2, np.array([1.0, 0.5])),
    (3, np.array([1.0, 0.5, 0.25])),
]

for dim, V in cases:
    for q_mult in [0.1, 1.0, 10.0]:
        for r_mult in [0.1, 1.0, 10.0]:
            mses = [run_filter_nd(dim, V, Q * q_mult, R * r_mult, seed)[0] for seed in range(10)]
            print("dim", dim, "Q x", q_mult, "R x", r_mult, "MSE:", np.mean(mses))

plt.figure()
mse, x_true, x_est = run_filter_nd(2, np.array([1.0, 0.5]), Q, R, 42)
plt.plot(x_true[:, 0], x_true[:, 1], label="true")
plt.plot(x_est[:, 0], x_est[:, 1], label="estimated")
plt.legend()
plt.savefig("kalman_2d_trajectory.png")

q_curve = []
r_curve = []
for q_mult in [0.1, 1.0, 10.0]:
    mses = [run_filter_nd(1, np.array([1.0]), Q * q_mult, R, seed)[0] for seed in range(10)]
    q_curve.append(np.mean(mses))
for r_mult in [0.1, 1.0, 10.0]:
    mses = [run_filter_nd(1, np.array([1.0]), Q, R * r_mult, seed)[0] for seed in range(10)]
    r_curve.append(np.mean(mses))
plt.figure()
plt.plot([0.1, 1.0, 10.0], q_curve, marker="o")
plt.xlabel("Q multiplier")
plt.ylabel("MSE")
plt.savefig("kalman_mse_vs_q.png")
plt.figure()
plt.plot([0.1, 1.0, 10.0], r_curve, marker="o")
plt.xlabel("R multiplier")
plt.ylabel("MSE")
plt.savefig("kalman_mse_vs_r.png")
