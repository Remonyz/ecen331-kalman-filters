# Multi-dimensional Kalman Filters in Python

ECEN 331 Autonomous Driving Systems final project, Santa Clara University, Fall 2026.

A Kalman filter built from scratch in Python, validated in 1D, 2D, and 3D. The filter tracks position with a constant-velocity model and a noisy position reading at every time step. 3D is position (x, y, z).

## What it does

Runs the same filter in 1D, 2D, and 3D, changing the process noise Q and the measurement noise R to 0.1x, 1x, and 10x their baseline values, and compares mean squared error (MSE) between the real and estimated positions.

Setup: Q = 0.01, R = 0.25, DT = 0.1 s, 500 steps. Velocities are 1.0 m/s in 1D, (1.0, 0.5) in 2D, and (1.0, 0.5, 0.25) in 3D. Headline numbers are averages over seeds 0-9; seed 42 is the single example run shown in the figures.

## Results

Baseline MSE (10-seed averages):

| Dimension | Filter MSE | Filter RMSE | Raw reading MSE |
|---|---|---|---|
| 1D | 0.0413 | 0.2032 | 0.25 |
| 2D | 0.0896 | 0.2994 | 0.50 |
| 3D | 0.1342 | 0.3663 | 0.75 |

Error rises with dimension, and the filter stays far below the raw readings in all three cases. When Q or R moves on its own, MSE is lowest at the baseline, where the filter's Q and R match the real noise, and rises on both sides. When Q and R move together (both x10), MSE stays close to baseline: 0.0405 in 1D.

## Files

- `main.py` — the filter, the Q/R grids for all three dimensions, and all four figures
- `kalman_1d_trajectory.png` — Figure 1: actual vs estimated position in 1D
- `kalman_2d_trajectory.png` — Figure 2: actual vs estimated path in 2D
- `kalman_mse_vs_q.png` — Figure 3: MSE vs Q multiplier in 1D
- `kalman_mse_vs_r.png` — Figure 4: MSE vs R multiplier in 1D

## Run it

```sh
python3 main.py
```

Requires NumPy and Matplotlib.

## Note on how this code was made

I used Muse, Meta's AI assistant, while working on this project. Muse gave me short code snippets for the filter loop and the grid runs. I put the code together myself, ran every experiment myself, and wrote the report in my own words.
