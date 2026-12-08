# Final-stage results (paste-ready)
J = expert-derived balanced objective (lower is better): 1·wl, 0.25·cross, 0.5·loop_sw, 1·decap, 0.25·density, 0.5·io.
11 train, 2 validation and 4 unseen test boards; 3 seeds; 500k PPO steps per run. 'single' = one deterministic layout; 'best of 32' = best of the deterministic layout and 32 sampled layouts. No SA polishing is applied to the policies.

## Table 1. Mean J per split (mean ± std over 3 seeds) and time per board

| Method | train | validate | test | all 17 | time / board (s) |
|---|---|---|---|---|---|
| GNN-PPO, single | 0.915 ± 0.034 | 0.947 ± 0.016 | 1.159 ± 0.046 | 0.976 | 0.9 |
| GNN-PPO, best of 32 | 0.774 ± 0.005 | 0.766 ± 0.008 | 0.971 ± 0.014 | 0.820 | 30.2 |
| PPO, single | 0.960 ± 0.027 | 0.913 ± 0.047 | 1.226 ± 0.101 | 1.017 | 1.2 |
| PPO, best of 32 | 0.776 ± 0.009 | 0.778 ± 0.002 | 0.971 ± 0.050 | 0.822 | 41.4 |
| GNN-A2C, single | 0.998 ± 0.041 | 0.961 ± 0.033 | 1.165 ± 0.055 | 1.033 | 1.7 |
| GNN-A2C, best of 32 | 0.794 ± 0.006 | 0.828 ± 0.017 | 0.965 ± 0.039 | 0.838 | 55.7 |
| A2C, single | 0.974 ± 0.009 | 0.970 ± 0.039 | 1.208 ± 0.059 | 1.029 | 1.2 |
| A2C, best of 32 | 0.799 ± 0.011 | 0.808 ± 0.032 | 0.990 ± 0.022 | 0.845 | 36.4 |
| GNN-PPO (no hints), single | 2.075 ± 0.268 | 1.408 ± 0.270 | 2.031 ± 0.436 | 1.986 | 1.1 |
| GNN-PPO (no hints), best of 32 | 1.299 ± 0.014 | 1.028 ± 0.058 | 1.198 ± 0.067 | 1.244 | 35.5 |
| PPO (no hints), single | 1.952 ± 0.053 | 1.552 ± 0.126 | 1.933 ± 0.306 | 1.901 | 1.2 |
| PPO (no hints), best of 32 | 1.232 ± 0.025 | 1.048 ± 0.067 | 1.215 ± 0.037 | 1.206 | 40.4 |
| SA-1k | 1.038 ± 0.003 | 0.956 ± 0.038 | 1.062 ± 0.014 | 1.034 | 16.9 |
| SA-5k | 0.981 ± 0.033 | 0.889 ± 0.046 | 1.018 ± 0.019 | 0.979 | 81.3 |
| SA-20k | 0.641 ± 0.011 | 0.709 ± 0.020 | 0.868 ± 0.033 | 0.703 | 320.9 |
| Human | 0.994 | 1.060 | 1.380 | 1.106 | – |
| Random | 2.804 ± 0.355 | 1.464 ± 0.233 | 2.015 ± 0.233 | 2.461 | – |

## Table 2. J per board (mean over seeds)

| Board | split | GNN-PPO, single | GNN-PPO, best of 32 | PPO, single | PPO, best of 32 | GNN-A2C, best of 32 | A2C, best of 32 | SA-1k | SA-5k | SA-20k | Human | Random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buck28 | train | 0.762 | 0.641 | 0.794 | 0.653 | 0.650 | 0.654 | 0.704 | 0.699 | 0.640 | 2.350 | 1.255 |
| boost | train | 1.053 | 1.000 | 1.272 | 1.042 | 1.065 | 0.999 | 1.248 | 1.248 | 0.870 | – | 2.646 |
| flyback | train | 0.733 | 0.658 | 0.839 | 0.675 | 0.675 | 0.684 | 0.798 | 0.798 | 0.557 | – | 2.336 |
| stm32 | train | 1.134 | 0.925 | 1.172 | 0.933 | 0.963 | 0.951 | 1.305 | 1.203 | 0.807 | 0.918 | 2.425 |
| stimulator | train | 1.025 | 0.741 | 1.022 | 0.708 | 0.735 | 0.713 | 1.268 | 1.268 | 0.696 | 0.899 | 11.808 |
| anavi_flex | train | 0.849 | 0.694 | 0.839 | 0.701 | 0.720 | 0.752 | 0.979 | 0.885 | 0.504 | 0.934 | 1.511 |
| anavi_infrared | train | 0.752 | 0.674 | 0.768 | 0.675 | 0.684 | 0.693 | 0.808 | 0.715 | 0.597 | 0.947 | 1.405 |
| nucleo2usb | train | 1.107 | 0.966 | 1.053 | 0.962 | 1.024 | 0.986 | 1.227 | 1.064 | 0.769 | 1.028 | 1.783 |
| nuco_v | train | 0.964 | 0.769 | 0.950 | 0.813 | 0.793 | 0.814 | 1.146 | 1.029 | 0.537 | 0.587 | 1.832 |
| ilda_dac | train | 0.818 | 0.725 | 0.920 | 0.678 | 0.695 | 0.771 | 0.835 | 0.835 | 0.465 | 0.567 | 2.257 |
| open_smartwatch | train | 0.866 | 0.725 | 0.928 | 0.701 | 0.733 | 0.768 | 1.101 | 1.047 | 0.612 | 0.717 | 1.590 |
| anavi_light | validate | 1.055 | 0.845 | 1.040 | 0.885 | 0.922 | 0.903 | 1.027 | 1.016 | 0.748 | 1.069 | 1.727 |
| anavi_light_ctrl | validate | 0.839 | 0.687 | 0.787 | 0.672 | 0.734 | 0.712 | 0.885 | 0.761 | 0.669 | 1.051 | 1.200 |
| buck12 | test | 1.148 | 0.993 | 1.314 | 1.032 | 1.036 | 1.043 | 1.060 | 0.986 | 0.889 | 1.385 | 2.057 |
| driverino_bldc | test | 1.266 | 0.990 | 1.230 | 1.039 | 1.013 | 1.124 | 1.100 | 1.100 | 0.767 | 1.957 | 3.400 |
| boat_cc60a | test | 0.910 | 0.835 | 0.845 | 0.817 | 0.801 | 0.821 | 0.898 | 0.798 | 0.647 | 0.965 | 1.016 |
| boat_relay30a | test | 1.312 | 1.065 | 1.513 | 0.994 | 1.010 | 0.975 | 1.188 | 1.188 | 1.168 | 1.214 | 1.589 |

## Table 3. Paired comparisons over (board, seed); A = first method

| Comparison | boards | pairs | A wins / ties / losses | J lower by (%) | Wilcoxon p |
|---|---|---|---|---|---|
| GNN-PPO vs PPO (hints, single) | all 17 | 51 | 30 / 0 / 21 | +2.3 | 0.15 |
| GNN-PPO vs PPO (hints, single) | test | 12 | 7 / 0 / 5 | +2.6 | 0.34 |
| GNN-PPO vs PPO (hints, best of 32) | all 17 | 51 | 31 / 0 / 20 | -0.1 | 0.39 |
| GNN-PPO vs PPO (hints, best of 32) | test | 12 | 7 / 0 / 5 | -0.7 | 0.85 |
| GNN-PPO vs PPO (no hints, single) | all 17 | 51 | 25 / 0 / 26 | -7.4 | 0.81 |
| GNN-PPO vs PPO (no hints, single) | test | 12 | 6 / 0 / 6 | -12.0 | 0.79 |
| GNN-PPO vs PPO (no hints, best of 32) | all 17 | 51 | 20 / 0 / 31 | -3.5 | 0.051 |
| GNN-PPO vs PPO (no hints, best of 32) | test | 12 | 6 / 0 / 6 | +1.2 | 0.73 |
| GNN-PPO vs GNN-A2C (single) | all 17 | 51 | 33 / 0 / 18 | +4.1 | 0.03 |
| GNN-PPO vs GNN-A2C (single) | test | 12 | 5 / 0 / 7 | -0.6 | 0.73 |
| GNN-PPO vs GNN-A2C (best of 32) | all 17 | 51 | 33 / 0 / 18 | +1.8 | 0.0043 |
| GNN-PPO vs GNN-A2C (best of 32) | test | 12 | 7 / 0 / 5 | -1.4 | 0.73 |
| GNN-PPO vs A2C (single) | all 17 | 51 | 30 / 0 / 21 | +4.1 | 0.033 |
| GNN-PPO vs A2C (single) | test | 12 | 8 / 0 / 4 | +3.2 | 0.3 |
| GNN-PPO vs A2C (best of 32) | all 17 | 51 | 36 / 0 / 15 | +2.8 | 0.0027 |
| GNN-PPO vs A2C (best of 32) | test | 12 | 8 / 0 / 4 | +1.2 | 0.73 |
| PPO vs A2C (single) | all 17 | 51 | 31 / 0 / 20 | +0.4 | 0.3 |
| PPO vs A2C (single) | test | 12 | 7 / 0 / 5 | -1.3 | 0.85 |
| PPO vs A2C (best of 32) | all 17 | 51 | 35 / 0 / 16 | +2.6 | 0.015 |
| PPO vs A2C (best of 32) | test | 12 | 7 / 0 / 5 | +1.6 | 0.68 |
| GNN-A2C vs A2C (single) | all 17 | 51 | 25 / 1 / 25 | -1.3 | 0.99 |
| GNN-A2C vs A2C (single) | test | 12 | 7 / 0 / 5 | +3.1 | 0.38 |
| GNN-A2C vs A2C (best of 32) | all 17 | 51 | 28 / 0 / 23 | +0.7 | 0.68 |
| GNN-A2C vs A2C (best of 32) | test | 12 | 6 / 0 / 6 | +2.1 | 0.62 |
| GNN-PPO: hints vs no hints (single) | all 17 | 51 | 51 / 0 / 0 | +43.6 | 5.1e-10 |
| GNN-PPO: hints vs no hints (single) | test | 12 | 12 / 0 / 0 | +34.9 | 0.00049 |
| PPO: hints vs no hints (single) | all 17 | 51 | 49 / 0 / 2 | +40.9 | 7.3e-10 |
| PPO: hints vs no hints (single) | test | 12 | 11 / 0 / 1 | +30.3 | 0.00098 |
| GNN-PPO single vs SA-1k | all 17 | 51 | 31 / 0 / 20 | +4.9 | 0.016 |
| GNN-PPO single vs SA-1k | test | 12 | 1 / 0 / 11 | -8.8 | 0.0034 |
| GNN-PPO best of 32 vs SA-5k | all 17 | 51 | 45 / 0 / 6 | +14.8 | 3.2e-08 |
| GNN-PPO best of 32 vs SA-5k | test | 12 | 8 / 0 / 4 | +3.6 | 0.23 |
| GNN-PPO best of 32 vs SA-20k | all 17 | 51 | 8 / 0 / 43 | -19.4 | 9.1e-08 |
| GNN-PPO best of 32 vs SA-20k | test | 12 | 3 / 0 / 9 | -15.7 | 0.052 |
| PPO best of 32 vs SA-5k | all 17 | 51 | 47 / 0 / 4 | +14.5 | 3.6e-08 |
| PPO best of 32 vs SA-5k | test | 12 | 9 / 0 / 3 | +3.5 | 0.18 |

## Table 4. Boards where the method's J is lower than the designer's layout

| Method | boards with lower J than human | test boards |
|---|---|---|
| GNN-PPO, single | 8 / 15 | 3 / 4 |
| GNN-PPO, best of 32 | 11 / 15 | 4 / 4 |
| PPO, single | 8 / 15 | 3 / 4 |
| PPO, best of 32 | 12 / 15 | 4 / 4 |
| GNN-A2C, single | 7 / 15 | 3 / 4 |
| GNN-A2C, best of 32 | 11 / 15 | 4 / 4 |
| A2C, single | 8 / 15 | 3 / 4 |
| A2C, best of 32 | 11 / 15 | 4 / 4 |
| SA-20k | 15 / 15 | 4 / 4 |

## Training cost (CPU, one run)

mean 71 min per 500k-step run (18 runs).

## Figures

- fig1_learning_curves.png - validation J during training
- fig2_quality_vs_time.png - mean J vs time per board
- fig3_per_board.png - J per board
- fig4_J_breakdown_test.png - which rule terms make up J on the test boards
- fig5_layouts_<board>.png - Human vs GNN-PPO vs PPO vs SA-20k on each test board
