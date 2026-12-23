# DF-SRL: DistFlow Safe Reinforcement Learning for Voltage Magnitude Regulation

Source code for the paper **DistFlow Safe Reinforcement Learning Algorithm for Voltage Magnitude Regulation in Distribution Networks** (*Journal of Modern Power Systems and Clean Energy*, 2024).

## Abstract

The integration of distributed energy resources (DERs) has escalated the challenge of voltage magnitude regulation in distribution networks. Model-based approaches, which rely on complex sequential mathematical formulations, cannot easily meet real-time operational demands. Deep reinforcement learning (DRL) offers an alternative via offline training and fast online inference, yet standard DRL fails to strictly enforce voltage magnitude constraints during both training and execution.

**DF-SRL** incorporates a linearized DistFlow model to build an expert-knowledge-based safety layer on top of a TD3 policy. Potentially unsafe actions are projected back onto the safe domain by solving a small strictly convex quadratic program (QP) with a configurable voltage slack margin $\epsilon$ (default $\epsilon = 0.002$ p.u.), ensuring voltage constraints are respected during both training and real-time operation.

## Quickstart

Install core dependencies (no commercial solver license required):

```bash
pip install -r requirements.txt
```

Or install in editable mode with development tools:

```bash
pip install -e ".[dev]"
```

Run a fast end-to-end smoke run on CPU using the default open-source SciPy QP safety layer:

```bash
python DF-SRL.py --episodes 2 --warmup-steps 32 --target-step 32 --batch-size 16 --repeat-times 1 --gpu-id -1 --no-save
```

Run the test suite:

```bash
pytest -q
```

## Safety Layer Backends

The DistFlow safety layer in `safe_battery_env.py` solves an 18-variable convex QP and supports multiple interchangeable backends via `--safety-solver` (or `PowerNetEnv(safety_solver=...)`):

- `scipy` *(default)*: open-source SciPy SLSQP solver — runs out of the box with no commercial license.
- `osqp` *(optional)*: open-source OSQP solver (`pip install osqp`).
- `gurobi` / `ipopt` / `pyomo` *(optional)*: original Pyomo formulation (`pip install pyomo` + solver).

Weights & Biases logging is optional and disabled by default; pass `--use-wandb` if you want W&B experiment tracking.

## Repository Structure

- `network.py` — CIGRE LV residential benchmark feeder (`create_cigre_lv_resident`).
- `safe_battery_env.py` — `PowerNetEnv` (Gymnasium-compatible) with cached DistFlow sensitivity matrix and pluggable QP safety layer.
- `DF-SRL.py` — TD3 training script with CLI flags and safety-layer rollout loop.
- `data_sources/time_series_data/load_data.csv` — 15-minute load profiles for the 18 residential LV nodes.
- `tests/` — Network, DistFlow safety layer, and end-to-end training smoke tests.

## TU Delft PhD Thesis Open-Source Suite

This repository is part of the open-source code suite accompanying Shengren Hou's TU Delft PhD dissertation, *Deep Reinforcement Learning Based Optimal Distribution Networks Operation* ([DOI: 10.4233/uuid:e47b3b57-b183-4ef7-a5cc-30773cd8c957](https://doi.org/10.4233/uuid:e47b3b57-b183-4ef7-a5cc-30773cd8c957)):

| Thesis Component | Repository | Focus |
| --- | --- | --- |
| Baseline DRL Benchmark (ISGT Europe 2022) | [DRL-for-Energy-Systems-Optimal-Scheduling](https://github.com/ShengrenHOU/DRL-for-Energy-Systems-Optimal-Scheduling) | Fair comparison of DDPG, TD3, SAC, and PPO for energy system scheduling |
| Ch.2 — MIP-DQN (IJEPES 2023) | [Optimal-Energy-System-Scheduling-Combining-MIP-and-DRL](https://github.com/ShengrenHOU/Optimal-Energy-System-Scheduling-Combining-Mixed-Integer-Programming-and-Deep-Reinforcement-Learning) | Constraint-aware DRL via MILP reformulation of ReLU Q-networks |
| Ch.4 — DF-SRL (MPCE 2024) | [DF-SRL](https://github.com/ShengrenHOU/DF-SRL) | DistFlow safety layer for real-time voltage magnitude regulation *(this repo)* |
| Ch.6 — RL-ADN (Energy and AI 2025) | [RL-ADN](https://github.com/ShengrenHOU/RL-ADN) | High-performance active distribution network DRL environment (Laurent PF + GMC) |

## Citation

```bibtex
@article{hou2024dfsrl,
  title={DistFlow Safe Reinforcement Learning Algorithm for Voltage Magnitude Regulation in Distribution Networks},
  author={Hou, Shengren and Fu, Aihui and Salazar Duque, Edgar Mauricio and Palensky, Peter and Chen, Qixin and Vergara, Pedro P.},
  journal={Journal of Modern Power Systems and Clean Energy},
  year={2024}
}
```
