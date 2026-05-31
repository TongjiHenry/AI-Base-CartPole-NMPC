
# Artificial Intelligence Science and Technology — Course Project

This repository contains the source code and experimental logs for the first assignment of the course *Artificial Intelligence Science and Technology* at Tongji University.

**Author:** TongjiHenry
**Affiliation:** College of Electronic and Information Engineering, Tongji University  

---

## 📂 Repository Structure

```text
.
├── code_A/
│   ├── main.py                    # Grid-search execution pipeline for Module A
│   └── utils.py                   # Dataset generator and boundary plotter
├── code_B/
│   ├── cartpole_dynamics.py       # Nominal and true inverted pendulum physics
│   ├── train_residual.py          # PyTorch data collector and residual MLP training
│   ├── nmpc_controller.py         # Rolling NLP controller (Scipy SLSQP solver)
│   └── main_simulation.py         # Closed-loop tracking benchmarking flow
└── results/                       # High-resolution output figures (.png)

```

---

## 🛠️ Installation

Execute the following command to install all necessary packages:

```bash
pip install torch numpy scikit-learn matplotlib scipy -i [https://pypi.tuna.tsinghua.edu.cn/simple](https://pypi.tuna.tsinghua.edu.cn/simple)

```

---

## 🚀 Module A: MLP Grid Search on Concentric Circles

Quantitative evaluation of hyperparameter effects on an artificial neural network's non-linear classification capabilities using a concentric circles dataset.

### Execution

```bash
cd code_A && python main.py

```

### Experimental Results

| Configuration | Train Acc | Test Acc | Conv Steps (Epochs) | Boundary Topology |
| --- | --- | --- | --- | --- |
| **Exp1_Linear** | 0.5048 | 0.5278 | 73 | Linear hyperplane |
| **Exp2_Narrow** | 0.7452 | 0.7889 | 244 | Coarse polygonal convex hull |
| **Exp3_Deep** | 1.0000 | 1.0000 | 116 | Ideal circular manifold |
| **Exp4_FeatureEng** | 1.0000 | 1.0000 | $500^*$ | Precise analytical circle |
| **Exp5_High_Noise** | 0.8905 | 0.8833 | 105 | Locally distorted boundary |

> $^*$ *Note: Exp4 fails to meet the early-stop constraint within 500 epochs due to an ill-conditioned Hessian matrix from asymmetric feature scaling ($8.5x^2$), leading to path oscillations.*

---

## 🤖 Module B: Legged Robot Centroidal Trajectory Tracking via Neural NMPC

Online compensation of unmodeled dynamics (Coulomb rail friction $\mu_{\text{cart}}=0.15$, viscous damping $\mu_{\text{pole}}=0.02$) for a simplified robot centroidal inverted pendulum template model using a hybrid mechanism-data-driven framework.

### Execution Pipeline

```bash
cd code_B
python train_residual.py   # Step 1: Train PyTorch residual model
python main_simulation.py  # Step 2: Run closed-loop benchmarking

```

### Closed-loop Metrics and Real-time Evaluation

| Control Framework | Position RMSE (m) | Angle RMSE (rad) | Average Step Time (ms) | Frequency (Hz) |
| --- | --- | --- | --- | --- |
| **Traditional NMPC** | 0.7445 | 0.2221 | 9.6 | 103.68 |
| **Neural NMPC (Ours)** | 1.0425 | 0.4671 | 42.4 | 23.57 |

### Summary of Engineering Insights

Closed-loop tracking exhibits numerical divergence at $t=3.5\text{s}$ due to the following structural limits:

* **Distribution Shift:** Multi-step forward predictions accumulate errors, driving states into out-of-distribution (OOD) spaces where the MLP yields unchecked extrapolation errors.
* **Gradient Chattering:** Lacking explicit analytical Jacobians, the Sequential Quadratic Programming (`SLSQP`) solver utilizes finite-difference gradients. Minor micro-fluctuations on the neural network surface yield high-frequency control chatter.
* **Actuator Saturation:** The control chatter forces the force profile to hit the hardware physical limit of $-15.0\text{N}$ at $t=3.7\text{s}$, stripping the controller of dynamic adjustment authority and inducing systemic instability.

---

## 📜 License

This repository is an independent project submission for academic assessment at Tongji University. All rights reserved.

```

```
