# PINNs for aircraft brake stack thermal modelling

What can a physics-informed neural network really bring to the thermal modelling of an A320 brake stack, and where are its limits? This personal research project builds the answer end to end, from the direct to the inverse problem, on fully synthetic data. The method, the results and the failures are written up in a [9-page article](report/article_pinn_freins.pdf) (in French, not peer reviewed).

![Nonlinear case: PINN against the reference](docs/nonlinear.png)

*Temperature-dependent properties: (a) sensor temperature, (b) PINN error over the whole stack.*

## Results

- **Linear case**: RMSE below 0.1 K against the exact solution on three random seeds, once the analytic part of the ansatz is well chosen.
- **Nonlinear case (k(T), cp(T))**: the network captures the 49 K peak reduction that the linear model misses, with a maximum error of 15 K.
- **One parametric network for 200 random scenarios**: peaks within 5 K, but the cooling phase drifts. The median RMSE is 10.5 K and the worst case reaches 110 K, mostly at low lateral convection.
- **Inverse problem**: braking energy recovered to about 1% from 5 minutes of noisy sensor data. The split between lateral and end convection cannot be identified in practice from short records.
- **A limit worth knowing**: with 2 hours of data, the model error of the parametric network turns into a biased but confident estimate (12.26 MJ instead of 12).

![Parametric network on 200 scenarios](docs/parametric-200-scenarios.png)

*200 random scenarios: (a) error with and without the network, (b) error against lateral convection.*

![Inverse problem](docs/inverse.png)

*Inverse problem, repeated noise draws: (a) the two convection coefficients compensate each other, (b) identified energy against data duration.*

## Method in one paragraph

The ground truth comes from a finite-volume solver (1D axial, 9 carbon discs, Gaussian friction sources at the 8 interfaces, Crank-Nicolson), validated against a 2D axisymmetric solver. The PINN uses an analytic ansatz (Green's function with image sources, then an exact cosine series) so that the network only learns what resists analysis: end convection, nonlinear physics, unknown parameters. Losses are computed by automatic differentiation and self-balanced with moving averages; training runs Adam then L-BFGS.

![PINN architecture](docs/btem-pinn-archi.png)

## Repository layout

```text
.
├── brake_stack_fd.py               # 1D finite-volume reference solver, exports the synthetic dataset
├── brake_stack_fd_2d.py            # 2D axisymmetric validation solver
├── brake_stack_pinn_v2.py          # Direct PINN, Green's function ansatz, 0 to 300 s
├── brake_stack_pinn_v3.py          # Long window (2 h), exact cosine series, log-time input
├── brake_stack_pinn_v4_nonlin.py   # Nonlinear k(T), cp(T), self-balanced losses
├── brake_stack_pinn_param_colab.py # Parametric PINN over 5 physical parameters
├── brake_stack_day.py              # Full day of rotations by chaining the parametric model
├── brake_stack_inverse.py          # Inverse problem and identifiability study
├── docs/                           # Figures
└── report/article_pinn_freins.pdf  # Article (French)
```

## Run it

```bash
pip install -r requirements.txt
python brake_stack_fd.py          # generate the synthetic dataset
python brake_stack_pinn_v2.py     # train the direct PINN
```

`brake_stack_day.py` and `brake_stack_inverse.py` load the trained parametric model: run `brake_stack_pinn_param_colab.py` first (about 20 min on a T4 GPU), which saves `brake_stack_pinn_param.pt`.

Training was done on Google Colab (T4 GPU); everything also runs on CPU, just slower.

## Context

Conducted alongside my Master's thesis with Airbus, Safran and Cranfield University on A320 brake temperature estimation (real flight data, hence not publishable). This repository is the fully open counterpart: same physics, synthetic ground truth. More on my [portfolio](https://ugo-roccamatisi.github.io).

## More figures

| | |
|---|---|
| ![Reference solution](docs/reference.png) | ![2D field](docs/btem-2d.png) |
| ![Reference solver validation](docs/fd-1d-validation.png) | ![Direct PINN against the reference](docs/pinn-direct.png) |
