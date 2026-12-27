# PINNs for aircraft brake stack thermal modelling

What can a physics-informed neural network really bring to the thermal modelling of an A320 brake stack, and where are its limits? This personal research project builds the answer end to end, from the direct to the inverse problem, on fully synthetic data. The method, the results and the failures are written up in a [10-page article](report/article_pinn_freins.pdf) (in French, not peer reviewed).

![Nonlinear case: PINN against the reference](docs/nonlinear.png)

*Temperature-dependent properties: (a) sensor temperature, (b) PINN error over the whole stack.*

## Results

- **Linear case**: RMSE below 0.1 K against the finite-volume reference on three random seeds, once the analytic part of the ansatz is well chosen.
- **Nonlinear case (k(T), cp(T))**: the network captures the 49 K peak reduction that the linear model misses, with a maximum error of 15 K.
- **Loss weighting matters**: without it, the cooling curve ends 34 K too low. Self-balanced weights give the smallest maximum error, but a fixed weight gives a slightly lower RMSE (5.6 K against 6.4 K, one seed each).
- **One parametric network for 200 random scenarios**: peaks within 0.1 K (thanks to the analytic series), but the cooling phase drifts. The median RMSE is 12.6 K and the worst case reaches 123 K, mostly at low lateral convection. A second training run drifts in the same way (10.6 K and 111 K).
- **Inverse problem**: braking energy recovered to about 1% from 5 minutes of noisy sensor data. The split between lateral and end convection cannot be identified in practice from short records.
- **Chained flights**: a constant-property model overestimates the peaks by about 75 K but underestimates the wait before the next takeoff (104 min instead of 115 min after a 25 MJ stop). Convection values are indicative.
- **A limit worth knowing**: with 2 hours of data, the model error of the parametric network turns into a biased but confident estimate (12.27 MJ instead of 12).

![Parametric network on 200 scenarios](docs/parametric-200-scenarios.png)

*200 random scenarios: (a) error with and without the network, (b) error against lateral convection.*

![Inverse problem](docs/inverse.png)

*Inverse problem, repeated noise draws: (a) the two convection coefficients compensate each other, (b) identified energy against data duration.*

![Chained flights](docs/rotations.png)

*Chained flights: (a) sensor temperature over identical rotations with 35 min flights, (b) gate time needed to take off below 150 °C.*

## Method in one paragraph

![Brake stack model](docs/geometry.png)

The ground truth comes from a finite-volume solver (1D axial, 9 carbon discs, Gaussian friction sources at the 8 interfaces, Crank-Nicolson), checked against an exact modal series. A 2D axisymmetric solver shows where the 1D assumption holds: the radial mean agrees within 1.2 K, but the 1D model misses the hot outer radius during braking (507 °C against 452 °C). The PINN uses an analytic ansatz (Green's function with image sources, then an exact cosine series) so that the network only learns what resists analysis: end convection, nonlinear physics, unknown parameters. The loss contains only the physics residuals, with no temperature data. In the nonlinear case its terms are balanced with moving averages. Training runs Adam then L-BFGS.

![PINN architecture](docs/architecture.png)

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
├── brake_stack_exact.py            # Exact modal solution, shared by the evaluation scripts
├── brake_stack_rotations.py        # Article: chained flights and gate time before takeoff
├── brake_stack_param_evaluation.py # Article: 200 scenarios, inverse problem, Cramer-Rao bound
├── brake_stack_pinn_param.pt       # Trained weights of the parametric PINN
├── docs/                           # Figures
└── report/article_pinn_freins.pdf  # Article (French)
```

## Run it

```bash
pip install -r requirements.txt
python brake_stack_fd.py          # generate the synthetic dataset
python brake_stack_pinn_v2.py     # train the direct PINN
```

The trained weights of the parametric network are included (`brake_stack_pinn_param.pt`), so the evaluation scripts run directly:

```bash
python brake_stack_exact.py             # exact solution against finite volumes
python brake_stack_rotations.py         # chained flights and gate time (about 1 min)
python brake_stack_param_evaluation.py  # 200 scenarios, inverse problem, Cramer-Rao bound (several minutes)
```

`brake_stack_day.py` and `brake_stack_inverse.py` are the first versions of these studies and also use these weights. For the article, the chained flights use the exact series and finite volumes instead of the network, because its cooling drift would carry over from one flight to the next. To retrain the network, run `brake_stack_pinn_param_colab.py` (about 20 min on a T4 GPU).

Training was done on Google Colab (T4 GPU); everything also runs on CPU, just slower.

## Context

Conducted alongside my Master's thesis with Airbus, Safran and Cranfield University on A320 brake temperature estimation (real flight data, hence not publishable). This repository is a separate, fully open study of the same question, on a simplified model with synthetic data. More on my [portfolio](https://ugo-roccamatisi.github.io).

## More figures

![Reference solution](docs/reference.png)

*Reference scenario: (a) axial profiles, (b) sensor temperature over two hours with noisy measurements.*

![Axisymmetric solution](docs/axisymmetric.png)

*2D check: (a) temperature field at 40 s, (b) outer radius, inner radius and radial mean against the 1D model.*

![Direct PINN](docs/direct.png)

*Linear case, first 300 s: (a) reference (lines) and PINN (circles), (b) PINN error.*
