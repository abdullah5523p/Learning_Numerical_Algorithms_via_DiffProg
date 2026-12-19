# On Discovering and Improving Numerical Algorithms via Differentiable Programming

**Paper:** [paper/identifiability_note.pdf](paper/identifiability_note.pdf) · **Slides:** [slides/main.pdf](slides/main.pdf)

Can gradient descent rediscover classical numerical methods from data, and can it improve on them? Using quadrature and Runge–Kutta methods as case studies, we show that both questions are about **identifiability**: what the data, or the solver's own history, can actually reveal.

## Two questions

- **Discover.** Fit quadrature rules and Runge–Kutta tableaux to data by backpropagating through the algorithm. Does that recover Gauss–Legendre, and order 4 and order 5?
- **Improve.** Choose a member of the order-4 family at every step. Does the improvement hold on ODE families never seen in training?
- **Tools.** Backprop through unrolled solvers, `jacfwd` Jacobians for least squares, nested JVPs for exact higher derivatives, a pole-free reparametrization, and a per-order projected loss.

## Part I · Discovering: recovery tracks the rank of the data

One step's error is a design matrix (built from the data) times the vector of order-condition residuals. A method's order is recovered only if each order's design matrix has full rank; otherwise training reaches a tiny loss with the wrong coefficients, and a bias formula predicts where they land. Isolating high orders also amplifies noise: an **order barrier** sets a precision floor.

<img src="demo/rank_vs_slope.png" alt="Scatter of the rank of the data-to-residual map against the convergence slope of the fitted Runge–Kutta method: slope rises with rank" width="600">

*Engineered RK data: the fitted method's convergence slope follows the rank of the data map (5 seeds per setting).*

### Demo: separating the error by order makes recovery reliable

The per-order projected loss uses the same states at several signed step sizes and a Vandermonde solve in *h* to split the error into one piece per order, each on its own scale. Same data, same solver, same random start:

![Order-condition residuals over solver iterations: with the conventional loss, orders 3 and 4 stall above the recovery threshold; with the projected loss, all four orders fall below it within about 60 iterations](demo/discover.gif)

*Left: conventional loss, orders 3–4 stall for 800 iterations. Right: projected loss, all orders recovered in about 60.*

| | Projected loss | Conventional loss |
|---|---|---|
| Order 4 with 4 stages | **10/10** recovered | 0/10 |
| Order 5 with 6 stages | **10/10** recovered | 0/10 |

## Part II · Improving: structure transfers where networks do not

Kutta's two-parameter family contains every 4-stage, order-4 method. Choosing (c₂, c₃) at each step keeps order 4 by construction. A neural network that makes this choice halves RK4's error on the families it trained on, but on held-out families the best network only matches Ralston's untrained 1962 method.

The **free selector** instead uses the known leading-error formula. It estimates the order-5 error terms from the f-values the solver already computed at the last four steps (zero extra evaluations), with a learned 29 × 29 Gaussian prior, and picks the tableau with the smallest predicted error.

<img src="demo/heldout.png" alt="Bar chart of held-out error relative to RK4: exact selector 0.20, free selector with learned prior 0.46, free selector without learning 0.55, constant tableau 0.60, Ralston 0.63, networks 0.74 and 0.85" width="700">

*Leave-one-family-out over 8 ODE families, 32-step rollouts. The prior transfers fully: fitting it with the test family included gives the same 0.46.*

### Demo: the tableau moves with the dynamics

![A van der Pol trajectory in the phase plane; the (c2, c3) tableau chosen at each step moving around the safe box; and the running global error of RK4, Ralston and the free selector](demo/improve.gif)

*Van der Pol, a family the prior never saw. Over 24 trajectories: RMS error 0.76× RK4 (Ralston 0.85×). The animated trajectory is the median one, chosen automatically.*

## Positioning: a better fixed-step RK4, not a rival to adaptive solvers

<img src="demo/positioning.png" alt="Bar chart of f-evaluations to reach error 1e-6: RK4 330, Ralston 313, free selector fixed step 303, RK4 step doubling 432, Merson 273, Fehlberg 267, free selector with step control 287, Dormand–Prince 183" width="700">

*f-evaluations to reach a final-time error of 10⁻⁶ (geometric mean over 5 families).*

| Finding | Detail |
|---|---|
| Fixed step | About 8% fewer evaluations than RK4 at equal error |
| With step-size control | On par with Fehlberg 4(5), at 4 evaluations per step and no rejected steps |
| Against Dormand–Prince 5(4) | Still behind: it is order 5 |
| Dimension | Large gain on a 4-D 3-body problem; none on Lorenz-96 or a Burgers discretization |

The realistic niche is fixed-step, low-dimensional, accuracy-sensitive integration: batched GPU ensembles, real-time models and control.

## What was borrowed and what was built

**Borrowed:** B-series and order-condition theory; Kutta's family; Ralston, Fehlberg, Merson and Dormand–Prince coefficients; PyTorch autodiff; SciPy least squares and ODE solvers; standard test ODEs; the idea of an order regularizer (Guo et al.).

**Built in this project:** the rank-criterion experiments and bias formula; the per-order projected loss and data designs; the wall / removable analysis of Kutta's chart; the adaptive-tableau pipeline and transfer protocol; the history analysis and free Bayesian selector; all baselines, comparisons and demos.

**Future work:** data designs robust to noisy targets · implicit methods for stiff problems · per-block tableaux for high-dimensional systems · a precomputed selector cheap enough for embedded use.

---

## Repository layout

```
src/        all code (flat modules; run from the repository root)
results/    saved outputs of every experiment (JSON/logs, small .pt checkpoints)
notebooks/  early quadrature and RK experiments (paper Sections 3 and 4)
demo/       demo animations and figures
paper/      paper source, PDF and figures
slides/     Beamer slides (main.tex), PDF, and build_pptx.py
tests/      unit tests
```

## Setup

Python 3.12 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
python -m unittest discover -s tests
```

Run every script **from the repository root**, e.g. `python src/rk_identifiability.py`. Scripts read and write `results/`, `demo/` and `paper/figures/` relative to the current directory. Results are already saved, so figures can be regenerated without retraining.

## Code by paper section

| Paper section | Code |
|---|---|
| 3 Quadrature | `quadrature.py`, `quadrature_weak.py`; notebooks 01, 05 |
| 4.1 RK, fitting trajectories | `rk.py`, `rk_ablation.py`, `rk_plots.py`; notebook 02 |
| 4.2 RK, fitting single steps | `rk_recovery.py`, `rk_natural_recovery.py`, `rk_extra_plots.py`; notebook 06 |
| 4.2 Rank and precision checks, 5 Data design | `bseries.py`, `rk_identifiability.py` |
| 6 Safe box and Kutta chart (Appendix A.4) | `rk_order4.py`, `rk_walls.py` |
| 6.1 Neural network tableaux | `rk_adaptive.py` and `rk_adaptive_*.py` (wide h, features, imitation, log loss, exact derivatives, Ralston baseline, h-dependence); `rk_scalar_order5.py` (scalar order-5 side experiment) |
| 6.2 Free history selector | `rk_history_info.py`, `rk_history_selector.py`, `rk_history_newdims.py` |
| Comparison with adaptive solvers (slides) | `rk_vs_dopri.py`, `rk_adaptive_h.py` |
| Figures and demos | `paper_figures.py`, `slide_figures.py`, `demo_discover.py`, `demo_improve.py` |

## Building the paper and slides

```
cd paper  && latexmk -pdf identifiability_note.tex
cd slides && xelatex main.tex && xelatex main.tex   # Metropolis theme, needs XeLaTeX
cd slides && python build_pptx.py                    # optional PowerPoint with live GIFs
```
