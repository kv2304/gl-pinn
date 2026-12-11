# Inverse PINN for Ginzburg-Landau Theory
This recovers the coherence length of a superconductor from noisy data of its order parameter near an interface, training a neural network to fit the data while obeying the Ginzburg-Landau equation and checking the result against the exact solution.

## The order parameter, $\psi(x) = \psi_0 \tanh(x/\sqrt{2}\xi)$

<p align="center">
  <img src="figures/results.png" alt="PINN fit, coherence length during training and loss parts" width="900">
</p>

Left, the PINN fit to 50 points with Gaussian noise of standard deviation $\sigma = 0.03$, against the exact profile. Middle, $\xi$ during training, starting from $0.5\,\xi_\mathrm{true}$ and settling at $1.006\,\xi_\mathrm{true}$. Right, the loss parts, with the data loss settling at $\sigma^2$.

## Ginzburg-Landau theory

A superconductor meets a normal metal at a flat interface, with $x$ the distance into the superconductor from the interface. The order parameter $\psi(x)$ vanishes at the interface and recovers to its bulk value $\psi_0$ deep inside the superconductor, with $|\psi|^2$ the density of Cooper pairs.

Minimising the Ginzburg-Landau free energy gives

```math
-\frac{\hbar^2}{2m^*}\frac{d^2\psi}{dx^2} + a\psi + b\psi^3 = 0, \qquad \psi(0) = 0
```

with $a < 0$ below $T_c$. The coherence length is the distance over which $\psi$ recovers

```math
\xi = \left(\frac{\hbar^2}{2m^*|a|}\right)^{1/2}
```

Writing $\psi$ in units of $\psi_0 = \sqrt{|a|/b}$, this becomes

```math
\xi^2 \psi'' + \psi - \psi^3 = 0
```

which has the exact solution

```math
\psi(x) = \tanh\left(\frac{x}{\sqrt{2}\,\xi}\right)
```

Lengths are in units of the true coherence length $\xi_\mathrm{true}$.

## The inverse PINN

The data are 50 points from the exact solution with $\xi = \xi_\mathrm{true}$ on $0 \le x \le 10\,\xi_\mathrm{true}$, with Gaussian noise of standard deviation $\sigma = 0.03$ added to $\psi$. A neural network $\psi_\theta(x)$ with three hidden layers of 32 tanh units models the order parameter, and $\xi$ is a trainable parameter alongside its weights. It is trained as $\log \xi$ so it stays positive.

The loss adds the misfit to the data, the residual of the scaled equation at 200 points across the domain, and the boundary condition

```math
L = \frac{1}{N}\sum_i \left(\psi_\theta(x_i) - \psi_i\right)^2 + \frac{1}{M}\sum_j \left(\xi^2 \psi_\theta''(x_j) + \psi_\theta(x_j) - \psi_\theta(x_j)^3\right)^2 + \psi_\theta(0)^2
```

The derivative $\psi_\theta''$ is exact, taken through the network by automatic differentiation. $\xi$ enters the loss only through the $\xi^2 \psi_\theta''$ term, so mainly the rising edge of the profile constrains it. The network and $\xi$ are trained together with Adam (adaptive moment estimation) for 5000 steps. $\xi$ starts at $0.5\,\xi_\mathrm{true}$.

## Result

The PINN recovers $\xi = 1.006\,\xi_\mathrm{true}$, within 0.6% of the true value. The data loss settles at $\sigma^2$, so the remaining misfit is the noise itself. The fit is limited by the noise and does not overfit it, since a curve through every point would break the Ginzburg-Landau equation.

The exact solution makes this case a validation of the method. The same loss needs only the equation, so it extends to geometries with no closed-form solution.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pinn.py
```

This prints $\xi$ every 500 steps and saves `figures/results.png`. ~1 min on a CPU.
