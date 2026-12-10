from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_results(model, x, psi, history, xi_true, noise, path="figures/results.png"):
    """Fit against data and exact profile, ξ over training, and the loss parts"""
    fig, (ax_fit, ax_xi, ax_loss) = plt.subplots(1, 3, figsize=(15, 4.5))

    x_fine = np.linspace(0, x.max(), 400)
    with torch.no_grad():
        psi_fit = model(torch.tensor(x_fine, dtype=torch.float32).reshape(-1, 1)).numpy().ravel()
    psi_true = np.tanh(x_fine / (np.sqrt(2) * xi_true))

    ax_fit.scatter(x / xi_true, psi, s=15, color="grey", label="noisy data")
    ax_fit.plot(x_fine / xi_true, psi_true, "k--", label="exact")
    ax_fit.plot(x_fine / xi_true, psi_fit, color="C0", label=rf"PINN, $\xi\,/\,\xi_\mathrm{{true}}$ = {model.xi.item() / xi_true:.3f}")
    ax_fit.set_xlabel(r"$x\,/\,\xi_\mathrm{true}$")
    ax_fit.set_ylabel(r"$\psi\,/\,\psi_0$")
    ax_fit.set_title("Order parameter")
    ax_fit.legend()

    ax_xi.plot(np.array(history["xi"]) / xi_true, color="C0")
    ax_xi.axhline(1, color="k", linestyle="--", label="true ξ")
    ax_xi.set_xlabel("step")
    ax_xi.set_ylabel(r"$\xi\,/\,\xi_\mathrm{true}$")
    ax_xi.set_title("Coherence length during training")
    ax_xi.legend()

    for name in ("data", "physics", "boundary"):
        ax_loss.semilogy(history[name], label=name)
    ax_loss.axhline(noise**2, color="k", linestyle="--", label="σ²")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss parts")
    ax_loss.legend()

    fig.tight_layout()
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
