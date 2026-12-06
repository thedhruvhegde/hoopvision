#!/usr/bin/env python3
"""Render every equation in the deck with real LaTeX (Computer Modern) to transparent PNGs.

    python presentation/make_math.py   ->  presentation/figures_paper/math/<name>.png + math.json

Images are rendered at the font size they will be shown at (PT) and 600 dpi, so placing them
at (px / 600) inches reproduces that size exactly in the slide.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "figures_paper", "math")
os.makedirs(OUT, exist_ok=True)
DPI = 600
plt.rcParams.update({"text.usetex": True,
                     "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}"})
INK, ORANGE = "#141414", "#E8590C"

EQ = {
    # name: (latex, pt, colour)
    "in_seq": (r"$\{\,I_t\,\}_{t=1}^{T}$", 16, INK),
    "out_X": (r"$\mathbf{X}(t)\in\mathbb{R}^3$", 16, INK),
    "out_rel": (r"$(\mathbf{x}_0,\ \mathbf{v}_0)$", 16, INK),
    "out_entry": (r"$(\mathbf{e},\ \theta)$", 16, INK),
    "out_p": (r"$\Pr\!\big(\text{make}\mid I_{1:t_c}\big),\ t_c<t_{\mathrm{rim}}$", 16, INK),
    "board": (r"$\tilde{\mathbf{x}}\simeq\mathbf{K}\,[\,\mathbf{R}\mid\mathbf{t}\,]\,\tilde{\mathbf{X}}$", 19, INK),
    "ball": (r"$Z=\dfrac{f\,D}{d},\qquad d=4\sqrt{\lambda_{\min}(\Sigma_\alpha)}$", 19, INK),
    "gravity": (r"$\mathbf{X}(t)=\mathbf{X}_0+\mathbf{V}_0t+\tfrac12\,\mathbf{g}\,t^2$", 19, INK),
    "p_calib": (r"$\boldsymbol{\omega}=(\mathbf{K}\mathbf{K}^{\!\top})^{-1},\ \ \min_{\mathbf{K},\mathbf{R},\mathbf{t}}"
                r"\sum_i\rho\big(\|\mathbf{x}_i-\pi(\mathbf{K},\mathbf{R},\mathbf{t},\mathbf{X}_i)\|^2\big)$", 13, INK),
    "p_detect": (r"$\alpha=\dfrac{I-B}{\mathbf{c}-B},\qquad d=4\sqrt{\lambda_{\min}(\Sigma_\alpha)}$", 13, INK),
    "p_track": (r"$\mathbf{s}=[\,\mathbf{p},\mathbf{v},\mathbf{a}\,]^{\top},\ \ \boldsymbol{\nu}^{\top}\mathbf{S}^{-1}\boldsymbol{\nu}<\chi^2_{2,\,0.99}$", 13, INK),
    "p_fit": (r"$\ddot{\mathbf{X}}=\mathbf{g}-k\,\|\dot{\mathbf{X}}\|\,\dot{\mathbf{X}},\qquad \dot{\boldsymbol{\Phi}}=\mathbf{A}(t)\,\boldsymbol{\Phi}$", 13, INK),
    "p_predict": (r"$\Pr(\text{make})=\Pr\!\Big(\|\mathbf{e}\|<R-\dfrac{r_b}{\sin\theta}\Big)$", 13, INK),
    "auc": (r"$\mathrm{AUC}=\Pr\big(\hat p_{\text{make}}>\hat p_{\text{miss}}\big)$", 14, INK),
    "drag": (r"$\ddot{\mathbf{X}}=\mathbf{g}-k\,\|\dot{\mathbf{X}}\|\,\dot{\mathbf{X}}$", 15, INK),
    "ekf": (r"$\hat{\mathbf{s}}_{t}=\hat{\mathbf{s}}_{t\mid t-1}+\mathbf{K}_t\big(\mathbf{z}_t-h(\hat{\mathbf{s}}_{t\mid t-1})\big)$", 14, INK),
    "err": (r"$\varepsilon=\|\hat{\mathbf{e}}-\mathbf{e}^{\star}\|_2\ \text{ at } t_{\mathrm{rim}}-0.2\,\mathrm{s}$", 14, INK),
    "gfree": (r"$\hat{\mathbf{g}}=\arg\min_{\mathbf{g}}\sum_t\|\mathbf{x}_t-\pi(\mathbf{X}_0+\mathbf{V}_0t+\tfrac12\mathbf{g}t^2)\|^2$", 14, INK),
}

meta = {}
for name, (tex, pt, col) in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=pt, color=col)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(path).size
    meta[name] = {"w": w / DPI, "h": h / DPI}
json.dump(meta, open(os.path.join(OUT, "math.json"), "w"), indent=1)
print(json.dumps(meta, indent=0))
