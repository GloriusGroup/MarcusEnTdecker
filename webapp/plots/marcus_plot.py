import math
import numpy as np
import matplotlib.pyplot as plt

from typing import Dict, Any

from entdecker.energy.marcus_ent import _compute_marcus_core


def plot_reaction_coordinate(
    pc_adiabatic_E_T: float,
    pc_lambda_S0_T1: float,
    pc_lambda_T1_S0: float,
    quencher_E_T: float,
    quencher_lambda_S0_T1: float,
    quencher_lambda_T1_S0: float,
    unit: str = "kcal/mol",
    *,
    theme: str = "light",
) -> Dict[str, Any]:
    """Marcus parabolas of a triplet-triplet energy transfer pair.

    Returns {"fig", "limits", "energies", "symmetric_approx", "symmetric_reason",
    "x_intersect"}.
    """

    # --- 1. Driving force, barriers, lambda_forward/lambda_reverse ---
    (
        dG,
        dG_activation,
        dG_activation_backward,
        lambda_f,
        lambda_r,
        symmetric_flag,
        reason,
    ) = _compute_marcus_core(
        pc_adiabatic_E_T,
        pc_lambda_S0_T1,
        pc_lambda_T1_S0,
        quencher_E_T,
        quencher_lambda_S0_T1,
        quencher_lambda_T1_S0,
        symmetric_approx=False,
    )

    # --- 2. Intersection / reaction coordinate of the transition state ---
    a = lambda_f - lambda_r
    b = 2 * lambda_r
    c = -(lambda_r + dG)
    discriminant = b**2 - 4 * a * c

    x_intersect = 0.5  # default

    if not symmetric_flag and abs(a) >= 1e-10 and discriminant >= 0:
        # Root nearest x = 0.5
        sol1 = (-b + math.sqrt(discriminant)) / (2 * a)
        sol2 = (-b - math.sqrt(discriminant)) / (2 * a)
        x_intersect = sol1 if abs(sol1 - 0.5) < abs(sol2 - 0.5) else sol2
    else:
        # Symmetric approximation or no real intersection
        if not symmetric_flag:
            symmetric_flag = True
            reason = reason or "quadratic_intersection_failed"
        try:
            lambda_rxn = math.sqrt(max(lambda_f * lambda_r, 0.0))
            if lambda_rxn > 0:
                # x_TS = (lambda_r + dG) / (lambda_f + lambda_r)
                denom = lambda_f + lambda_r
                if abs(denom) > 1e-12:
                    x_intersect = (lambda_r + dG) / denom
                else:
                    x_intersect = 0.5
            else:
                x_intersect = 0.5
        except Exception:
            x_intersect = 0.5

    # --- 3. Plot ---

    if theme == "dark":
        plt.style.use('dark_background')
        bg_color = '#0f172a'
        fg_color = '#f8fafc'
        grid_color = '#334155'
        legend_bg = '#1e293b'
    else:
        plt.style.use('default')
        bg_color = '#ffffff'
        fg_color = '#0f172a'
        grid_color = '#e2e8f0'
        legend_bg = '#ffffff'

    reactants_color = "#3b82f6"
    products_color = "#ef4444"
    act_color = "#10b981"

    key_x_points = [0.0, 1.0, float(x_intersect)]
    x_min_core = min(key_x_points)
    x_max_core = max(key_x_points)
    # Padding around the key points
    x_span = max(x_max_core - x_min_core, 1.0)
    xmin = x_min_core - 0.5 * x_span
    xmax = x_max_core + 0.5 * x_span

    # Minimum window
    xmin = min(xmin, -1.0)
    xmax = max(xmax, 2.0)

    x_coords = np.linspace(xmin - 0.5 * x_span, xmax + 0.5 * x_span, 1000)
    G_initial = lambda_f * x_coords**2
    G_final = lambda_r * (x_coords - 1) ** 2 + dG

    fig, ax = plt.subplots(figsize=(10, 7))
    
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    ax.plot(x_coords, G_initial, "-", color=reactants_color, linewidth=2, label="Reactants Parabola")
    ax.plot(x_coords, G_final, "-", color=products_color, linewidth=2, label="Products Parabola")

    # y-scale: include all relevant energy values
    key_y_points = [
        0.0,
        float(dG),
        float(dG_activation),
        float(dG_activation_backward),
        float(lambda_f),
        float(lambda_r + dG),
    ]
    ymin_core = min(key_y_points + [min(G_initial.min(), G_final.min())])
    ymax_core = max(key_y_points + [max(G_initial.max(), G_final.max())])

    # Padding for the annotations
    y_span = max(ymax_core - ymin_core, 1.0)
    ymin = ymin_core - 0.15 * y_span
    ymax = ymax_core + 0.3 * y_span

    ax.set_ylim(ymin, ymax)
    ax.set_xlim(xmin, xmax)

    # ΔG line (vertical at x = 1)
    ax.plot([1, 1], [0, dG], "-", color=fg_color, alpha=0.5, linewidth=1.5)
    ax.text(
        1.05,
        dG / 2,
        f"ΔG = {dG:.2f} {unit}",
        va="center",
        ha="left",
        fontsize=12,
        color=fg_color,
        fontweight="bold"
    )

    # ΔG‡ (forward) at x_intersect
    ax.plot([x_intersect, x_intersect], [0, dG_activation], "-", color=act_color, linewidth=1.5)
    ax.text(
        x_intersect,
        dG_activation * 1.05,
        f"ΔG‡ = {dG_activation:.2f} {unit}",
        va="bottom",
        ha="center",
        fontsize=12,
        color=act_color,
        fontweight="bold"
    )

    # λ_forward at x = 1
    ax.plot([1, 1], [0, lambda_f], "-", color=reactants_color, linewidth=1.5)
    ax.text(
        1.05,
        lambda_f / 2,
        f"λ_forward = {lambda_f:.2f} {unit}",
        va="center",
        ha="left",
        fontsize=12,
        color=reactants_color
    )

    # λ_reverse at x = 0 (from the product level)
    ax.plot([0, 0], [dG, lambda_r + dG], "-", color=products_color, linewidth=1.5)
    ax.text(
        -0.05,
        dG + (lambda_r / 2),
        f"λ_reverse = {lambda_r:.2f} {unit}",
        va="center",
        ha="right",
        fontsize=12,
        color=products_color
    )

    ax.set_title("Marcus Theory Plot for Energy Transfer", color=fg_color, fontsize=16)
    ax.set_xlabel("Normalized Reaction Coordinate", color=fg_color, fontsize=14)
    ax.set_ylabel(f"ΔG [{unit}]", color=fg_color, fontsize=14)
    ax.tick_params(colors=fg_color)
    
    for spine in ax.spines.values():
        spine.set_color(grid_color)
        
    ax.axhline(0, color=grid_color, linestyle="--", linewidth=1.0)
    ax.grid(True, linestyle="--", linewidth=0.5, color=grid_color)
    
    ax.legend(fontsize=12, facecolor=legend_bg, edgecolor=grid_color, loc="best")
        
    fig.tight_layout()

    result = {
        "fig": fig,
        "limits": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        "energies": {"dG": dG, "activation_forward": dG_activation, "activation_backward": dG_activation_backward},
        "symmetric_approx": symmetric_flag,
        "symmetric_reason": reason,
        "x_intersect": x_intersect,
    }

    # Reset style
    plt.style.use('default')

    return result

