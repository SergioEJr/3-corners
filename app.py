import warnings

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Streamlit setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="Neutral Neumann Wedge Solution",
    layout="wide",
)

st.title("Neutral Neumann Solution in a Circular Wedge")

st.markdown(
    r"""
This app visualizes the leading neutral solution

\[
F(r,\phi)=
A\left[
\left(\frac rR\right)^{2\pi/\beta}
+
\left(\frac Rr\right)^{2\pi/\beta}
\right]
\cos\left(\frac{2\pi\phi}{\beta}\right)
+
B\,
\frac{
\left(\frac rR\right)^{2\pi/\beta}
\left[
\left(1+\left(\frac rR\right)^{4\pi/\beta}\right)
\cos\left(\frac{2\pi\phi}{\beta}\right)
+
2\left(\frac rR\right)^{2\pi/\beta}
\right]
}{
\left[
1
+
2\left(\frac rR\right)^{2\pi/\beta}
\cos\left(\frac{2\pi\phi}{\beta}\right)
+
\left(\frac rR\right)^{4\pi/\beta}
\right]^2
},
\]

with \(F_0=0\), in the wedge

\[
0<r\le R,
\qquad
-\frac{\beta}{2}\le \phi\le \frac{\beta}{2}.
\]

The parameter \(A\) controls the leading neutral origin multipole, while \(B\) controls the leading symmetric neutral corner-pair contribution.
"""
)


# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
st.sidebar.header("Physical parameters")

beta_deg = st.sidebar.slider(
    r"Wedge opening angle β",
    min_value=20.0,
    max_value=340.0,
    value=90.0,
    step=1.0,
    help="Wedge opening angle in degrees.",
)
beta = np.deg2rad(beta_deg)

st.sidebar.write(f"β = {beta:.5f} rad")

A = st.sidebar.slider(
    "A: origin neutral multipole strength",
    min_value=-5.0,
    max_value=5.0,
    value=0.0,
    step=0.05,
)

B = st.sidebar.slider(
    "B: symmetric corner-pair strength",
    min_value=-5.0,
    max_value=5.0,
    value=1.0,
    step=0.05,
)

R = st.sidebar.slider(
    "R: outer radius",
    min_value=0.25,
    max_value=10.0,
    value=1.0,
    step=0.05,
)

st.sidebar.header("Plot options")

show_heatmap = st.sidebar.checkbox("Show heatmap", value=True)
show_contours = st.sidebar.checkbox("Show contour lines", value=True)

cmap = st.sidebar.selectbox(
    "Colormap",
    ["RdBu_r", "coolwarm", "seismic", "viridis", "plasma", "turbo"],
    index=0,
)

symmetric_colors = st.sidebar.checkbox(
    "Use symmetric color scale about zero",
    value=True,
)

clip_percentile = st.sidebar.slider(
    "Color clipping percentile",
    min_value=90.0,
    max_value=100.0,
    value=99.0,
    step=0.1,
    help=(
        "Values outside this percentile are saturated in the color scale. "
        "Useful because the ideal multipole solution diverges at the localized sources."
    ),
)

n_levels = st.sidebar.slider(
    "Number of contour levels",
    min_value=5,
    max_value=60,
    value=20,
    step=1,
)

resolution = st.sidebar.slider(
    "Grid resolution",
    min_value=100,
    max_value=600,
    value=350,
    step=50,
)

mask_sources = st.sidebar.checkbox(
    "Mask small source cores",
    value=False,
    help=(
        "The analytic idealization diverges at r=0 and at the two outer corners. "
        "This option masks small disks around those source regions."
    ),
)

source_core_frac = 0.0
if mask_sources:
    source_core_frac = st.sidebar.slider(
        "Source-core mask radius / R",
        min_value=0.001,
        max_value=0.10,
        value=0.02,
        step=0.001,
    )

draw_sources = st.sidebar.checkbox("Mark source locations", value=True)


# ------------------------------------------------------------
# Formula
# ------------------------------------------------------------
def wedge_solution(r, phi, beta, A, B, R):
    """
    Evaluate the leading real-coordinate solution with F0 = 0.

    Uses
        u = (r/R)^(2*pi/beta)

    so that

        F_origin = A (u + u^{-1}) cos(2*pi*phi/beta)

        F_corner = B u [(1+u^2) cos(2*pi*phi/beta) + 2u]
                   / [1 + 2u cos(2*pi*phi/beta) + u^2]^2
    """
    p = 2.0 * np.pi / beta

    # Avoid exact division by zero in the idealized origin multipole.
    rr = np.maximum(r, 1e-300)
    u = (rr / R) ** p

    c = np.cos(2.0 * np.pi * phi / beta)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        F_origin = A * (u + 1.0 / u) * c

        denom = (1.0 + 2.0 * u * c + u**2) ** 2
        F_corner = B * u * ((1.0 + u**2) * c + 2.0 * u) / denom

        F = F_origin + F_corner

    return F


# ------------------------------------------------------------
# Build polar grid
# ------------------------------------------------------------
n_r = resolution
n_phi = resolution

# Cell edges cover the entire wedge including r=0 and r=R.
r_edges = np.linspace(0.0, R, n_r + 1)
phi_edges = np.linspace(-beta / 2.0, beta / 2.0, n_phi + 1)

# Cell centers avoid exact singular points.
r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])

PHI_C, R_C = np.meshgrid(phi_centers, r_centers, indexing="ij")
PHI_E, R_E = np.meshgrid(phi_edges, r_edges, indexing="ij")

X_C = R_C * np.cos(PHI_C)
Y_C = R_C * np.sin(PHI_C)

X_E = R_E * np.cos(PHI_E)
Y_E = R_E * np.sin(PHI_E)

F = wedge_solution(R_C, PHI_C, beta, A, B, R)

# Optional masking of small finite source cores.
if mask_sources and source_core_frac > 0.0:
    core_radius = source_core_frac * R

    # Physical source locations.
    origin_x, origin_y = 0.0, 0.0

    cplus_x = R * np.cos(beta / 2.0)
    cplus_y = R * np.sin(beta / 2.0)

    cminus_x = R * np.cos(-beta / 2.0)
    cminus_y = R * np.sin(-beta / 2.0)

    dist_origin = np.sqrt((X_C - origin_x) ** 2 + (Y_C - origin_y) ** 2)
    dist_cplus = np.sqrt((X_C - cplus_x) ** 2 + (Y_C - cplus_y) ** 2)
    dist_cminus = np.sqrt((X_C - cminus_x) ** 2 + (Y_C - cminus_y) ** 2)

    mask = (
        (dist_origin < core_radius)
        | (dist_cplus < core_radius)
        | (dist_cminus < core_radius)
    )

    F = np.where(mask, np.nan, F)

# Clean non-finite values.
F = np.where(np.isfinite(F), F, np.nan)
F_masked = np.ma.masked_invalid(F)

finite_vals = F[np.isfinite(F)]

if finite_vals.size == 0:
    st.error("No finite values to plot. Try changing parameters or disabling source-core masking.")
    st.stop()


# ------------------------------------------------------------
# Color scale
# ------------------------------------------------------------
if symmetric_colors:
    vmax_abs = np.nanpercentile(np.abs(finite_vals), clip_percentile)
    if vmax_abs == 0 or not np.isfinite(vmax_abs):
        vmax_abs = np.nanmax(np.abs(finite_vals))
    vmin, vmax = -vmax_abs, vmax_abs
else:
    tail = 0.5 * (100.0 - clip_percentile)
    vmin = np.nanpercentile(finite_vals, tail)
    vmax = np.nanpercentile(finite_vals, 100.0 - tail)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = np.nanmin(finite_vals), np.nanmax(finite_vals)

if vmin == vmax:
    vmin -= 1.0
    vmax += 1.0


# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8), dpi=140)

if show_heatmap:
    pcm = ax.pcolormesh(
        X_E,
        Y_E,
        F_masked,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    cbar = fig.colorbar(pcm, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label(r"$F(r,\phi)$, with $F_0=0$")

if show_contours:
    levels = np.linspace(vmin, vmax, n_levels)

    # Keep only contour levels intersecting the actual finite data range.
    data_min = np.nanmin(finite_vals)
    data_max = np.nanmax(finite_vals)
    levels = levels[(levels > data_min) & (levels < data_max)]

    if levels.size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = ax.contour(
                X_C,
                Y_C,
                F_masked,
                levels=levels,
                colors="black",
                linewidths=0.55,
                alpha=0.85,
            )
        if len(cs.allsegs) > 0:
            ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
    else:
        st.warning("Could not draw contours for the current color/data range.")

# Draw wedge boundary.
boundary_phi = np.linspace(-beta / 2.0, beta / 2.0, 600)
arc_x = R * np.cos(boundary_phi)
arc_y = R * np.sin(boundary_phi)

side_r = np.linspace(0.0, R, 300)
lower_x = side_r * np.cos(-beta / 2.0)
lower_y = side_r * np.sin(-beta / 2.0)
upper_x = side_r * np.cos(beta / 2.0)
upper_y = side_r * np.sin(beta / 2.0)

ax.plot(arc_x, arc_y, color="black", lw=1.8)
ax.plot(lower_x, lower_y, color="black", lw=1.8)
ax.plot(upper_x, upper_y, color="black", lw=1.8)

# Mark source locations.
if draw_sources:
    ax.scatter([0.0], [0.0], s=40, c="white", edgecolors="black", zorder=5, label="origin source")

    ax.scatter(
        [R * np.cos(beta / 2.0), R * np.cos(-beta / 2.0)],
        [R * np.sin(beta / 2.0), R * np.sin(-beta / 2.0)],
        s=45,
        c="yellow",
        edgecolors="black",
        zorder=5,
        label="corner sources",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True)

ax.set_aspect("equal", adjustable="box")
ax.set_xlabel(r"$x=r\cos\phi$")
ax.set_ylabel(r"$y=r\sin\phi$")
ax.set_title(
    rf"$F(r,\phi)$ in the wedge, $F_0=0$, "
    rf"$\beta={beta_deg:.1f}^\circ$, $A={A:.2g}$, $B={B:.2g}$, $R={R:.2g}$"
)

# Set limits so the full wedge is visible.
all_boundary_x = np.concatenate([arc_x, lower_x, upper_x, np.array([0.0])])
all_boundary_y = np.concatenate([arc_y, lower_y, upper_y, np.array([0.0])])

x_min, x_max = np.min(all_boundary_x), np.max(all_boundary_x)
y_min, y_max = np.min(all_boundary_y), np.max(all_boundary_y)

dx = x_max - x_min
dy = y_max - y_min
margin = 0.07 * max(dx, dy, R)

ax.set_xlim(x_min - margin, x_max + margin)
ax.set_ylim(y_min - margin, y_max + margin)

ax.grid(False)

st.pyplot(fig, clear_figure=True)


# ------------------------------------------------------------
# Diagnostics / notes
# ------------------------------------------------------------
with st.expander("Notes on singularities and plotting"):
    st.markdown(
        r"""
The displayed expression is the ideal multipole approximation. Therefore:

- the origin contribution diverges as \(r\to 0\) when \(A\neq 0\);
- the corner contribution diverges at the two outer corners when \(B\neq 0\);
- these divergences are not monopole logarithms and carry zero net charge;
- in the physical problem they are cut off by the finite source sizes \(a\) and \(b\).

The numerical grid uses cell centers, so it never evaluates exactly at the singular points.
The plotted wedge boundary nevertheless covers the full domain.
"""
    )

with st.expander("Equivalent compact notation"):
    st.markdown(
        r"""
Let

\[
u=\left(\frac rR\right)^{2\pi/\beta},
\qquad
c=\cos\left(\frac{2\pi\phi}{\beta}\right).
\]

Then the plotted function is

\[
F(r,\phi)
=
A(u+u^{-1})c
+
B\,
\frac{
u\left[(1+u^2)c+2u\right]
}{
(1+2uc+u^2)^2
}.
\]

The additive Neumann constant has been fixed to \(F_0=0\).
"""
    )
