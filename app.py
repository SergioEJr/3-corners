import warnings

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Streamlit setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Neutral Neumann Wedge Solution",
    layout="centered",
)

st.title("Neutral Neumann Solution in a Circular Wedge")


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
st.sidebar.header("Parameters")

solution_type = st.sidebar.radio(
    "Solution type",
    ["Symmetric", "Asymmetric"],
    index=0,
    help=(
        "Symmetric: the leading reflection-symmetric solution, even in phi. "
        "Asymmetric: the leading reflection-antisymmetric solution, odd in phi."
    ),
)

is_symmetric = solution_type == "Symmetric"

if is_symmetric:
    st.write(
        "This app visualizes the leading reflection-symmetric neutral solution "
        "with additive constant F0 = 0."
    )

    st.latex(
        r"""
        \begin{aligned}
        F(r,\phi)
        &=
        A
        \left[
        \left(\frac rR\right)^{2\pi/\beta}
        +
        \left(\frac Rr\right)^{2\pi/\beta}
        \right]
        \cos\left(\frac{2\pi\phi}{\beta}\right)
        \\
        &\quad
        +
        B\,
        \frac{
        \left(\frac rR\right)^{2\pi/\beta}
        \left[
        \left(
        1+
        \left(\frac rR\right)^{4\pi/\beta}
        \right)
        \cos\left(\frac{2\pi\phi}{\beta}\right)
        +
        2
        \left(\frac rR\right)^{2\pi/\beta}
        \right]
        }{
        \left[
        1
        +
        2
        \left(\frac rR\right)^{2\pi/\beta}
        \cos\left(\frac{2\pi\phi}{\beta}\right)
        +
        \left(\frac rR\right)^{4\pi/\beta}
        \right]^2
        }.
        \end{aligned}
        """
    )
else:
    st.write(
        "This app visualizes the leading reflection-antisymmetric neutral solution "
        "with additive constant F0 = 0. It is odd across the wedge centerline and "
        "vanishes on the two straight walls."
    )

    st.latex(
        r"""
        \begin{aligned}
        F(r,\phi)
        &=
        A
        \left[
        \left(\frac rR\right)^{\pi/\beta}
        +
        \left(\frac Rr\right)^{\pi/\beta}
        \right]
        \sin\left(\frac{\pi\phi}{\beta}\right)
        \\
        &\quad
        +
        B\,
        \frac{
        \left(\frac rR\right)^{\pi/\beta}
        \left[
        \left(\frac rR\right)^{2\pi/\beta}
        +
        1
        \right]
        \left[
        \left(
        \left(\frac rR\right)^{2\pi/\beta}
        -
        1
        \right)^2
        -
        2
        \left(\frac rR\right)^{2\pi/\beta}
        \left(
        1
        +
        \cos\left(\frac{2\pi\phi}{\beta}\right)
        \right)
        \right]
        \sin\left(\frac{\pi\phi}{\beta}\right)
        }{
        \left[
        1
        +
        2
        \left(\frac rR\right)^{2\pi/\beta}
        \cos\left(\frac{2\pi\phi}{\beta}\right)
        +
        \left(\frac rR\right)^{4\pi/\beta}
        \right]^2
        }.
        \end{aligned}
        """
    )

st.write(
    "The app uses normalized coordinates, so R is fixed to 1 and the axes are x/R and y/R."
)

st.latex(
    r"""
    u=
    \left(\frac rR\right)^{2\pi/\beta},
    \qquad
    c=\cos\left(\frac{2\pi\phi}{\beta}\right),
    \qquad
    s=\sin\left(\frac{\pi\phi}{\beta}\right),
    """
)

if is_symmetric:
    st.latex(
        r"""
        F=
        A(u+u^{-1})c
        +
        B\,
        \frac{
        u\left[(1+u^2)c+2u\right]
        }{
        (1+2uc+u^2)^2
        }.
        """
    )
else:
    st.latex(
        r"""
        F=
        A\left(u^{1/2}+u^{-1/2}\right)s
        +
        B\,
        \frac{
        u^{1/2}(u+1)\left[(u-1)^2-2u(1+c)\right]s
        }{
        (1+2uc+u^2)^2
        }.
        """
    )

beta_deg = st.sidebar.slider(
    "Wedge opening angle beta, in degrees",
    min_value=20.0,
    max_value=340.0,
    value=270.0,
    step=1.0,
)

beta = np.deg2rad(beta_deg)

A = st.sidebar.slider(
    "A: origin neutral multipole strength",
    min_value=-5.0,
    max_value=5.0,
    value=2.5,
    step=0.05,
    key="A",
)

B = st.sidebar.slider(
    (
        "B: symmetric corner-pair strength"
        if is_symmetric
        else "B: antisymmetric corner-pair strength"
    ),
    min_value=-5.0,
    max_value=5.0,
    value=1.0,
    step=0.05,
    key="B",
)

st.sidebar.header("Plot options")

show_heatmap = st.sidebar.checkbox("Show heatmap", value=True)
show_contours = st.sidebar.checkbox("Show contour lines", value=True)

show_currents = st.sidebar.checkbox(
    "Overlay current streamlines",
    value=False,
    help=(
        "Overlays streamlines of the current J = -grad F on the density plot. "
        "The current is computed numerically from the plotted solution."
    ),
)

streamline_density = 1.2
current_color = "dimgray"
if show_currents:
    streamline_density = st.sidebar.slider(
        "Streamline density",
        min_value=0.5,
        max_value=3.0,
        value=1.2,
        step=0.1,
    )

    current_color = st.sidebar.selectbox(
        "Streamline color",
        ["dimgray", "black", "white"],
        index=0,
    )

cmap_name = st.sidebar.selectbox(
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
        "The ideal multipole fields diverge at the source locations. "
        "Clipping prevents those singularities from dominating the color scale."
    ),
)

n_levels = st.sidebar.slider(
    "Number of contour levels",
    min_value=5,
    max_value=20,
    value=10,
    step=1,
)

resolution = st.sidebar.slider(
    "Grid resolution",
    min_value=150,
    max_value=700,
    value=400,
    step=50,
)

figure_height = st.sidebar.slider(
    "Displayed figure height",
    min_value=3.5,
    max_value=7.0,
    value=5.0,
    step=0.25,
    help=(
        "The figure uses the browser column width, but this controls its aspect on the page. "
        "The physical data aspect ratio remains 1:1."
    ),
)

mask_sources = st.sidebar.checkbox(
    "Mask small source cores",
    value=False,
    help=(
        "The ideal analytic solution diverges at the origin and at the two outer corners. "
        "This option masks small disks around those source regions."
    ),
)

source_core_frac = 0.0
if mask_sources:
    source_core_frac = st.sidebar.slider(
        "Source-core mask radius divided by R",
        min_value=0.001,
        max_value=0.10,
        value=0.02,
        step=0.001,
    )

draw_sources = st.sidebar.checkbox("Mark source locations", value=True)


# ---------------------------------------------------------------------
# Solution formula in normalized coordinates
# ---------------------------------------------------------------------
def wedge_solution_normalized(r, phi, beta, A, B, symmetric=True):
    """
    Evaluate the leading solution with F0 = 0 and R = 1.

    Parameters
    ----------
    r : ndarray
        Normalized radius r/R.
    phi : ndarray
        Physical polar angle.
    beta : float
        Wedge opening angle in radians.
    A : float
        Origin multipole amplitude.
    B : float
        Corner-pair amplitude.
    symmetric : bool
        If True, evaluate the reflection-symmetric solution (even in phi).
        If False, evaluate the reflection-antisymmetric solution (odd in phi).

    Returns
    -------
    F : ndarray
        Solution value.
    """
    p = 2.0 * np.pi / beta

    # Avoid evaluating exactly at r=0.
    rr = np.where(r > 0.0, r, np.nan)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = rr**p
        c = np.cos(2.0 * np.pi * phi / beta)

        if symmetric:
            F_origin = A * (u + 1.0 / u) * c

            denom = (1.0 + 2.0 * u * c + u**2) ** 2
            F_corner = B * u * ((1.0 + u**2) * c + 2.0 * u) / denom
        else:
            sqrt_u = rr ** (0.5 * p)
            s = np.sin(np.pi * phi / beta)

            F_origin = A * (sqrt_u + 1.0 / sqrt_u) * s

            denom = (1.0 + 2.0 * u * c + u**2) ** 2
            F_corner = (
                B
                * sqrt_u
                * (u + 1.0)
                * ((u - 1.0) ** 2 - 2.0 * u * (1.0 + c))
                * s
                / denom
            )

        F = F_origin + F_corner

    return F


# ---------------------------------------------------------------------
# Build a Cartesian grid covering the whole normalized wedge
# ---------------------------------------------------------------------
Rnorm = 1.0

boundary_phi = np.linspace(-beta / 2.0, beta / 2.0, 1600)
arc_x = Rnorm * np.cos(boundary_phi)
arc_y = Rnorm * np.sin(boundary_phi)

side_r = np.linspace(0.0, Rnorm, 500)

lower_x = side_r * np.cos(-beta / 2.0)
lower_y = side_r * np.sin(-beta / 2.0)

upper_x = side_r * np.cos(beta / 2.0)
upper_y = side_r * np.sin(beta / 2.0)

all_boundary_x = np.concatenate([arc_x, lower_x, upper_x, np.array([0.0])])
all_boundary_y = np.concatenate([arc_y, lower_y, upper_y, np.array([0.0])])

x_min = np.min(all_boundary_x)
x_max = np.max(all_boundary_x)
y_min = np.min(all_boundary_y)
y_max = np.max(all_boundary_y)

dx = x_max - x_min
dy = y_max - y_min
margin = 0.06 * max(dx, dy, 1.0)

x = np.linspace(x_min, x_max, resolution)
y = np.linspace(y_min, y_max, resolution)

X, Y = np.meshgrid(x, y)

r = np.sqrt(X**2 + Y**2)
phi = np.arctan2(Y, X)

inside = (r <= Rnorm) & (np.abs(phi) <= beta / 2.0)

F = wedge_solution_normalized(r, phi, beta, A, B, symmetric=is_symmetric)
F = np.where(inside, F, np.nan)

# Optional masking of finite source cores.
if mask_sources and source_core_frac > 0.0:
    core_radius = source_core_frac

    origin_x, origin_y = 0.0, 0.0

    cplus_x = np.cos(beta / 2.0)
    cplus_y = np.sin(beta / 2.0)

    cminus_x = np.cos(-beta / 2.0)
    cminus_y = np.sin(-beta / 2.0)

    dist_origin = np.sqrt((X - origin_x) ** 2 + (Y - origin_y) ** 2)
    dist_cplus = np.sqrt((X - cplus_x) ** 2 + (Y - cplus_y) ** 2)
    dist_cminus = np.sqrt((X - cminus_x) ** 2 + (Y - cminus_y) ** 2)

    source_mask = (
        (dist_origin < core_radius)
        | (dist_cplus < core_radius)
        | (dist_cminus < core_radius)
    )

    F = np.where(source_mask, np.nan, F)

F = np.where(np.isfinite(F), F, np.nan)
F_masked = np.ma.masked_invalid(F)

finite_vals = F[np.isfinite(F)]

if finite_vals.size == 0:
    st.error("No finite values to plot. Try changing the parameters or masking less aggressively.")
    st.stop()


# ---------------------------------------------------------------------
# Color scale
# ---------------------------------------------------------------------
if symmetric_colors:
    vmax_abs = np.nanpercentile(np.abs(finite_vals), clip_percentile)

    if not np.isfinite(vmax_abs) or vmax_abs == 0.0:
        vmax_abs = np.nanmax(np.abs(finite_vals))

    if not np.isfinite(vmax_abs) or vmax_abs == 0.0:
        vmax_abs = 1.0

    vmin, vmax = -vmax_abs, vmax_abs

else:
    tail = 0.5 * (100.0 - clip_percentile)

    vmin = np.nanpercentile(finite_vals, tail)
    vmax = np.nanpercentile(finite_vals, 100.0 - tail)

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin = np.nanmin(finite_vals)
        vmax = np.nanmax(finite_vals)

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = -1.0, 1.0


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------
fig, ax = plt.subplots(
    figsize=(7.0, figure_height),
    dpi=110,
    constrained_layout=True,
)

cmap = plt.get_cmap(cmap_name).copy()
cmap.set_bad(color=(1.0, 1.0, 1.0, 0.0))

if show_heatmap:
    im = ax.imshow(
        F_masked,
        origin="lower",
        extent=(x_min, x_max, y_min, y_max),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(r"$F(r, \phi)$")

if show_contours:
    data_min = np.nanmin(finite_vals)
    data_max = np.nanmax(finite_vals)

    levels = np.linspace(vmin, vmax, n_levels)
    levels = levels[(levels > data_min) & (levels < data_max)]

    if levels.size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cs = ax.contour(
                X,
                Y,
                F_masked,
                levels=levels,
                colors="black",
                linewidths=0.55,
                alpha=0.85,
            )

        try:
            ax.clabel(cs, inline=True, fontsize=6, fmt="%.2g")
        except Exception:
            pass
    else:
        st.warning("Contours could not be drawn because the field is nearly constant over the chosen range.")

if show_currents:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dFdy, dFdx = np.gradient(F, y, x)

    Jx = -dFdx
    Jy = -dFdy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ax.streamplot(
            x,
            y,
            Jx,
            Jy,
            density=streamline_density,
            color=current_color,
            linewidth=0.8,
            arrowsize=0.8,
        )

# Draw the wedge boundary.
ax.plot(arc_x, arc_y, color="black", lw=1.8)
ax.plot(lower_x, lower_y, color="black", lw=1.8)
ax.plot(upper_x, upper_y, color="black", lw=1.8)

# Mark the source locations.
if draw_sources:
    ax.scatter(
        [0.0],
        [0.0],
        s=40,
        c="white",
        edgecolors="black",
        zorder=5,
        label="origin source",
    )

    ax.scatter(
        [np.cos(beta / 2.0), np.cos(-beta / 2.0)],
        [np.sin(beta / 2.0), np.sin(-beta / 2.0)],
        s=45,
        c="yellow",
        edgecolors="black",
        zorder=5,
        label="corner sources",
    )


ax.set_aspect("equal", adjustable="box")

ax.set_xlim(x_min - margin, x_max + margin)
ax.set_ylim(y_min - margin, y_max + margin)

ax.set_xlabel(r"$x / R$")
ax.set_ylabel(r"$y / R$")

ax.set_title(
    rf"{solution_type} neutral wedge solution, $\beta = {beta_deg:.1f}^{{\circ}}, $"
    rf"$A = {A:.2g}, B = {B:.2g}$"
)

ax.grid(False)

try:
    st.pyplot(fig, clear_figure=True, use_container_width=True)
except TypeError:
    st.pyplot(fig, clear_figure=True)


# ---------------------------------------------------------------------
# Explanatory notes
# ---------------------------------------------------------------------

with st.expander("Singularities and finite source cores"):
    st.write(
        "The displayed expression is an ideal multipole approximation. Therefore the origin "
        "term diverges at r = 0 when A is nonzero, and the corner term diverges at the two "
        "outer corners when B is nonzero. These divergences are not monopole logarithms; "
        "they represent neutral multipoles. In the physical problem they are cut off by "
        "finite source sizes near the origin and near the corners."
    )

if not is_symmetric:
    with st.expander("About the asymmetric solution"):
        st.write(
            "The asymmetric solution is odd across the wedge centerline phi = 0 and uses "
            "half-order powers of r/R. The origin term carries the fundamental odd mode, "
            "while the corner-pair term has a lower-order singular structure at the two "
            "outer corners with opposite signs, so the corner sources form an antisymmetric "
            "pair."
        )
