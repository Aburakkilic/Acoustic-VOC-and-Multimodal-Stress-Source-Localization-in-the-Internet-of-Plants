"""
Multimodal plant-stress localization dataset generator.

Generates VOC concentration time series (3D advection-diffusion with plant
obstacles) and acoustic SPL/ToA (ray-based with ground reflection) in a
15 x 20 x 3 m plant canopy. Output: HDF5 + metadata CSV.

Two batches:

  --mode laminar    (default) the 52 reference scenarios: constant, spatially
                    uniform wind. Reproduces dataset/dataset.h5.

  --mode turbulent  12 additional scenarios (4 sources x 3 turbulence
                    intensities) with an Ornstein-Uhlenbeck time-varying wind
                    and an eddy diffusivity. Written to a separate file
                    (dataset_turbulent.h5) and indexed 52..63 so
                    the two can be loaded together without collision. Each has
                    a matched laminar twin already in the base set.

Long runs can be interrupted and restarted with --resume, which skips any
scenario already present in the output file.

Run:  python 1-Simulation.py [--dx 0.05] [--out dataset.h5]
      python 1-Simulation.py --mode turbulent --resume
      python 1-Simulation.py --mode turbulent --estimate-only
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Constants (SI units unless otherwise noted)
# ---------------------------------------------------------------------------
LX, LY, LZ = 15.0, 20.0, 3.0           # domain extents [m]
PLANT_R = 0.05                         # plant cylinder radius [m]
PLANT_H = 1.0                          # plant cylinder height [m]
SPACING = 0.75                         # plant grid spacing [m]

# VOC
D_VOC = 1.6e-5                         # diffusivity [m^2/s]
EMIT_FLUX = 0.5                        # surface flux [nmol/m^2/s]
TOP_AREA = np.pi * PLANT_R ** 2        # cylinder top area [m^2]
Q_TOTAL = EMIT_FLUX * TOP_AREA         # total source [nmol/s] ~ 0.003927
SIM_TIME = 120.0                       # [s]
STORE_DT = 1.0                         # store interval [s]
N_STORE = int(SIM_TIME / STORE_DT)     # 120 frames

# Acoustic
SPL0 = 65.0                            # reference SPL [dB] at r=0.1 m
P_REF = 20e-6                          # reference pressure [Pa] (20 uPa)
R_REF = 0.1                            # reference distance [m]
ATTEN = 1.6                            # excess attenuation slope [dB/m]
IMG_Z = -1.0                           # image source z [m]
C_SOUND = 343.0                        # speed of sound in air [m/s]

# Sampling
N_PERIM = 8
PERIM_ANGLES = np.linspace(0, 2 * np.pi, N_PERIM, endpoint=False)
SAMPLE_HEIGHTS = (0.75, 1.0, 1.25)     # VOC sampling heights [m]
ACOUSTIC_Z = 1.0

SEED = 42

# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
TX_REQUESTED = [
    ("center",        7.5,  10.0),
    ("near_boundary", 1.5,  1.5),
    ("upwind",        3.0,  10.0),
    ("downwind",     12.0,  10.0),
]
WIND_DIRS = [
    ("along_x",   np.array([1.0, 0.0])),
    ("along_y",   np.array([0.0, 1.0])),
    ("diag_pp",   np.array([1.0, 1.0]) / np.sqrt(2)),
    ("diag_np",   np.array([-1.0, 1.0]) / np.sqrt(2)),
]
WIND_SPEEDS = (0.2, 0.6, 1.0)

# ---------------------------------------------------------------------------
# Turbulent / time-varying wind extension
# ---------------------------------------------------------------------------
# The base 52 scenarios use a constant, spatially uniform, laminar wind. The
# turbulent batch adds two effects on top of that:
#
#   1. Temporal variability. The horizontal wind is an Ornstein-Uhlenbeck
#      process u(t) = ubar + u'(t) with std sigma_u = I * |ubar| and Lagrangian
#      integral timescale TURB_T_L. Spatially uniform, so the solver structure
#      is unchanged; this produces plume meander rather than filament breakup.
#
#   2. Enhanced dispersion. Molecular diffusivity is replaced by an effective
#      D_eff = D_VOC + D_TURB, i.e. gradient-transport (eddy-diffusivity)
#      closure, which broadens the plume.
#
# D_TURB is capped at 1e-2 m^2/s deliberately. The explicit diffusion step is
# stability-limited by dt <= dx^2 / (6 D), so canopy-scale eddy diffusivities
# of ~1e-1 m^2/s would cost ~240x more timesteps than the laminar baseline and
# are not reachable without an implicit diffusion solver.
#
# Mean wind is fixed at the moderate 0.6 m/s along +x so that every turbulent
# scenario has an exact laminar twin already in the base dataset (scenario
# indices 1, 13, 25, 37), giving a matched control for the comparison.
D_TURB = 1.0e-2                        # eddy diffusivity [m^2/s]
TURB_INTENSITIES = (0.1, 0.25, 0.5)    # sigma_u / |ubar|
TURB_T_L = 10.0                        # Lagrangian integral timescale [s]
TURB_MEAN_SPEED = 0.6                  # [m/s]
TURB_DIR = np.array([1.0, 0.0])        # +x, matching the "along_x" laminar set
TURB_SIGMA_CLIP = 4.0                  # clip |u'| at this many sigma (CFL bound)


def build_scenarios():
    """Return list of (tx_label, x_req, y_req, wd_label, wd_vec, speed)."""
    out = []
    for tx_label, tx_x, tx_y in TX_REQUESTED:
        for wd_label, wd_vec in WIND_DIRS:
            for spd in WIND_SPEEDS:
                out.append((tx_label, tx_x, tx_y, wd_label, wd_vec, spd))
    # Pure diffusion runs (one per transmitter)
    for tx_label, tx_x, tx_y in TX_REQUESTED:
        out.append((tx_label, tx_x, tx_y, "none", np.array([0.0, 0.0]), 0.0))
    return out


def build_turbulent_scenarios():
    """The 12 turbulent scenarios: 4 sources x 3 turbulence intensities.

    Returns the same 6-tuple as build_scenarios() plus a trailing dict of
    turbulence settings, so both batches share one driver loop.
    """
    out = []
    for tx_label, tx_x, tx_y in TX_REQUESTED:
        for intensity in TURB_INTENSITIES:
            out.append((
                tx_label, tx_x, tx_y,
                f"turb_along_x_I{intensity:g}", TURB_DIR.copy(), TURB_MEAN_SPEED,
                {"intensity": float(intensity),
                 "T_L": float(TURB_T_L),
                 "D_turb": float(D_TURB)},
            ))
    return out


def laminar_twin_index(tx_label):
    """Index in the base 52-scenario set of the matched laminar control.

    The turbulent batch fixes the mean wind at TURB_MEAN_SPEED along TURB_DIR,
    which is exactly the ("along_x", 0.6 m/s) laminar case. Its index follows
    the build_scenarios() ordering: tx-major, then wind direction, then speed.
    """
    tx_i = [t[0] for t in TX_REQUESTED].index(tx_label)
    wd_i = [w[0] for w in WIND_DIRS].index("along_x")
    spd_i = list(WIND_SPEEDS).index(TURB_MEAN_SPEED)
    return tx_i * (len(WIND_DIRS) * len(WIND_SPEEDS)) + wd_i * len(WIND_SPEEDS) + spd_i


def ou_wind_series(u_mean, intensity, T_L, dt, n_steps, seed):
    """Ornstein-Uhlenbeck horizontal wind realization, shape (n_steps, 2).

    Exact discretization of  du' = -(u'/T_L) dt + sigma_u sqrt(2/T_L) dW :

        u'_{n+1} = u'_n exp(-dt/T_L)
                   + sigma_u sqrt(1 - exp(-2 dt/T_L)) * z,   z ~ N(0, 1)

    applied independently to the x and y components, so the process is
    stationary with std sigma_u and autocorrelation time T_L regardless of dt.
    Fluctuations are clipped at TURB_SIGMA_CLIP sigma so the advective CFL
    bound used to choose dt is guaranteed to hold.
    """
    u_mean = np.asarray(u_mean, dtype=np.float64).ravel()[:2]
    sigma_u = float(intensity) * float(np.linalg.norm(u_mean))
    rng = np.random.default_rng(seed)

    a = np.exp(-dt / T_L)
    b = sigma_u * np.sqrt(max(0.0, 1.0 - a * a))
    clip = TURB_SIGMA_CLIP * sigma_u

    series = np.empty((n_steps, 2), dtype=np.float64)
    # Start from the stationary distribution so there is no spin-up transient.
    up = rng.normal(0.0, sigma_u, size=2) if sigma_u > 0 else np.zeros(2)
    for n in range(n_steps):
        up = a * up + b * rng.normal(0.0, 1.0, size=2)
        up = np.clip(up, -clip, clip)
        series[n] = u_mean + up
    return series


def turbulent_cfl_speed(u_mean, intensity):
    """Upper bound on |u| over an OU realization, used to pick a stable dt."""
    mag = float(np.linalg.norm(np.asarray(u_mean, dtype=np.float64).ravel()[:2]))
    return mag + TURB_SIGMA_CLIP * intensity * mag * np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Plant grid
# ---------------------------------------------------------------------------
def plant_positions():
    """All plant base positions on the 0.75 m grid (interior of domain)."""
    xs = np.arange(SPACING, LX, SPACING)
    ys = np.arange(SPACING, LY, SPACING)
    pts = np.array([(x, y) for x in xs for y in ys])
    return pts


def snap(x, y, plants):
    d = np.hypot(plants[:, 0] - x, plants[:, 1] - y)
    i = int(np.argmin(d))
    return plants[i].copy(), i


# ---------------------------------------------------------------------------
# VOC: custom mask-aware finite-volume solver
# ---------------------------------------------------------------------------
@dataclass
class VOCGrid:
    dx: float
    nx: int
    ny: int
    nz: int
    x: np.ndarray  # cell centers
    y: np.ndarray
    z: np.ndarray
    solid: np.ndarray   # bool (nx, ny, nz)  True = inside a plant cylinder
    fluid: np.ndarray   # bool (nx, ny, nz)  True = open cell


def make_voc_grid(dx: float, plants_xy: np.ndarray) -> VOCGrid:
    nx = int(round(LX / dx))
    ny = int(round(LY / dx))
    nz = int(round(LZ / dx))
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    solid = np.zeros((nx, ny, nz), dtype=bool)
    Xc, Yc = np.meshgrid(x, y, indexing="ij")  # (nx, ny)
    plant_mask_xy = np.zeros((nx, ny), dtype=bool)
    for px, py in plants_xy:
        plant_mask_xy |= (Xc - px) ** 2 + (Yc - py) ** 2 <= PLANT_R ** 2
    z_in = z <= PLANT_H
    solid[:, :, z_in] = plant_mask_xy[:, :, None]
    fluid = ~solid
    return VOCGrid(dx, nx, ny, nz, x, y, z, solid, fluid)


def trilinear_deposit(g: VOCGrid, src_xyz):
    """Return weight array (nx,ny,nz) summing to 1, distributing a unit mass
    onto the 8 enclosing fluid cells. Solid cells are excluded then weights
    renormalized."""
    sx, sy, sz = src_xyz
    fx = sx / g.dx - 0.5
    fy = sy / g.dx - 0.5
    fz = sz / g.dx - 0.5
    i0 = int(np.floor(fx)); j0 = int(np.floor(fy)); k0 = int(np.floor(fz))
    tx = fx - i0; ty = fy - j0; tz = fz - k0
    W = np.zeros((g.nx, g.ny, g.nz))
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                ii, jj, kk = i0 + di, j0 + dj, k0 + dk
                if 0 <= ii < g.nx and 0 <= jj < g.ny and 0 <= kk < g.nz:
                    wx = tx if di else (1 - tx)
                    wy = ty if dj else (1 - ty)
                    wz = tz if dk else (1 - tz)
                    W[ii, jj, kk] = wx * wy * wz
    W *= g.fluid
    s = W.sum()
    if s <= 0:
        # Fallback: nearest fluid cell
        ii = int(np.clip(round(fx), 0, g.nx - 1))
        jj = int(np.clip(round(fy), 0, g.ny - 1))
        kk = int(np.clip(round(fz), 0, g.nz - 1))
        W = np.zeros_like(W); W[ii, jj, kk] = 1.0
        return W
    return W / s


def face_open_masks(g: VOCGrid):
    """For each direction, boolean mask of size matching that face axis,
    True where the face is between two fluid cells (i.e. flux allowed).
    Faces touching a solid cell on either side are closed (no-flux)."""
    f = g.fluid
    fx = f[:-1, :, :] & f[1:, :, :]   # (nx-1, ny, nz)
    fy = f[:, :-1, :] & f[:, 1:, :]   # (nx, ny-1, nz)
    fz = f[:, :, :-1] & f[:, :, 1:]   # (nx, ny, nz-1)
    return fx, fy, fz


def step_voc(C, g: VOCGrid, fx_open, fy_open, fz_open,
             u_vec, dt, src_rate_field, D=D_VOC):
    """One explicit Euler step of dC/dt + u.grad C = D laplacian C + S.

    `D` is the diffusivity actually used. It defaults to the molecular value
    D_VOC, so the laminar 52-scenario path is bit-for-bit unchanged; the
    turbulent batch passes D_VOC + D_TURB (eddy-diffusivity closure).
    """
    dx = g.dx
    ux, uy = float(u_vec[0]), float(u_vec[1])
    uz = 0.0  # no vertical wind

    # -- diffusive fluxes (per interior face)
    Fdx = -D * (C[1:, :, :] - C[:-1, :, :]) / dx
    Fdy = -D * (C[:, 1:, :] - C[:, :-1, :]) / dx
    Fdz = -D * (C[:, :, 1:] - C[:, :, :-1]) / dx

    # -- advective fluxes (upwind)
    Cax = C[:-1, :, :] if ux >= 0 else C[1:, :, :]
    Fax = ux * Cax

    Cay = C[:, :-1, :] if uy >= 0 else C[:, 1:, :]
    Fay = uy * Cay

    Faz = uz * C[:, :, :-1]

    # Apply interior face-open mask
    Fx = (Fdx + Fax) * fx_open
    Fy = (Fdy + Fay) * fy_open
    Fz = (Fdz + Faz) * fz_open

    # Divergence -> dC/dt for interior transfers
    div = np.zeros_like(C)
    div[:-1, :, :] += Fx / dx
    div[1:, :, :]  -= Fx / dx
    div[:, :-1, :] += Fy / dx
    div[:, 1:, :]  -= Fy / dx
    div[:, :, :-1] += Fz / dx
    div[:, :, 1:]  -= Fz / dx

    dCdt = -div + src_rate_field

    # -----------------------------------------------------------
    # Open boundary conditions (outer walls and ceiling)
    # Assumes C=0 outside. VOCs exit via advection and diffusion.
    # -----------------------------------------------------------
    
    # X-axis walls (Left and Right)
    if ux < 0:
        dCdt[0, :, :] += ux * C[0, :, :] / dx     # Advection out left
    dCdt[0, :, :] -= D * C[0, :, :] / dx**2   # Diffusion out left
    
    if ux > 0:
        dCdt[-1, :, :] -= ux * C[-1, :, :] / dx   # Advection out right
    dCdt[-1, :, :] -= D * C[-1, :, :] / dx**2 # Diffusion out right

    # Y-axis walls (Front and Back)
    if uy < 0:
        dCdt[:, 0, :] += uy * C[:, 0, :] / dx     # Advection out front
    dCdt[:, 0, :] -= D * C[:, 0, :] / dx**2   # Diffusion out front
    
    if uy > 0:
        dCdt[:, -1, :] -= uy * C[:, -1, :] / dx   # Advection out back
    dCdt[:, -1, :] -= D * C[:, -1, :] / dx**2 # Diffusion out back

    # Z-axis ceiling (Floor z=0 remains no-flux)
    if uz > 0: 
        dCdt[:, :, -1] -= uz * C[:, :, -1] / dx   # Advection out top
    dCdt[:, :, -1] -= D * C[:, :, -1] / dx**2 # Diffusion out top

    C_new = C + dt * dCdt
    # Enforce solid cells = 0
    C_new[g.solid] = 0.0
    return C_new


def run_voc(g: VOCGrid, src_xyz, u_vec, receiver_positions, verbose=True,
            turb=None, seed=SEED):
    """Run VOC PDE; return concentrations at receivers, shape (Nr, 3, 120).

    `turb` is None for the laminar 52-scenario batch. For the turbulent batch it is a dict with keys
    ``intensity``, ``T_L`` and ``D_turb``; the wind then becomes a per-substep
    Ornstein-Uhlenbeck realization about `u_vec`, and diffusivity becomes
    D_VOC + D_turb.

    Returns (concentrations, info) where `info` carries the realized wind
    series and the diffusivity actually used, for storage alongside the data.
    """
    fx_open, fy_open, fz_open = face_open_masks(g)
    # Distribute Q_TOTAL onto enclosing cells using trilinear weights.
    W = trilinear_deposit(g, src_xyz)
    cell_vol = g.dx ** 3
    src_rate_field = Q_TOTAL * W / cell_vol  # nmol/(m^3 s)

    # Effective diffusivity and the wind speed the CFL bound must respect.
    if turb is None:
        D_eff = D_VOC
        u_cfl = float(np.linalg.norm(u_vec))
    else:
        D_eff = D_VOC + float(turb["D_turb"])
        u_cfl = turbulent_cfl_speed(u_vec, turb["intensity"])

    # Stable dt from CFL
    dt_diff = 0.5 * g.dx ** 2 / (6 * D_eff)
    dt_adv = 0.5 * g.dx / u_cfl if u_cfl > 0 else np.inf
    dt = min(dt_diff, dt_adv, 0.5)
    # Round so that STORE_DT is an integer multiple
    n_sub = max(1, int(np.ceil(STORE_DT / dt)))
    dt = STORE_DT / n_sub

    # Wind: constant (laminar) or a per-substep OU realization (turbulent).
    if turb is None:
        u_series = None
    else:
        u_series = ou_wind_series(u_vec, turb["intensity"], turb["T_L"],
                                  dt, N_STORE * n_sub, seed)
        if verbose:
            sp = np.linalg.norm(u_series, axis=1)
            print(f"      turbulence I={turb['intensity']:g} "
                  f"D_eff={D_eff:.3e} m^2/s  dt={dt*1e3:.2f} ms  "
                  f"steps={N_STORE*n_sub}  |u| in [{sp.min():.3f}, {sp.max():.3f}] m/s")

    # Pre-build sampling indices for receivers
    Nr = len(receiver_positions)
    out = np.zeros((Nr, len(SAMPLE_HEIGHTS), N_STORE), dtype=np.float32)
    sample_ix = np.zeros((Nr, len(SAMPLE_HEIGHTS), N_PERIM, 3), dtype=np.int32)
    for ri, (rx, ry) in enumerate(receiver_positions):
        for hi, hz in enumerate(SAMPLE_HEIGHTS):
            for ai, ang in enumerate(PERIM_ANGLES):
                px = rx + PLANT_R * np.cos(ang)
                py = ry + PLANT_R * np.sin(ang)
                ix = int(np.clip(round(px / g.dx - 0.5), 0, g.nx - 1))
                iy = int(np.clip(round(py / g.dx - 0.5), 0, g.ny - 1))
                iz = int(np.clip(round(hz / g.dx - 0.5), 0, g.nz - 1))
                if g.solid[ix, iy, iz]:
                    found = False
                    for off in range(1, 4):
                        for dx_ in (-off, 0, off):
                            for dy_ in (-off, 0, off):
                                ii = np.clip(ix + dx_, 0, g.nx - 1)
                                jj = np.clip(iy + dy_, 0, g.ny - 1)
                                if not g.solid[ii, jj, iz]:
                                    ix, iy = ii, jj
                                    found = True; break
                            if found: break
                        if found: break
                sample_ix[ri, hi, ai] = (ix, iy, iz)

    C = np.zeros((g.nx, g.ny, g.nz), dtype=np.float64)
    t0 = time.time()
    step = 0
    for store_i in range(N_STORE):
        for _ in range(n_sub):
            u_now = u_vec if u_series is None else u_series[step]
            C = step_voc(C, g, fx_open, fy_open, fz_open, u_now, dt,
                         src_rate_field, D=D_eff)
            step += 1
        si = sample_ix
        vals = C[si[..., 0], si[..., 1], si[..., 2]]
        out[:, :, store_i] = vals.mean(axis=-1).astype(np.float32)
        if verbose and (store_i + 1) % 30 == 0:
            print(f"      VOC t={store_i+1:3d}s  elapsed={time.time()-t0:.1f}s")

    info = {
        "D_eff": float(D_eff),
        "dt": float(dt),
        "n_sub": int(n_sub),
        # Store the wind at storage cadence (1 Hz), not every substep: enough
        # to document the realization without bloating the HDF5 file.
        "wind_series": (None if u_series is None
                        else u_series[::n_sub].astype(np.float32)),
    }
    return out, info


# ---------------------------------------------------------------------------
# Acoustic ray model
# ---------------------------------------------------------------------------
def ray_blocked_by_cylinder(p0, p1, cx, cy, z_top=PLANT_H, z_bot=0.0):
    """True if segment p0->p1 intersects an upright cylinder at (cx,cy)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    fx = p0[0] - cx
    fy = p0[1] - cy
    a = d[0] * d[0] + d[1] * d[1]
    if a < 1e-12:
        if fx * fx + fy * fy <= PLANT_R ** 2:
            zlo, zhi = sorted((p0[2], p1[2]))
            return zhi >= z_bot and zlo <= z_top
        return False
    b = 2 * (fx * d[0] + fy * d[1])
    c = fx * fx + fy * fy - PLANT_R ** 2
    disc = b * b - 4 * a * c
    if disc <= 0:
        return False
    sq = np.sqrt(disc)
    t1 = (-b - sq) / (2 * a)
    t2 = (-b + sq) / (2 * a)
    t_lo = max(0.0, min(t1, t2))
    t_hi = min(1.0, max(t1, t2))
    if t_lo >= t_hi:
        return False
    z_at = lambda t: p0[2] + t * d[2]
    za, zb = z_at(t_lo), z_at(t_hi)
    z_min, z_max = min(za, zb), max(za, zb)
    return z_max >= z_bot and z_min <= z_top


def any_blocked(p_src, p_rec, cylinders_xy, ignore_xy=None):
    for cx, cy in cylinders_xy:
        if ignore_xy is not None and abs(cx - ignore_xy[0]) < 1e-6 and abs(cy - ignore_xy[1]) < 1e-6:
            continue
        if ray_blocked_by_cylinder(p_src, p_rec, cx, cy):
            return True
    return False


def spl_to_pa(spl):
    return P_REF * 10 ** (spl / 20.0)


def pa_to_spl(p):
    p = np.asarray(p)
    out = np.full_like(p, -np.inf, dtype=float)
    pos = p > 0
    out[pos] = 20.0 * np.log10(p[pos] / P_REF)
    return out


def spl_at_distance(r):
    """Khait et al. 2023 equation; r in meters."""
    r = max(r, R_REF)
    return SPL0 - 20.0 * np.log10(r / R_REF) - ATTEN * (r - R_REF)


def run_acoustic(tx_xy, receiver_positions, plants_xy, rng):
    """Return SPL and Time of Arrival (ToA) per receiver."""
    Nr = len(receiver_positions)
    out_spl = np.full((Nr, 1), -999.0, dtype=np.float32)
    out_toa = np.full((Nr, 1), -999.0, dtype=np.float32)
    src_direct = np.array([tx_xy[0], tx_xy[1], PLANT_H])
    src_image  = np.array([tx_xy[0], tx_xy[1], IMG_Z])
    
    for ri, (rx, ry) in enumerate(receiver_positions):
        perim_pa = []
        all_blocked = True
        min_toa = np.inf
        
        for ang in PERIM_ANGLES:
            px = rx + PLANT_R * np.cos(ang)
            py = ry + PLANT_R * np.sin(ang)
            p_rec = np.array([px, py, ACOUSTIC_Z])
            phi = rng.uniform(0.0, 2 * np.pi) 
            
            r_d = np.linalg.norm(p_rec - src_direct)
            blocked_d = any_blocked(src_direct, p_rec, plants_xy, ignore_xy=(rx, ry))
            
            r_r = np.linalg.norm(p_rec - src_image)
            blocked_r = any_blocked(src_image, p_rec, plants_xy, ignore_xy=(rx, ry))
            
            if blocked_d and blocked_r:
                perim_pa.append(0.0)
                continue
                
            all_blocked = False
            p_complex = 0 + 0j
            
            if not blocked_d:
                amp_d = spl_to_pa(spl_at_distance(r_d))
                p_complex += amp_d * np.exp(1j * 0.0)
                min_toa = min(min_toa, r_d / C_SOUND)
            if not blocked_r:
                amp_r = spl_to_pa(spl_at_distance(r_r))
                p_complex += amp_r * np.exp(1j * phi)
                min_toa = min(min_toa, r_r / C_SOUND)
                
            perim_pa.append(abs(p_complex))
            
        if all_blocked:
            out_spl[ri, 0] = -999.0
            out_toa[ri, 0] = -999.0
        else:
            avg_pa = sum(perim_pa) / 8.0
            out_spl[ri, 0] = float(pa_to_spl(np.array([avg_pa]))[0])
            out_toa[ri, 0] = float(min_toa)
            
    return out_spl, out_toa


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def estimate_runtime(dx):
    nx = int(round(LX / dx)); ny = int(round(LY / dx)); nz = int(round(LZ / dx))
    cells = nx * ny * nz
    dt_diff = 0.5 * dx ** 2 / (6 * D_VOC)
    # Reverted to max wind speed of 1.0
    dt_adv  = 0.5 * dx / 1.0
    dt = min(dt_diff, dt_adv, 0.5)
    nsteps = int(np.ceil(SIM_TIME / dt))
    sec = 7 * cells * nsteps / 1e8
    print(f"[estimate] dx={dx} m -> grid {nx}x{ny}x{nz} = {cells/1e6:.2f} M cells")
    print(f"[estimate] dt={dt*1000:.1f} ms, steps={nsteps}, "
          f"~{sec:.0f} s/scenario, ~{sec*52/60:.1f} min total")
    return sec


def measure_step_cost(dx, plants, n_steps=3, D=D_VOC + D_TURB):
    """Time `step_voc` on the real grid. Returns seconds per step.

    `step_voc` is memory-bandwidth-bound elementwise NumPy, so throughput is
    measured on the host doing the work rather than assumed. Costs about a
    second and one grid's worth of RAM.

    Uses no RNG, so calling this does not perturb any random stream.
    """
    g = make_voc_grid(dx, plants)
    fx_open, fy_open, fz_open = face_open_masks(g)
    shape = (g.nx, g.ny, g.nz)
    C = np.full(shape, 1e-9, dtype=np.float64)
    src = np.zeros(shape, dtype=np.float64)
    u_vec = TURB_DIR * TURB_MEAN_SPEED

    # One untimed step so first-touch page faults are not counted.
    C = step_voc(C, g, fx_open, fy_open, fz_open, u_vec, 1e-3, src, D=D)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        C = step_voc(C, g, fx_open, fy_open, fz_open, u_vec, 1e-3, src, D=D)
    return (time.perf_counter() - t0) / n_steps


def estimate_runtime_turbulent(dx, plants=None):
    """Runtime estimate for the turbulent batch.

    Two effects push the timestep down relative to the laminar case: the eddy
    diffusivity tightens the diffusive stability bound, and the OU wind
    excursions tighten the advective one. We size for the worst intensity.
    """
    nx = int(round(LX / dx)); ny = int(round(LY / dx)); nz = int(round(LZ / dx))
    cells = nx * ny * nz
    D_eff = D_VOC + D_TURB
    dt_diff = 0.5 * dx ** 2 / (6 * D_eff)
    n_src = len(TX_REQUESTED)

    print(f"[estimate] turbulent batch: {n_src * len(TURB_INTENSITIES)} scenarios "
          f"({n_src} sources x {len(TURB_INTENSITIES)} intensities)")
    print(f"[estimate] dx={dx} m -> grid {nx}x{ny}x{nz} = {cells/1e6:.2f} M cells")
    print(f"[estimate] D_eff={D_eff:.3e} m^2/s -> diffusive dt bound "
          f"{dt_diff*1000:.2f} ms")

    if plants is None:
        # No measurement requested: assume 14.3 M cell-updates/s.
        sec_per_step = 7 * cells / 1e8
        print("[estimate] using the hardcoded throughput guess "
              "(no measurement requested)")
    else:
        sec_per_step = measure_step_cost(dx, plants)
        print(f"[estimate] measured {sec_per_step*1000:.0f} ms/step on this "
              f"host = {cells/sec_per_step/1e6:.0f} M cell-updates/s "
              f"(single-threaded)")

    total = 0.0
    total_steps = 0
    for I in TURB_INTENSITIES:
        u_cfl = turbulent_cfl_speed(TURB_DIR * TURB_MEAN_SPEED, I)
        dt_adv = 0.5 * dx / u_cfl
        dt = min(dt_diff, dt_adv, 0.5)
        limiter = "diffusive" if dt_diff <= dt_adv else "advective"
        nsteps = int(np.ceil(SIM_TIME / dt))
        sec = sec_per_step * nsteps
        total += sec * n_src
        total_steps += nsteps * n_src
        print(f"[estimate]   I={I:<5g} u_cfl={u_cfl:5.2f} m/s  dt={dt*1000:6.2f} ms "
              f"({limiter}-limited)  steps={nsteps:6d}  ~{sec/60:6.1f} min/scenario")
    print(f"[estimate] {total_steps} steps total -> ~{total/3600:.1f} h serial")
    for w in (2, 4, 6):
        print(f"[estimate]   ~{total/3600/w:.1f} h with {w} shards "
              f"(perfect scaling; bandwidth contention will cost some of it)")
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.05,
                    help="Grid spacing [m].")
    ap.add_argument("--out", type=str, default=None,
                    help="Output HDF5 (default: dataset.h5 for the laminar "
                         "batch, dataset_turbulent.h5 for the turbulent one).")
    ap.add_argument("--csv", type=str, default=None,
                    help="Output metadata CSV (default matches --out).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Run only first N scenarios (for testing).")
    ap.add_argument("--shard", type=str, default=None, metavar="I/N",
                    help="Run only the scenarios in shard I of N (0-based), "
                         "selected round-robin. Each shard must write its own "
                         "--out/--csv; combine them afterwards with "
                         "merge_shards.py. Turbulent-mode results are "
                         "independent of how the batch is sharded (see "
                         "--shard note in run_sim_sharded.sh). NOT supported "
                         "for --mode laminar, whose acoustic noise stream is "
                         "sequential across scenarios and would change.")
    ap.add_argument("--mode", choices=("laminar", "turbulent"),
                    default="laminar",
                    help="'laminar' reproduces the 52 reference scenarios "
                         "(dataset.h5). 'turbulent' generates the 12-scenario "
                         "time-varying-wind batch into a separate file.")
    ap.add_argument("--resume", action="store_true",
                    help="Append to an existing output file, skipping "
                         "scenarios already present. Intended for long remote "
                         "runs that may be interrupted.")
    ap.add_argument("--estimate-only", action="store_true",
                    help="Print the runtime estimate and exit without running.")
    ap.add_argument("--no-measure", action="store_true",
                    help="Skip the on-host timing of step_voc and fall back to "
                         "a fixed throughput assumption. Only useful if "
                         "the ~1 s / one-grid-of-RAM measurement is a problem.")
    args = ap.parse_args()

    turbulent = args.mode == "turbulent"

    shard_i = shard_n = None
    if args.shard is not None:
        try:
            shard_i, shard_n = (int(v) for v in args.shard.split("/"))
        except ValueError:
            ap.error("--shard must look like I/N, e.g. 0/4")
        if not (shard_n >= 1 and 0 <= shard_i < shard_n):
            ap.error(f"--shard {args.shard}: need 0 <= I < N and N >= 1")
        if not turbulent:
            ap.error("--shard is only supported for --mode turbulent. The "
                     "laminar batch draws its acoustic phase noise from a "
                     "single RNG stream advanced across scenarios, so "
                     "sharding it would not reproduce dataset.h5.")

    if args.out is None:
        args.out = "dataset_turbulent.h5" if turbulent else "dataset.h5"
    if args.csv is None:
        args.csv = "metadata_turbulent.csv" if turbulent else "metadata.csv"

    if shard_n is not None:
        # Distinct per-shard paths so concurrent workers never touch the same
        # HDF5 file. merge_shards.py reassembles them.
        from pathlib import Path as _P
        for attr in ("out", "csv"):
            p = _P(getattr(args, attr))
            setattr(args, attr,
                    str(p.with_name(f"{p.stem}.shard{shard_i}of{shard_n}"
                                    f"{p.suffix}")))

    # plant_positions() is deterministic and touches no RNG, so building it
    # before the estimate cannot shift any random stream.
    plants = plant_positions()

    if turbulent:
        # Pass the plants so the estimate is measured on this host rather than
        # assumed. --no-measure falls back to a fixed throughput assumption.
        estimate_runtime_turbulent(args.dx,
                                   plants=None if args.no_measure else plants)
    else:
        estimate_runtime(args.dx)
    if args.estimate_only:
        return

    rng = np.random.default_rng(SEED)
    np.random.seed(SEED)

    print(f"[info] {len(plants)} plants on {SPACING} m grid")

    g = make_voc_grid(args.dx, plants)
    print(f"[info] VOC grid: {g.nx} x {g.ny} x {g.nz} "
          f"(solid cells: {int(g.solid.sum())})")

    if turbulent:
        # Turbulent scenarios are indexed 52..63 so they never collide with the
        # laminar 52 when the two files are loaded together.
        raw = build_turbulent_scenarios()
        index_offset = len(build_scenarios())
        scenarios = [tuple(s[:6]) for s in raw]
        turb_specs = [s[6] for s in raw]
    else:
        index_offset = 0
        scenarios = build_scenarios()
        turb_specs = [None] * len(scenarios)

    # Carry the scenario's position in the full batch explicitly, so that
    # --limit and --shard cannot change any scenario's index (and therefore
    # its group name, its RNG streams, or its laminar twin).
    local_ids = list(range(len(scenarios)))

    if args.limit:
        local_ids = local_ids[:args.limit]

    if shard_n is not None:
        local_ids = [i for i in local_ids if i % shard_n == shard_i]
        print(f"[shard] {shard_i}/{shard_n}: {len(local_ids)} scenarios "
              f"-> indices {[i + index_offset for i in local_ids]}")
        if not local_ids:
            print("[shard] nothing to do for this shard")

    if turbulent:
        csv_rows = [("scenario_index", "transmitter_x", "transmitter_y",
                     "wind_dir_x", "wind_dir_y", "wind_speed",
                     "turb_intensity", "turb_T_L", "D_turb", "laminar_twin")]
    else:
        csv_rows = [("scenario_index", "transmitter_x", "transmitter_y",
                     "wind_dir_x", "wind_dir_y", "wind_speed")]

    # `--resume` appends and skips completed scenarios; otherwise truncate.
    h5_mode = "a" if args.resume else "w"
    with h5py.File(args.out, h5_mode) as h5:
        h5.attrs["random_seed"] = SEED
        h5.attrs["dx_m"] = args.dx
        h5.attrs["domain_m"] = (LX, LY, LZ)
        h5.attrs["sim_time_s"] = SIM_TIME
        h5.attrs["store_dt_s"] = STORE_DT
        h5.attrs["D_voc_m2_s"] = D_VOC
        h5.attrs["emission_flux_nmol_m2_s"] = EMIT_FLUX
        h5.attrs["plant_radius_m"] = PLANT_R
        h5.attrs["plant_height_m"] = PLANT_H
        h5.attrs["plant_spacing_m"] = SPACING
        h5.attrs["c_sound_m_s"] = C_SOUND

        for local_i in local_ids:
            (tx_label, tx_x, tx_y, wd_label, wd_vec, spd) = scenarios[local_i]
            idx = local_i + index_offset
            spec = turb_specs[local_i]
            gname = f"scenario_{idx:02d}"

            if args.resume and gname in h5:
                print(f"[resume] {gname} already present, skipping")
                continue

            tx_snap, tx_idx = snap(tx_x, tx_y, plants)
            keep = np.ones(len(plants), dtype=bool)
            keep[tx_idx] = False
            receivers = plants[keep]

            print(f"\n=== {gname} ({tx_label}/{wd_label}/u={spd}) "
                  f"tx_snap=({tx_snap[0]:.3f},{tx_snap[1]:.3f}) ===")

            u_vec = wd_vec * spd
            g_local = make_voc_grid(args.dx, receivers)

            voc, voc_info = run_voc(
                g_local,
                src_xyz=(tx_snap[0], tx_snap[1], PLANT_H),
                u_vec=u_vec,
                receiver_positions=receivers,
                turb=spec,
                # Distinct per-scenario stream so each turbulence realization
                # is independent yet exactly reproducible.
                seed=SEED + 1000 * (idx + 1),
            )

            # Acoustic phase noise. The laminar batch uses a single
            # sequential stream, so dataset.h5 reproduces bit-for-bit.
            # The turbulent batch derives an independent stream per scenario
            # index instead, which makes the batch invariant to --shard,
            # --limit and --resume.
            acoustic_rng = rng if not turbulent else np.random.default_rng(
                [SEED, 2, idx])
            acoustic_spl, acoustic_toa = run_acoustic(
                tx_snap, receivers, receivers, acoustic_rng)

            grp = h5.create_group(gname)
            grp.create_dataset("voc", data=voc, compression="gzip")
            grp.create_dataset("acoustic", data=acoustic_spl)        # received SPL [dB]
            grp.create_dataset("acoustic_toa", data=acoustic_toa)    # time of arrival [s]
            grp.create_dataset("wind_vector", data=u_vec.astype(np.float32))
            grp.create_dataset("source_location",
                               data=np.array(tx_snap, dtype=np.float32))
            grp.create_dataset("receiver_positions",
                               data=receivers.astype(np.float32))
            grp.attrs["transmitter_label"] = tx_label
            grp.attrs["wind_dir_label"] = wd_label
            grp.attrs["D_eff_m2_s"] = voc_info["D_eff"]
            grp.attrs["solver_dt_s"] = voc_info["dt"]
            grp.attrs["turbulent"] = bool(spec is not None)

            if spec is not None:
                # `wind_vector` above holds the MEAN wind, so every downstream
                # consumer (Stage 2's Green's function in particular) keeps
                # working unchanged. The realized series is stored alongside.
                grp.create_dataset("wind_series", data=voc_info["wind_series"],
                                   compression="gzip")
                grp.attrs["turb_intensity"] = spec["intensity"]
                grp.attrs["turb_T_L_s"] = spec["T_L"]
                grp.attrs["D_turb_m2_s"] = spec["D_turb"]
                # Matched laminar control: same source, same mean wind, I = 0.
                grp.attrs["laminar_twin_index"] = laminar_twin_index(tx_label)

            h5.flush()

            if spec is not None:
                csv_rows.append((idx, float(tx_snap[0]), float(tx_snap[1]),
                                 float(wd_vec[0]), float(wd_vec[1]), spd,
                                 spec["intensity"], spec["T_L"], spec["D_turb"],
                                 laminar_twin_index(tx_label)))
            else:
                csv_rows.append((idx, float(tx_snap[0]), float(tx_snap[1]),
                                 float(wd_vec[0]), float(wd_vec[1]), spd))

    # On resume, keep the header only if we are creating the file fresh.
    from pathlib import Path as _Path
    csv_exists = _Path(args.csv).exists()
    if args.resume and csv_exists:
        with open(args.csv, "a", newline="") as f:
            csv.writer(f).writerows(csv_rows[1:])
    else:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows(csv_rows)

    print(f"\nWrote {args.out} and {args.csv}")

if __name__ == "__main__":
    main()