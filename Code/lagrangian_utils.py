"""
lagrangian_utils.py
===================
Shared Lagrangian particle advection utilities used by both
4_particle_tracking.py (2007-2015) and 9_unified_lagrangian.py (2007-2019).

Contains:
  - load_current_field(): load HYCOM monthly climatology
  - advect_particles():   forward-Euler advection with stochastic diffusion

These functions implement the core physics of the Lagrangian simulation.
Caching, event-loop management, and segment assignment are handled by
the calling scripts.
"""

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

# ---------------------------------------------------------------------------
# Default parameters (can be overridden by caller)
# ---------------------------------------------------------------------------
N_PARTICLES      = 100
PERTURBATION_DEG = 0.1
DT_HOURS         = 6
DURATION_DAYS    = 60
K_H              = 50     # horizontal eddy diffusivity (m²/s)
BBOX_LAT         = (0, 35)
BBOX_LON         = (-120, -55)


def load_current_field(nc_path):
    """Load HYCOM monthly climatology and build interpolators.

    Parameters
    ----------
    nc_path : Path
        Path to the HYCOM NetCDF climatology file.

    Returns
    -------
    dict with keys 'u', 'v' (month → RegularGridInterpolator), 'lats', 'lons'.
    """
    print(f"  Loading HYCOM currents from {nc_path.name}...")
    ds = xr.open_dataset(nc_path)

    # Identify variable names (HYCOM uses 'u'/'v'; legacy OSCAR used 'um'/'vm')
    u_var = "um" if "um" in ds else "u"
    v_var = "vm" if "vm" in ds else "v"

    lats = ds["latitude"].values
    lons = ds["longitude"].values

    # Convert 0-360 longitudes to -180/180 if needed
    lon_sort_idx = None
    if lons.max() > 180:
        lons = np.where(lons > 180, lons - 360, lons)
        lon_sort_idx = np.argsort(lons)
        lons = lons[lon_sort_idx]

    # Build one interpolator per month
    u_interps = {}
    v_interps = {}
    for m in range(1, 13):
        sel = ds.sel(month=m) if "month" in ds.dims else ds.isel(month=m - 1)
        u_data = sel[u_var].values.squeeze()
        v_data = sel[v_var].values.squeeze()

        if lon_sort_idx is not None:
            u_data = u_data[:, lon_sort_idx]
            v_data = v_data[:, lon_sort_idx]

        u_data = np.nan_to_num(u_data, nan=0.0)
        v_data = np.nan_to_num(v_data, nan=0.0)

        u_interps[m] = RegularGridInterpolator(
            (lats, lons), u_data, method="linear",
            bounds_error=False, fill_value=0.0
        )
        v_interps[m] = RegularGridInterpolator(
            (lats, lons), v_data, method="linear",
            bounds_error=False, fill_value=0.0
        )

    ds.close()
    print(f"  Current field: {len(lats)} x {len(lons)}, 12 months")
    return {"u": u_interps, "v": v_interps, "lats": lats, "lons": lons}


def advect_particles(lat0, lon0, month0, current_field, rng,
                     n_particles=N_PARTICLES,
                     duration_days=DURATION_DAYS,
                     dt_hours=DT_HOURS,
                     k_h=K_H,
                     perturbation_deg=PERTURBATION_DEG,
                     bbox_lat=BBOX_LAT,
                     bbox_lon=BBOX_LON):
    """Advect particles from (lat0, lon0) using forward-Euler + stochastic diffusion.

    Parameters
    ----------
    lat0, lon0 : float
        Release coordinates (degrees).
    month0 : int
        Calendar month of release (1-12).
    current_field : dict
        Output of load_current_field().
    rng : numpy.random.Generator
        Random number generator for reproducibility.
    n_particles : int
        Number of particles per event.
    duration_days : int
        Advection duration in days.
    dt_hours : int
        Timestep in hours.
    k_h : float
        Horizontal eddy diffusivity (m²/s).
    perturbation_deg : float
        Initial position perturbation (degrees).
    bbox_lat, bbox_lon : tuple
        Bounding box for clamping (min, max).

    Returns
    -------
    np.ndarray of shape (n_particles, 2) — final (lat, lon) positions.
    """
    # Input validation
    if np.isnan(lat0) or np.isnan(lon0):
        raise ValueError(f"NaN release coordinates: lat={lat0}, lon={lon0}")
    if not (1 <= month0 <= 12):
        raise ValueError(f"month0 must be 1-12, got {month0}")

    dt_s = dt_hours * 3600
    n_steps = int(duration_days * 24 / dt_hours)

    # Initialize with perturbation
    lats = lat0 + rng.uniform(-perturbation_deg, perturbation_deg, n_particles)
    lons = lon0 + rng.uniform(-perturbation_deg, perturbation_deg, n_particles)

    for step in range(n_steps):
        # Current month (advance month as days progress)
        day = step * dt_hours / 24
        month = ((month0 - 1) + int(day // 30)) % 12 + 1

        # Interpolate currents at particle positions
        pts = np.column_stack([lats, lons])
        u = current_field["u"][month](pts)  # m/s eastward
        v = current_field["v"][month](pts)  # m/s northward

        # Convert m/s to degrees/step
        cos_lat = np.cos(np.radians(lats))
        cos_lat = np.maximum(cos_lat, 0.01)
        dlon = u * dt_s / (111320.0 * cos_lat)
        dlat = v * dt_s / 110540.0

        # Stochastic sub-grid diffusion (Brownian motion)
        noise_scale = np.sqrt(2 * k_h * dt_s)
        dlon += noise_scale * rng.standard_normal(n_particles) / (111320.0 * cos_lat)
        dlat += noise_scale * rng.standard_normal(n_particles) / 110540.0

        # Update positions
        lons += dlon
        lats += dlat

        # Clamp to domain
        lats = np.clip(lats, bbox_lat[0] - 5, bbox_lat[1] + 5)
        lons = np.clip(lons, bbox_lon[0] - 10, bbox_lon[1] + 10)

    return np.column_stack([lats, lons])
