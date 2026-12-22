#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERA5 overlaid map - upper-level low + easterly moisture/trade winds (February 4, 2025)

Layers:
A) Low-level moisture, chosen with SHADE_VAR:
        "ivt"    -> IVT (kg m-1 s-1)  [default]
        "tcwv"   -> precipitable water (mm)
        "mfc925" -> 925 hPa moisture flux convergence (g kg-1 day-1)
B) Upper-level forcing (UPPER_FORCING), always with 250 hPa streamlines:
        "omega_contour" -> 500 hPa omega as dashed blue contours
        "omega_shaded"  -> 500 hPa omega as blue shading (moisture then switches to
                           green contours, so there are never two shaded layers)
        "div"           -> 250 hPa divergence as magenta contours
        "none"          -> streamlines only
C) 925 hPa wind -> sparse black arrows (SHOW_WIND_LOW)

ERA5 input files (NetCDF):
  SINGLE_LEVELS_FILE  : viwve, viwvn, tcwv, sp
  PRESSURE_LEVELS_FILE: u, v (250 and 925 hPa), w (500 hPa), q (925 hPa, only for
                        mfc925), d (250 hPa, optional)

Dependencies: xarray, netCDF4, numpy, matplotlib, cartopy
"""

# Numerical and data handling
import numpy as np
import xarray as xr

# Plotting and map projection
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# =========================== CONFIGURATION ===========================
SINGLE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/PE/era5_single_levels.nc"  # ERA5 surface / single-level fields
PRESSURE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/PE/era5_pressure_levels.nc"  # ERA5 pressure-level fields

TIME = "2025-02-04T18:00"                   # date/time to plot (UTC)
EXTENT = [-65, -15, -25, 0]                 # map domain: [lon_min, lon_max, lat_min, lat_max]
OUTFILE = "/home/guimeteo/Downloads/Casos/PE/map_era5_ull_2025-02-04_18UTC.png"  # output figure path

SHADE_VAR = "ivt"                           # main moisture field (see header)
UPPER_FORCING = "none"                      # "omega_contour" | "omega_shaded" | "div" | "none"
SHOW_WIND_LOW = True                        # low-level wind arrows
LOW_LEVEL = 925                             # low-level pressure (hPa)

IVT_LEVELS = np.arange(150, 701, 50)        # kg m-1 s-1 (values below the first level are not shaded)
TCWV_LEVELS = np.arange(35, 66, 3)          # mm
MFC_LEVELS = np.arange(1, 11, 1)            # g kg-1 day-1 (convergence only)
OMEGA_LEVELS = [-0.6, -0.4, -0.2]           # Pa/s (negative = ascent)
DIV_LEVELS = [1, 2, 3, 4, 6]                # x1e-5 s-1 (positive = divergence)
WIND_MIN_SPEED = 5.0                        # m/s; weaker winds are hidden
WIND_STEP = 8                               # plot one arrow every N grid points (8 x 0.25° = 2°)
STREAM_STEP = 2                             # grid subsampling for streamplot
# ====================================================================


# Harmonize coordinate names (old and new CDS formats), convert longitudes
# from 0-360 to -180-180 when needed, and sort both axes in ascending order
def _std_coords(ds):
    ren = {}
    for old, new in [("valid_time", "time"), ("pressure_level", "level"),
                     ("latitude", "lat"), ("longitude", "lon")]:
        if old in ds.coords or old in ds.dims:
            ren[old] = new
    ds = ds.rename(ren)
    if float(ds.lon.max()) > 180:
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180))
    return ds.sortby("lon").sortby("lat")


# Return the first variable found among several possible names (or None)
def _pick(ds, names):
    for n in names:
        if n in ds:
            return ds[n]
    return None


# Select the time step closest to the requested one
def _select_time(ds, t):
    if "time" in ds.dims:
        return ds.sel(time=np.datetime64(t), method="nearest")
    return ds


# Centered n x n moving average, used to reduce small-scale noise
def _smooth(da, n=3):
    return da.rolling(lat=n, lon=n, center=True, min_periods=1).mean()


# Horizontal divergence on the sphere, using centered finite differences:
# div = 1/(R cos(lat)) * [du/dlon + d(v cos(lat))/dlat]
def divergence(u, v):
    """Spherical horizontal divergence (s-1)."""
    R = 6.371e6
    lat, lon = np.deg2rad(u.lat.values), np.deg2rad(u.lon.values)
    coslat = np.cos(lat)[:, None]
    dudx = np.gradient(u.values, lon, axis=1) / (R * coslat)
    dvc = np.gradient(v.values * coslat, lat, axis=0) / (R * coslat)
    return xr.DataArray(dudx + dvc, coords=u.coords, dims=u.dims)


# ------------------------------ DATA ------------------------------
# Open both datasets and keep only the requested time
sl = _select_time(_std_coords(xr.open_dataset(SINGLE_LEVELS_FILE)), TIME)
pl = _select_time(_std_coords(xr.open_dataset(PRESSURE_LEVELS_FILE)), TIME)

# Crop to the map domain plus a 2° margin, to avoid gaps at the edges
pad = 2
box = dict(lon=slice(EXTENT[0] - pad, EXTENT[1] + pad),
           lat=slice(EXTENT[2] - pad, EXTENT[3] + pad))
sl, pl = sl.sel(**box), pl.sel(**box)

sp = _pick(sl, ["sp"])

# True where the pressure level is below the ground (surface pressure < level)
def below_ground(level_hpa):
    if sp is None:
        return None
    return sp < (level_hpa * 100.0)

# Low-level moisture field
low = pl.sel(level=LOW_LEVEL)

# Build the selected moisture field and its color settings
if SHADE_VAR == "ivt":
    # Eastward and northward components of the vapor transport
    ivte, ivtn = _pick(sl, ["viwve"]), _pick(sl, ["viwvn"])
    if ivte is None or ivtn is None:
        raise KeyError("Faltam viwve/viwvn no arquivo de superfície.")
    moist = np.hypot(ivte, ivtn)
    m_levels, m_label, m_ext = IVT_LEVELS, "IVT (kg m$^{-1}$ s$^{-1}$)", "max"
elif SHADE_VAR == "tcwv":
    moist = sl["tcwv"]
    m_levels, m_label, m_ext = TCWV_LEVELS, "Precipitable Water (mm)", "both"
elif SHADE_VAR == "mfc925":
    # Moisture flux convergence = -div(qV), converted to g/kg/day
    mfc = -divergence(low["q"] * low["u"], low["q"] * low["v"]) * 1e3 * 86400.0
    moist = _smooth(mfc, 5)
    bg = below_ground(LOW_LEVEL)
    if bg is not None:
        moist = moist.where(~bg)
    m_levels, m_label, m_ext = MFC_LEVELS, "925 hPa Moisture Convergence (g kg$^{-1}$ day$^{-1}$)", "max"
else:
    raise ValueError("SHADE_VAR deve ser 'ivt', 'tcwv' ou 'mfc925'.")

# 250 hPa fields
p250 = pl.sel(level=250)
u250, v250 = p250["u"], p250["v"]

# 500 hPa vertical velocity (omega, Pa/s)
omega500 = _smooth(pl["w"].sel(level=500), 3) if UPPER_FORCING.startswith("omega") else None
div250 = None
if UPPER_FORCING == "div":
    # Use ERA5 divergence if present; otherwise compute it from u and v
    d = _pick(p250, ["d", "divergence"])
    d = d if d is not None else divergence(u250, v250)
    div250 = _smooth(d * 1e5, 3)

# Low-level wind, masked where the level is below the ground
u_low = v_low = None
if SHOW_WIND_LOW:
    u_low, v_low = low["u"], low["v"]
    bg = below_ground(LOW_LEVEL)
    if bg is not None:
        u_low, v_low = u_low.where(~bg), v_low.where(~bg)

# ------------------------------ FIGURE ------------------------------
# Create the figure and the map axes
proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(11, 9), dpi=150)
ax = plt.axes(projection=proj)
ax.set_extent(EXTENT, crs=proj)

# Background and geographic borders (zorder keeps borders above the data)
ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor="#e9f1f7", zorder=0)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, zorder=7)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#555555", zorder=7)
ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.35, edgecolor="#777777", zorder=7)

legend_items = []
moist_name = m_label.split(" (")[0]

# Moisture as contours + omega shading, or moisture as shading
if UPPER_FORCING == "omega_shaded":
    cm = ax.contour(moist.lon, moist.lat, moist, levels=m_levels[::2], colors="#2e7d32",
                    linewidths=1.0, transform=proj, zorder=3)
    ax.clabel(cm, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#2e7d32", lw=1.2, label=f"{moist_name} (contours)"))
    cf = ax.contourf(omega500.lon, omega500.lat, omega500, levels=[-2, -0.6, -0.4, -0.2],
                     colors=["#1f4fd8", "#5b84ea", "#a9bff5"], alpha=0.6, transform=proj, zorder=1)
    cb = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.8, aspect=40,
                      ticks=[-2, -0.6, -0.4, -0.2])
    cb.set_label("500 hPa Omega (Pa s$^{-1}$) – upward motion")
else:
    cmap = mcolors.ListedColormap(plt.get_cmap("YlGnBu")(np.linspace(0.15, 1.0, len(m_levels))))
    cf = ax.contourf(moist.lon, moist.lat, moist, levels=m_levels, cmap=cmap,
                     extend=m_ext, alpha=0.85, transform=proj, zorder=1)
    cb = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.8, aspect=40)
    cb.set_label(m_label)
    legend_items.append(Line2D([0], [0], color=cmap(0.8), lw=6, label=f"{moist_name} (shaded)"))

s = STREAM_STEP
ax.streamplot(u250.lon.values[::s], u250.lat.values[::s],
              u250.values[::s, ::s], v250.values[::s, ::s],
              transform=proj, color="#2b2b2b", linewidth=0.6, density=1.0,
              arrowsize=0.7, zorder=4)
legend_items.append(Line2D([0], [0], color="#2b2b2b", lw=1, label="250 hPa Streamlines"))

# Selected upper-level forcing (shaded omega was already drawn above)
if UPPER_FORCING == "omega_contour":
    ax.contour(omega500.lon, omega500.lat, omega500, levels=OMEGA_LEVELS,
               colors="#1f4fd8", linewidths=1.1, linestyles="--", transform=proj, zorder=5)
    legend_items.append(Line2D([0], [0], color="#1f4fd8", lw=1.2, ls="--",
                               label="500 hPa Omega (−0.2/−0.4/−0.6 Pa/s)"))
elif UPPER_FORCING == "omega_shaded":
    legend_items.append(Line2D([0], [0], color="#5b84ea", lw=6, alpha=0.7,
                               label="500 hPa Omega (shaded)"))
elif UPPER_FORCING == "div":
    cd = ax.contour(div250.lon, div250.lat, div250, levels=DIV_LEVELS,
                    colors="#c2185b", linewidths=1.3, transform=proj, zorder=5)
    ax.clabel(cd, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#c2185b", lw=1.5,
                               label="250 hPa Divergence (×10$^{-5}$ s$^{-1}$)"))

# Low-level wind: subsampled, and only where speed reaches the threshold
if u_low is not None:
    st = WIND_STEP
    lon2, lat2 = np.meshgrid(u_low.lon.values[::st], u_low.lat.values[::st])
    uu, vv = u_low.values[::st, ::st].copy(), v_low.values[::st, ::st].copy()
    spd = np.hypot(uu, vv)
    uu[spd < WIND_MIN_SPEED] = np.nan
    vv[spd < WIND_MIN_SPEED] = np.nan
    ax.quiver(lon2, lat2, uu, vv, transform=proj, color="black",
              scale=200, width=0.003, headwidth=4, zorder=6)
    legend_items.append(Line2D([0], [0], color="black", lw=1.5,
                               label=f"{LOW_LEVEL} hPa Wind (≥ {WIND_MIN_SPEED:.0f} m/s)"))

# Gridlines with labels on the left and bottom only
gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.6, linestyle=":")
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LONGITUDE_FORMATTER
gl.yformatter = LATITUDE_FORMATTER

# Legend outside the map, on the right
ax.legend(handles=legend_items, loc="center left", bbox_to_anchor=(1.02, 0.5), 
          fontsize=8, framealpha=0.9, borderaxespad=0.)

# Title with date and time
t_str = np.datetime_as_string(np.datetime64(TIME), unit="m").replace("T", " ")
ax.set_title(f"925 hPa winds, IVT and 250 hPa streamlines\n{t_str} UTC", fontsize=12)

# Save the figure; bbox_inches="tight" keeps the outside legend from being cut off
plt.savefig(OUTFILE, bbox_inches="tight")
print(f"Figure saved at: {OUTFILE}")
plt.show()
