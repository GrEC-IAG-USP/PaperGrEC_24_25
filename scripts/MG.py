#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERA5 overlaid map - SACZ / storms in MG (January 12-13, 2025)

Layers (bottom to top):
1. Shading, chosen with SHADE_VAR:
        "ivt"    -> IVT (kg m-1 s-1)  [default]
        "tcwv"   -> precipitable water (mm)
        "mfc850" -> 850 hPa moisture flux convergence (g kg-1 day-1)
2. Topography (m)                  -> thin dotted brown contours
3. 250 hPa streamlines             -> dark gray, low density
4. 250 hPa divergence (1e-5 s-1)   -> magenta contours (positive only)
5. 500 hPa omega (Pa/s)            -> dashed blue contours or shading (OMEGA_STYLE)
6. CAPE (J/kg)                     -> orange contours
7. 850 hPa wind                    -> sparse black arrows (above a threshold)

Note: ERA5 does not provide MLCAPE. Its 'cape' field follows the IFS definition
(most unstable parcel in the lower levels) and is used as an instability proxy.

ERA5 input files (NetCDF):
  SINGLE_LEVELS_FILE  : cape, z (surface geopotential), tcwv, viwve, viwvn
  PRESSURE_LEVELS_FILE: u, v (250 and 850 hPa), w (500 hPa), q (850 hPa, only for
                        mfc850), d (250 hPa, optional; computed if absent)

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
SINGLE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/MG/era5_single_levels.nc"  # ERA5 surface / single-level fields
PRESSURE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/MG/era5_pressure_levels.nc"  # ERA5 pressure-level fields

TIME = "2025-01-13T06:00"                   # date/time to plot (UTC)
EXTENT = [-70, -10, -35, -10]               # map domain: [lon_min, lon_max, lat_min, lat_max]
OUTFILE = "/home/guimeteo/Downloads/Casos/MG/map_era5_sacz_2025-01-13_00UTC.png"  # output figure path

SHADE_VAR = "ivt"                           # main moisture field (see header)
OMEGA_STYLE = "contour"                     # "contour" | "shaded"

SHOW_TOPO = True                            # terrain height contours
SHOW_STREAM_250 = True                      # 250 hPa streamlines
SHOW_DIV_250 = False                        # 250 hPa divergence
SHOW_OMEGA_500 = True                       # 500 hPa vertical velocity
SHOW_CAPE = False                           # CAPE contours
SHOW_WIND_850 = True                        # 850 hPa wind arrows (LLJ)

IVT_LEVELS = np.arange(150, 801, 50)        # kg m-1 s-1 (values below the first level are not shaded)
TCWV_LEVELS = np.arange(35, 66, 3)          # mm
MFC_LEVELS = np.arange(1, 11, 1)            # g kg-1 day-1 (convergence only)
DIV_LEVELS = [3, 4, 5, 6]                   # x1e-5 s-1 (positive = divergence)
OMEGA_LEVELS = [-0.6, -0.4, -0.2]           # Pa/s (negative = ascent)
CAPE_LEVELS = [1000, 2000]                  # J/kg
TOPO_LEVELS = [500, 1000]                   # m
WIND_MIN_SPEED = 5.0                        # m/s; weaker winds are hidden
WIND_STEP = 8                               # plot one arrow every N grid points (8 x 0.25° = 2°)
STREAM_STEP = 2                             # grid subsampling for streamplot
MASK_850_ABOVE_M = 1500                     # hide 850 hPa wind over terrain above this height (m), e.g. the Andes

VALE_DO_ACO_LAT = -19.475833                # Vale do Aço (MG) marker
VALE_DO_ACO_LON = -42.527222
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

# Terrain height from surface geopotential (z / g)
topo = None
zsfc = _pick(sl, ["z"])
if zsfc is not None:
    topo = zsfc / 9.80665

# Build the selected moisture field and its color settings
if SHADE_VAR == "ivt":
    # Eastward and northward components of the vapor transport
    ivte, ivtn = _pick(sl, ["viwve"]), _pick(sl, ["viwvn"])
    if ivte is None or ivtn is None:
        raise KeyError("Faltam viwve/viwvn no arquivo de superfície.")
    shade = np.hypot(ivte, ivtn)
    shade_levels, shade_cmap, shade_label, shade_ext = IVT_LEVELS, "YlGnBu", "IVT (kg m$^{-1}$ s$^{-1}$)", "max"
elif SHADE_VAR == "tcwv":
    shade = sl["tcwv"]
    shade_levels, shade_cmap, shade_label, shade_ext = TCWV_LEVELS, "YlGnBu", "Precipitable Water (mm)", "both"
elif SHADE_VAR == "mfc850":
    p850 = pl.sel(level=850)
    q, u8, v8 = p850["q"], p850["u"], p850["v"]

    # Moisture flux convergence = -div(qV), converted to g/kg/day
    mfc = -divergence(q * u8, q * v8) * 1e3 * 86400.0
    shade = _smooth(mfc, 5)
    shade_levels, shade_cmap, shade_label, shade_ext = MFC_LEVELS, "YlGnBu", "850 hPa Moisture Convergence (g kg$^{-1}$ day$^{-1}$)", "max"
else:
    raise ValueError("SHADE_VAR deve ser 'ivt', 'tcwv' ou 'mfc850'.")

# 250 hPa fields
p250 = pl.sel(level=250)
u250, v250 = p250["u"], p250["v"]

# Use ERA5 divergence if present; otherwise compute it from u and v
div250 = _pick(p250, ["d", "divergence"])
if div250 is None:
    div250 = divergence(u250, v250)
div250 = _smooth(div250 * 1e5, 3)

# 500 hPa vertical velocity (omega, Pa/s)
omega500 = _smooth(pl["w"].sel(level=500), 3) if SHOW_OMEGA_500 else None

# 850 hPa wind, masked where the level is below the ground
u850 = v850 = None
if SHOW_WIND_850:
    p850 = pl.sel(level=850)
    u850, v850 = p850["u"], p850["v"]
    if topo is not None:
        mask = topo.interp(lat=u850.lat, lon=u850.lon) > MASK_850_ABOVE_M
        u850, v850 = u850.where(~mask), v850.where(~mask)

# CAPE (only loaded when enabled)
cape = _pick(sl, ["cape"]) if SHOW_CAPE else None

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

# Main shading (moisture field)
base = plt.get_cmap(shade_cmap)
cmap_sh = mcolors.ListedColormap(base(np.linspace(0.15, 1.0, len(shade_levels))))
cf = ax.contourf(shade.lon, shade.lat, shade, levels=shade_levels, cmap=cmap_sh,
                 extend=shade_ext, alpha=0.85, transform=proj, zorder=1)
cb = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.8, aspect=40)
cb.set_label(shade_label)
legend_items = [Line2D([0], [0], color=cmap_sh(0.8), lw=6, label=shade_label.split(" (")[0] + " (shaded)")]

# Topography contours
if SHOW_TOPO and topo is not None:
    ax.contour(topo.lon, topo.lat, topo, levels=TOPO_LEVELS, colors="#8d6e63",
               linewidths=0.6, linestyles=":", alpha=0.8, transform=proj, zorder=2)
    legend_items.append(Line2D([0], [0], color="#8d6e63", lw=1, ls=":", label="Topography (500/1000 m)"))

# 250 hPa streamlines
if SHOW_STREAM_250:
    s = STREAM_STEP
    ax.streamplot(u250.lon.values[::s], u250.lat.values[::s],
                  u250.values[::s, ::s], v250.values[::s, ::s],
                  transform=proj, color="#2b2b2b", linewidth=0.6, density=1.0,
                  arrowsize=0.7, zorder=3)
    legend_items.append(Line2D([0], [0], color="#2b2b2b", lw=1, label="250 hPa Streamlines"))

# 250 hPa divergence (positive values only)
if SHOW_DIV_250:
    cd = ax.contour(div250.lon, div250.lat, div250, levels=DIV_LEVELS,
                    colors="#c2185b", linewidths=1.3, transform=proj, zorder=4)
    ax.clabel(cd, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#c2185b", lw=1.5,
                               label="250 hPa Divergence (×10$^{-5}$ s$^{-1}$)"))

# 500 hPa omega (ascending motion only)
if omega500 is not None:
    if OMEGA_STYLE == "shaded":
        ax.contourf(omega500.lon, omega500.lat, omega500, levels=[-2, -0.6, -0.4, -0.2],
                    colors=["#1f4fd8", "#5b84ea", "#a9bff5"], alpha=0.35,
                    transform=proj, zorder=2)
        legend_items.append(Line2D([0], [0], color="#5b84ea", lw=6, alpha=0.5,
                                   label="500 hPa Omega < −0.2 Pa/s"))
    else:
        ax.contour(omega500.lon, omega500.lat, omega500, levels=OMEGA_LEVELS,
                   colors="#1f4fd8", linewidths=1.0, linestyles="--", transform=proj, zorder=4)
        legend_items.append(Line2D([0], [0], color="#1f4fd8", lw=1, ls="--",
                                   label="500 hPa Omega (−0.2/−0.4/−0.6 Pa/s)"))

# CAPE contours
if cape is not None:
    cc = ax.contour(cape.lon, cape.lat, _smooth(cape, 3), levels=CAPE_LEVELS,
                    colors="#e65100", linewidths=1.5, transform=proj, zorder=5)
    ax.clabel(cc, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#e65100", lw=1.8, label="CAPE (1000 and 2000 J/kg)"))

# 850 hPa wind: subsampled, and only where speed reaches the threshold
if u850 is not None:
    st = WIND_STEP
    lon2, lat2 = np.meshgrid(u850.lon.values[::st], u850.lat.values[::st])
    uu, vv = u850.values[::st, ::st].copy(), v850.values[::st, ::st].copy()
    spd = np.hypot(uu, vv)
    uu[spd < WIND_MIN_SPEED] = np.nan
    vv[spd < WIND_MIN_SPEED] = np.nan
    ax.quiver(lon2, lat2, uu, vv, transform=proj, color="black",
              scale=200, width=0.003, headwidth=4, zorder=6)
    legend_items.append(Line2D([0], [0], color="black", lw=1.5,
                               label=f"850 hPa Wind (≥ {WIND_MIN_SPEED:.0f} m/s)"))

# Vale do Aço marker
ax.plot(VALE_DO_ACO_LON, VALE_DO_ACO_LAT, marker='o', color='red', 
        markeredgecolor='black', markersize=6, transform=proj, zorder=10)
legend_items.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                           markeredgecolor='black', markersize=6, label="Vale do Aço (MG)"))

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
ax.set_title(f"Moisture, instability and vertical movement\n{t_str} UTC", fontsize=12)

# Save the figure; bbox_inches="tight" keeps the outside legend from being cut off
plt.savefig(OUTFILE, bbox_inches="tight")
print(f"Figure saved at: {OUTFILE}")
plt.show()
