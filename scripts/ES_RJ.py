#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERA5 overlaid map - RJ/ES case (March 2024)

Layers (bottom to top):
1. IVT (kg m-1 s-1)                -> shading (the only filled layer)
2. MSLP (hPa)                      -> thin gray contours
3. 250 hPa streamlines             -> dark gray, low density
4. 250 hPa divergence (1e-5 s-1)   -> magenta contours, positive values only
5. 10 m wind                       -> sparse arrows (only above a speed threshold)
(optional) 500 hPa omega           -> dashed blue contours, ascent only

ERA5 input files (NetCDF):
  SINGLE_LEVELS_FILE  : msl, u10, v10, viwve, viwvn
  PRESSURE_LEVELS_FILE: u, v (250 hPa) [+ optional d (divergence) and w (500 hPa omega)]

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
SINGLE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/ES_RJ/era5_single_levels.nc"  # ERA5 surface / single-level fields
PRESSURE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/ES_RJ/era5_pressure_levels.nc"  # ERA5 pressure-level fields

TIME = "2024-03-23T00:00"                   # date/time to plot (UTC)
EXTENT = [-70, -10, -40, -10]               # map domain: [lon_min, lon_max, lat_min, lat_max]
OUTFILE = "/home/guimeteo/Downloads/Casos/ES_RJ/mapa_era5_2024-03-23_00UTC.png"  # output figure path

SHOW_MSLP = False                           # mean sea level pressure
SHOW_STREAM_250 = True                      # 250 hPa streamlines
SHOW_DIV_250 = True                         # 250 hPa divergence
SHOW_WIND_10M = True                        # 10 m wind arrows
SHOW_OMEGA_500 = False                      # 500 hPa vertical velocity

IVT_LEVELS = np.arange(150, 1001, 50)       # kg m-1 s-1 (values below the first level are not shaded)
DIV_LEVELS = [3, 4, 5, 6]                   # x1e-5 s-1 (positive = divergence)
MSLP_INTERVAL = 4                           # hPa
WIND_MIN_SPEED = 8.0                        # m/s; weaker winds are hidden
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


# Horizontal divergence on the sphere, using centered finite differences:
# div = 1/(R cos(lat)) * [du/dlon + d(v cos(lat))/dlat]
def divergence(u, v):
    """Spherical horizontal divergence (s-1)."""
    R = 6.371e6
    lat = np.deg2rad(u.lat.values)
    lon = np.deg2rad(u.lon.values)
    coslat = np.cos(lat)[:, None]
    dudx = np.gradient(u.values, lon, axis=1) / (R * coslat)
    dvcos_dy = np.gradient(v.values * coslat, lat, axis=0) / (R * coslat)
    return xr.DataArray(dudx + dvcos_dy, coords=u.coords, dims=u.dims)


# ------------------------------ DATA ------------------------------
# Open both datasets and keep only the requested time
sl = _select_time(_std_coords(xr.open_dataset(SINGLE_LEVELS_FILE)), TIME)
pl = _select_time(_std_coords(xr.open_dataset(PRESSURE_LEVELS_FILE)), TIME)

# Crop to the map domain plus a 2° margin, to avoid gaps at the edges
pad = 2
sl = sl.sel(lon=slice(EXTENT[0] - pad, EXTENT[1] + pad),
            lat=slice(EXTENT[2] - pad, EXTENT[3] + pad))
pl = pl.sel(lon=slice(EXTENT[0] - pad, EXTENT[1] + pad),
            lat=slice(EXTENT[2] - pad, EXTENT[3] + pad))

# IVT magnitude from its eastward and northward components
ivte = _pick(sl, ["viwve", "p71.162"])
ivtn = _pick(sl, ["viwvn", "p72.162"])
if ivte is None or ivtn is None:
    raise KeyError("Não achei viwve/viwvn (fluxo vertical integrado de vapor) no arquivo de superfície.")
ivt = np.hypot(ivte, ivtn)

# 10 m wind and MSLP (Pa -> hPa)
u10, v10 = sl["u10"], sl["v10"]
mslp = sl["msl"] / 100.0

# 250 hPa fields
p250 = pl.sel(level=250)
u250, v250 = p250["u"], p250["v"]

# Use ERA5 divergence if present; otherwise compute it from u and v
div250 = _pick(p250, ["d", "divergence"])
if div250 is None:
    div250 = divergence(u250, v250)
div250 = div250 * 1e5

# 500 hPa omega (optional)
omega500 = None
if SHOW_OMEGA_500:
    w = _pick(pl, ["w"])
    if w is not None:
        omega500 = w.sel(level=500)

# ------------------------------ FIGURE ------------------------------
# Create the figure and the map axes
proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(11, 9), dpi=150)
ax = plt.axes(projection=proj)
ax.set_extent(EXTENT, crs=proj)

# Background and geographic borders (zorder keeps borders above the data)
ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor="#e9f1f7", zorder=0)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, zorder=6)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#555555", zorder=6)
ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.3, edgecolor="#777777", zorder=6)

# IVT shading
cmap_ivt = mcolors.ListedColormap(
    plt.get_cmap("YlGnBu")(np.linspace(0.15, 1.0, len(IVT_LEVELS))))
cf = ax.contourf(ivt.lon, ivt.lat, ivt, levels=IVT_LEVELS, cmap=cmap_ivt,
                 extend="max", alpha=0.85, transform=proj, zorder=1)
cb = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, shrink=0.8, aspect=40)
cb.set_label("IVT (kg m$^{-1}$ s$^{-1}$)")
cb.set_ticks(IVT_LEVELS[::2])

legend_items = [Line2D([0], [0], color=cmap_ivt(0.8), lw=6, label="IVT (shaded)")]

# MSLP contours
if SHOW_MSLP:
    lv = np.arange(np.floor(float(mslp.min()) / MSLP_INTERVAL) * MSLP_INTERVAL,
                   np.ceil(float(mslp.max()) / MSLP_INTERVAL) * MSLP_INTERVAL + 1,
                   MSLP_INTERVAL)
    cs = ax.contour(mslp.lon, mslp.lat, mslp, levels=lv, colors="#6b6b6b",
                    linewidths=0.6, transform=proj, zorder=2)
    ax.clabel(cs, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#6b6b6b", lw=1,
                               label=f"MSLP ({MSLP_INTERVAL} hPa)"))

# 250 hPa streamlines
if SHOW_STREAM_250:
    s = STREAM_STEP
    ax.streamplot(u250.lon.values[::s], u250.lat.values[::s],
                  u250.values[::s, ::s], v250.values[::s, ::s],
                  transform=proj, color="#2b2b2b", linewidth=0.6, density=1.0,
                  arrowsize=0.7, zorder=3)
    legend_items.append(Line2D([0], [0], color="#2b2b2b", lw=1,
                               label="250 hPa Streamlines"))

# 250 hPa divergence (positive values only)
if SHOW_DIV_250:
    cd = ax.contour(div250.lon, div250.lat, div250, levels=DIV_LEVELS,
                    colors="#c2185b", linewidths=1.3, transform=proj, zorder=4)
    ax.clabel(cd, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#c2185b", lw=1.5,
                               label="250 hPa Divergence (×10$^{-5}$ s$^{-1}$)"))

# 500 hPa omega (ascending motion only)
if omega500 is not None:
    ax.contour(omega500.lon, omega500.lat, omega500, levels=[-1.0, -0.5, -0.25],
               colors="#1f4fd8", linewidths=1.0, linestyles="--",
               transform=proj, zorder=4)
    legend_items.append(Line2D([0], [0], color="#1f4fd8", lw=1, ls="--",
                               label="500 hPa Omega (−0.25/−0.5/−1 Pa/s)"))

# 10 m wind: subsampled, and only where speed reaches the threshold
if SHOW_WIND_10M:
    st = WIND_STEP
    lon2, lat2 = np.meshgrid(u10.lon.values[::st], u10.lat.values[::st])
    uu = u10.values[::st, ::st].copy()
    vv = v10.values[::st, ::st].copy()
    spd = np.hypot(uu, vv)
    uu[spd < WIND_MIN_SPEED] = np.nan
    vv[spd < WIND_MIN_SPEED] = np.nan
    ax.quiver(lon2, lat2, uu, vv, transform=proj, color="black",
              scale=250, width=0.003, headwidth=4, zorder=5)
    legend_items.append(Line2D([0], [0], color="black", lw=1.5,
                               label=f"10m Wind (≥ {WIND_MIN_SPEED:.0f} m/s)"))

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
ax.set_title(f"IVT, 10m Wind and 250 hPa circulation\n{t_str} UTC", fontsize=12)

# Save the figure; bbox_inches="tight" keeps the outside legend from being cut off
plt.savefig(OUTFILE, bbox_inches="tight")
print(f"Figura salva em: {OUTFILE}")
plt.show()
