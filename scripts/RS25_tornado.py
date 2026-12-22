#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERA5 overlaid map - frontal system and tornado case in PR/RS (November 7, 2025)

Layers:
1. 250 hPa wind speed (jet)   -> purple shading or isotachs (JET_STYLE)
2. Moisture (MOIST_VAR)       -> green contours or shading (MOIST_STYLE):
        "ivt"     -> integrated vapor transport (kg m-1 s-1)
        "ivtconv" -> IVT convergence (mm/day)
   Only one layer can be shaded; if both ask for it, moisture falls back to contours.
3. 250 hPa streamlines        -> dark gray, low density
4. 500 hPa omega (ascent)     -> dashed blue contours
5. MSLP                       -> thin black contours (4 hPa)
6. 1000-500 hPa thickness     -> dashed orange contours (every 60 m)
7. 850 hPa wind (LLJ)         -> sparse arrows
Each optional layer is switched on/off with its SHOW_* flag.

ERA5 input files (NetCDF):
  SINGLE_LEVELS_FILE  : msl, viwve, viwvn, sp
  PRESSURE_LEVELS_FILE: u, v (250 and 850 hPa), w (500 hPa), z (500 and 1000 hPa)

Also marks Rio Bonito do Iguaçu (PR) and Giruá (RS) on the map.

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
SINGLE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/RS25/era5_single_levels.nc"  # ERA5 surface / single-level fields
PRESSURE_LEVELS_FILE = "/home/guimeteo/Downloads/Casos/RS25/era5_pressure_levels.nc"  # ERA5 pressure-level fields

TIME = "2025-11-07T18:00"                   # date/time to plot (UTC)
EXTENT = [-70, -30, -45, -15]               # map domain: [lon_min, lon_max, lat_min, lat_max]
OUTFILE = "/home/guimeteo/Downloads/Casos/RS25/map_era5_front_2024-04-27_18UTC.png"  # output figure path

JET_STYLE = "shaded"                        # "shaded" | "contour"
MOIST_VAR = "ivt"                           # "ivt" | "ivtconv"
MOIST_STYLE = "contour"                     # "contour" | "shaded"

SHOW_STREAM_250 = False                     # 250 hPa streamlines
SHOW_OMEGA_500 = True                       # 500 hPa vertical velocity
SHOW_MSLP = False                           # mean sea level pressure
SHOW_THICKNESS = True                       # 1000-500 hPa thickness
SHOW_WIND_850 = True                        # 850 hPa wind arrows (LLJ)

JET_LEVELS = np.arange(30, 81, 10)          # m/s (shading)
ISOTACH_LEVELS = [40, 50, 60]               # m/s (contours)
IVT_FILL = np.arange(150, 901, 50)          # kg m-1 s-1 (used when IVT is shaded)
IVT_LINES = [250, 400, 600, 800]            # kg m-1 s-1 (used when IVT is contoured)
IVTC_FILL = [5, 10, 20, 30, 40, 60]         # mm/day (convergence only)
OMEGA_LEVELS = [-1.0, -0.6, -0.3]           # Pa/s (negative = ascent)
MSLP_INTERVAL = 4                           # hPa
THICK_LEVELS = np.arange(4800, 5941, 60)    # m
WIND_MIN_SPEED = 10.0                       # m/s; weaker winds are hidden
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

# 250 hPa fields
p250 = pl.sel(level=250)
u250, v250 = p250["u"], p250["v"]

# Jet = wind speed at 250 hPa
jet = np.hypot(u250, v250)

# Eastward and northward components of the vapor transport
ivte, ivtn = _pick(sl, ["viwve"]), _pick(sl, ["viwvn"])
if ivte is None or ivtn is None:
    raise KeyError("Missing viwve/viwvn in surface file.")

# Build the selected moisture field
if MOIST_VAR == "ivt":
    moist = np.hypot(ivte, ivtn)
    m_fill, m_lines, m_name = IVT_FILL, IVT_LINES, "IVT"
    m_label = "IVT (kg m$^{-1}$ s$^{-1}$)"
elif MOIST_VAR == "ivtconv":
    # IVT convergence: kg m-2 s-1 x 86400 = mm/day
    moist = _smooth(-divergence(ivte, ivtn) * 86400.0, 5)
    m_fill, m_lines, m_name = IVTC_FILL, IVTC_FILL, "IVT Convergence"
    m_label = "IVT Convergence (mm day$^{-1}$)"
else:
    raise ValueError("MOIST_VAR must be 'ivt' or 'ivtconv'.")

# Only one shaded layer is allowed: the jet takes priority
if JET_STYLE == "shaded" and MOIST_STYLE == "shaded":
    MOIST_STYLE = "contour"

# 500 hPa vertical velocity (omega, Pa/s)
omega500 = _smooth(pl["w"].sel(level=500), 3) if SHOW_OMEGA_500 else None
mslp = _smooth(sl["msl"] / 100.0, 3) if SHOW_MSLP else None

# 1000-500 hPa thickness: geopotential difference divided by g
thick = None
if SHOW_THICKNESS:
    thick = _smooth((pl["z"].sel(level=500) - pl["z"].sel(level=1000)) / 9.80665, 3)

# 850 hPa wind, masked where the level is below the ground
u850 = v850 = None
if SHOW_WIND_850:
    p850 = pl.sel(level=850)
    u850, v850 = p850["u"], p850["v"]
    sp = _pick(sl, ["sp"])
    if sp is not None:
        bg = sp < 85000.0
        u850, v850 = u850.where(~bg), v850.where(~bg)

# ------------------------------ FIGURE ------------------------------
# Create the figure and the map axes
proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(11, 9), dpi=150)
ax = plt.axes(projection=proj)
ax.set_extent(EXTENT, crs=proj)

# Background and geographic borders (zorder keeps borders above the data)
ax.add_feature(cfeature.LAND, facecolor="#f4f1ea", zorder=0)
ax.add_feature(cfeature.OCEAN, facecolor="#e9f1f7", zorder=0)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, zorder=8)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#555555", zorder=8)
ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.35, edgecolor="#777777", zorder=8)

legend_items = []
cb_target = None

# 250 hPa jet: shading or isotachs
if JET_STYLE == "shaded":
    cmap_j = mcolors.ListedColormap(
        plt.get_cmap("Purples")(np.linspace(0.2, 0.9, len(JET_LEVELS))))
    cfj = ax.contourf(jet.lon, jet.lat, jet, levels=JET_LEVELS, cmap=cmap_j,
                      extend="max", alpha=0.7, transform=proj, zorder=1)
    cb_target = (cfj, "250 hPa Wind Magnitude (m s$^{-1}$)")
    legend_items.append(Line2D([0], [0], color=cmap_j(0.7), lw=6, label="250 hPa Jet (shaded)"))
else:
    ci = ax.contour(jet.lon, jet.lat, jet, levels=ISOTACH_LEVELS, colors="#6a1b9a",
                    linewidths=1.6, transform=proj, zorder=3)
    ax.clabel(ci, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#6a1b9a", lw=1.8, label="250 hPa Isotachs (40/50/60 m/s)"))

# Moisture: shading or contours
if MOIST_STYLE == "shaded":
    cmap_m = mcolors.ListedColormap(
        plt.get_cmap("YlGnBu")(np.linspace(0.15, 1.0, len(m_fill))))
    cfm = ax.contourf(moist.lon, moist.lat, moist, levels=m_fill, cmap=cmap_m,
                      extend="max", alpha=0.85, transform=proj, zorder=1)
    cb_target = (cfm, m_label)
    legend_items.append(Line2D([0], [0], color=cmap_m(0.8), lw=6, label=f"{m_name} (shaded)"))
else:
    cm = ax.contour(moist.lon, moist.lat, moist, levels=m_lines, colors="#2e7d32",
                    linewidths=1.8, transform=proj, zorder=4)
    ax.clabel(cm, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#2e7d32", lw=2, label=f"{m_name} (contours)"))

# Colorbar for whichever layer is shaded
if cb_target is not None:
    cb = plt.colorbar(cb_target[0], ax=ax, orientation="horizontal", pad=0.06,
                      shrink=0.8, aspect=40)
    cb.set_label(cb_target[1])

# 250 hPa streamlines
if SHOW_STREAM_250:
    s = STREAM_STEP
    ax.streamplot(u250.lon.values[::s], u250.lat.values[::s],
                  u250.values[::s, ::s], v250.values[::s, ::s],
                  transform=proj, color="#2b2b2b", linewidth=0.6, density=1.0,
                  arrowsize=0.7, zorder=3)
    legend_items.append(Line2D([0], [0], color="#2b2b2b", lw=1, label="250 hPa Streamlines"))

# 500 hPa omega (ascending motion only)
if omega500 is not None:
    ax.contour(omega500.lon, omega500.lat, omega500, levels=OMEGA_LEVELS,
               colors="#1f4fd8", linewidths=1.1, linestyles="--", transform=proj, zorder=5)
    legend_items.append(Line2D([0], [0], color="#1f4fd8", lw=1.2, ls="--",
                               label="500 hPa Omega (−0.3/−0.6/−1.0 Pa/s)"))

# MSLP contours
if mslp is not None:
    lv = np.arange(np.floor(float(mslp.min()) / MSLP_INTERVAL) * MSLP_INTERVAL,
                   np.ceil(float(mslp.max()) / MSLP_INTERVAL) * MSLP_INTERVAL + 1, MSLP_INTERVAL)
    cs = ax.contour(mslp.lon, mslp.lat, mslp, levels=lv, colors="black",
                    linewidths=0.7, transform=proj, zorder=6)
    ax.clabel(cs, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="black", lw=1, label=f"MSLP ({MSLP_INTERVAL} hPa)"))

# 1000-500 hPa thickness contours
if thick is not None:
    ct = ax.contour(thick.lon, thick.lat, thick, levels=THICK_LEVELS, colors="#e65100",
                    linewidths=1.0, linestyles="--", transform=proj, zorder=6)
    ax.clabel(ct, fmt="%d", fontsize=7, inline=True)
    legend_items.append(Line2D([0], [0], color="#e65100", lw=1.2, ls="--",
                               label="1000–500 hPa Thickness (60 m)"))

# 850 hPa wind: subsampled, and only where speed reaches the threshold
if u850 is not None:
    st = WIND_STEP
    lon2, lat2 = np.meshgrid(u850.lon.values[::st], u850.lat.values[::st])
    uu, vv = u850.values[::st, ::st].copy(), v850.values[::st, ::st].copy()
    spd = np.hypot(uu, vv)
    uu[spd < WIND_MIN_SPEED] = np.nan
    vv[spd < WIND_MIN_SPEED] = np.nan
    ax.quiver(lon2, lat2, uu, vv, transform=proj, color="#37474f",
              scale=250, width=0.003, headwidth=4, zorder=7)
    legend_items.append(Line2D([0], [0], color="#37474f", lw=1.5,
                               label=f"850 hPa Wind (≥ {WIND_MIN_SPEED:.0f} m/s)"))

# Locations of interest
loc_lons = [-52.5258, -54.3504]
loc_lats = [-25.4908, -28.0284]
loc_names = ["Rio Bonito do Iguaçu", "Giruá"]

# Plot the points
ax.plot(loc_lons, loc_lats, marker='o', color='red', markersize=6, 
        markeredgecolor='black', linestyle='none', transform=proj, zorder=10)

# Label each point, with a white box for readability
for lon, lat, name in zip(loc_lons, loc_lats, loc_names):
    ax.text(lon + 0.5, lat, name, transform=proj, fontsize=8, fontweight='bold',
            color='black', va='center', zorder=10,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

legend_items.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                           markeredgecolor='black', markersize=7, label="Locations"))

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
ax.set_title(f"250 hPa subtropical jet, IVT, 850 hPa wind vectors, vertical movement and thickness isolines\n{t_str} UTC", fontsize=12)

# Save the figure; bbox_inches="tight" keeps the outside legend from being cut off
plt.savefig(OUTFILE, bbox_inches="tight")
print(f"Figure saved at: {OUTFILE}")
plt.show()
