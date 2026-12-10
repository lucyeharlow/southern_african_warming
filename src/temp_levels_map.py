"""
October air-temperature trends on every pressure level, global maps: ERA5, MERRA-2, JRA-3Q.
The maps show the trend over land and ocean (to see what the ocean is doing), but all the
analysis is over land: significance is tested (FDR) over each map's land cells only, the
dots are on land only, and the summary numbers are land means.

Run:  python temperature_levels_global.py            compute (if missing) and plot
      python temperature_levels_global.py compute    re-read the raw data first
      python temperature_levels_global.py plot       plot from the data files only

FIGURES  results/temperature_levels/global/
  ta_global_maps_oct_<dataset>.png  one figure per dataset: a global trend map for every
           level in LEVELS (top left 100 hPa ... bottom right 1000 hPa); one colour scale for
           the three datasets (98th percentile over land and ocean); dots: significant over
           land (FDR q = 0.10 over that map's land cells above the ground), at most one per
           DOT_DEG (6 deg) block where at least half of the block's land is significant, the
           same spacing on every grid; white: below the ground (MERRA-2 climatological
           October surface pressure)
  ta_global_land_summary_oct.csv  per dataset and level: land-mean trend (area-weighted, land
           above the ground), its p (lag-1 n_eff), % of that land significant
DATA FILES  data/temperature_levels/global/ta_global_<dataset>_oct.nc: trend, p (lev, lat,
  lon; every cell above the ground), sig (land only), land (land mask)

METHOD  as temperature_levels.py: native grids; OLS trend per decade, lag-1 n_eff <= n;
  Benjamini-Hochberg FDR per map over land cells only (land fraction >= 0.5); levels below
  the ground masked. The trends are computed one level at a time to keep memory down
  (ERA5 0.25 deg global: about 1M cells per level).
"""
from __future__ import annotations

import calendar
import sys

import numpy as np
import pandas as pd
import xarray as xr

import config
import masks
import plotstyle as ps
import readers as rd
import stats
import temperature_levels as tl

MONTH = 10
NAMES = tl.NAMES
LEVELS = tl.LEVELS                      # map order: 100 ... 1000 hPa
REGION = "global"
CMAP = tl.CMAP
MAP_COLS = 4
TICKS = dict(xticks=[-120, 0, 120], yticks=[-60, 0, 60])
DOT_DEG = 6.0                           # significance dots: at most one per DOT_DEG x DOT_DEG
                                        # block (same spacing for every dataset's grid), where
                                        # at least half of the block's land is significant
DOT_SIZE = 0.6                          # points^2 (small global panels)
OUT = config.RESULTS / tl.OUT / "global"
OUT_DATA = config.DATA / tl.OUT / "global"
MON = calendar.month_abbr[MONTH].lower()
rd.CACHE_MAX_CELLS = max(rd.CACHE_MAX_CELLS, 13_000_000)   # ERA5: 12 levels x 0.25 deg global


def data_file(name):
    return OUT_DATA / f"ta_global_{name.replace('-', '')}_{MON}.nc"


def load(name):
    """T (K): (year, lev, lat, lon), October, global, at the dataset's levels of LEVELS."""
    lev = tl.available(name)
    if name == "ERA5":
        T = rd.era5_yearly(config.RAW["era5"] / "global/temperature", "global_temperature_*.nc",
                           "t", REGION, lev=lev, months=[MONTH])
    elif name == "MERRA-2":
        T = rd.merra2("instM_3d_asm_Np", "T", REGION, lev=lev, months=[MONTH])
    elif tl.JRA3Q_T_SOURCE == "grib":
        T = rd.jra3q_grib(str(config.RAW["jra3q_grib"] / "anl_p125_tmp"), "anl_p125_tmp", REGION,
                          lev=lev, months=[MONTH], years=config.YEARS["JRA-3Q"])
    else:
        T = rd.jra3q("tmp-pres-an-ll125", "tmp-pres-an-ll125", REGION, lev=lev, months=[MONTH])
    if "month" in T.dims:
        T = T.sel(month=MONTH, drop=True)
    if "lev" not in T.dims:
        T = T.expand_dims(lev=[float(lev[0])])
    T = T.assign_coords(lev=np.round(T.lev.values.astype(float)))
    return T.transpose("year", "lev", "lat", "lon").astype("float32")


def compute():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    psc = rd.surface_pressure_clim(REGION).sel(month=MONTH, drop=True)
    for name in NAMES:
        rd.log(f"--- {name} ---")
        T = stats.select_years(load(name), config.YEARS[name])
        land = masks.land_mask(T.isel(year=0, lev=0, drop=True)).astype(bool)
        ps_ = psc.interp(lat=T.lat, lon=T.lon, kwargs={"fill_value": None})
        trend, p, sig = [], [], []
        for lev in T.lev.values:
            t = T.sel(lev=lev)
            if config.MASK_BELOW_GROUND:
                t = t.where(lev <= ps_)
            st = stats.ols_stats(t.astype("float64"))
            trend.append(st.trend.astype("float32"))
            p.append(st.p.astype("float32"))
            sig.append(stats.fdr(st.p.where(land)))
            rd.log(f"  {int(lev):4d} hPa: {stats.pct_area(sig[-1], st.trend.notnull() & land):.0f}% "
                   "of the land significant")
        ds = xr.Dataset({"trend": xr.concat(trend, "lev"), "p": xr.concat(p, "lev"),
                         "sig": xr.concat(sig, "lev"), "land": land})
        ds.attrs = {"dataset": name, "units": "degC per decade", "month": MONTH,
                    "years": f"{config.YEARS[name][0]}-{config.YEARS[name][1]}",
                    "sig": "FDR q over the land cells of each level"}
        ds.to_netcdf(data_file(name), encoding={k: {"zlib": True} for k in ("trend", "p", "sig")})
        land_summary(name, T, land, ps_, ds)


def land_summary(name, T, land, ps_, ds):
    """Land-mean (above the ground) trend per level: saved next to the data file."""
    rows = []
    for lev in T.lev.values:
        t = T.sel(lev=lev).where(land)
        if config.MASK_BELOW_GROUND:
            t = t.where(lev <= ps_)
        st = stats.ols_stats(stats.regional_series(t.astype("float64")))
        o = ds.sel(lev=lev)
        rows.append({"dataset": name, "years": ds.attrs["years"], "level_hPa": int(lev),
                     "land_mean_trend_degC_per_decade": float(st.trend), "land_mean_p": float(st.p),
                     "pct_land_significant": stats.pct_area(o.sig, o.trend.notnull() & ds.land)})
    pd.DataFrame(rows).to_csv(OUT_DATA / f"ta_global_land_{name.replace('-', '')}_{MON}.csv",
                              index=False)


def summary_csv():
    parts = [OUT_DATA / f"ta_global_land_{n.replace('-', '')}_{MON}.csv" for n in NAMES]
    df = pd.concat([pd.read_csv(p) for p in parts if p.exists()])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"ta_global_land_summary_{MON}.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)


# ---------------------------------------------------------------- plot
def image_panel(ax, field, norm, sig, land, left, bottom):
    """A global field as an image (a cell mesh over 360 degrees is very slow in cartopy), dots
    on significant land, the map frame."""
    import cartopy.crs as ccrs
    f = field.sortby("lat").sortby("lon")
    dlo, dla = float(abs(f.lon[1] - f.lon[0])), float(abs(f.lat[1] - f.lat[0]))
    ax.imshow(f.values, origin="lower", cmap=CMAP, norm=norm, interpolation="nearest",
              extent=(float(f.lon[0]) - dlo / 2, float(f.lon[-1]) + dlo / 2,
                      float(f.lat[0]) - dla / 2, float(f.lat[-1]) + dla / 2),
              transform=ccrs.PlateCarree(), zorder=1, rasterized=True)
    valid = np.isfinite(f.values) & np.asarray(land.sortby("lat").sortby("lon"), bool)
    s = np.asarray(sig.sortby("lat").sortby("lon"), bool) & valid
    if s.any():                         # blocks of DOT_DEG degrees, counted over land only
        i, j = ps.thin_dots(s, valid, max(1, int(round(DOT_DEG / dla))),
                            max(1, int(round(DOT_DEG / dlo))))
        ax.scatter(ps._at(f.lon.values, j), ps._at(f.lat.values, i), s=DOT_SIZE,
                   color=config.DOT_COLOUR, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
    ps.map_frame(ax, REGION, left=left, bottom=bottom, **TICKS)


def plot():
    import cartopy.crs as ccrs
    ps.setup()
    res = {n: xr.load_dataset(data_file(n)) for n in NAMES if data_file(n).exists()}
    if not res:
        raise SystemExit("no data files: run 'python temperature_levels_global.py compute'")
    summary_csv()
    norm = ps.sym_norm([d.trend.values[:, ::4, ::4] for d in res.values()], cmap=CMAP)
    fs, W = config.FS, config.WIDTH["full"]
    left, right, gap, vgap = 0.45, 0.1, 0.08, 0.25     # vgap: room for the letters
    pw = (W - left - right - (MAP_COLS - 1) * gap) / MAP_COLS
    ph = pw / 2
    rows = int(np.ceil(len(LEVELS) / MAP_COLS))
    top = 0.7
    H = top + rows * (ph + vgap) + 0.7
    for name, d in res.items():
        fig, at = ps.figure("full", H)
        ps.text(fig, W / 2, top - 0.35, f"{calendar.month_name[MONTH]} temperature trends, "
                f"{ps.label(name)} ({d.attrs['years']})", ha="center", fontsize=fs["title"],
                fontweight="bold", color=ps.colour(name))
        for i, lev in enumerate(LEVELS):
            rr, cc = divmod(i, MAP_COLS)
            ax = at(left + cc * (pw + gap), top + rr * (ph + vgap), pw, ph,
                    projection=ccrs.PlateCarree())
            if lev in d.lev.values:
                o = d.sel(lev=lev)
                image_panel(ax, o.trend, norm, o.sig, d.land, cc == 0, rr == rows - 1)
            else:
                ps.map_frame(ax, REGION, left=(cc == 0), bottom=(rr == rows - 1), **TICKS)
                ax.text(0.5, 0.5, "level not in the files", transform=ax.transAxes,
                        ha="center", va="center", fontsize=fs["small"], color="0.4")
            ax.text(0.02, 0.05, f"{lev} hPa", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=fs["small"], fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
            ps.letter(ax, i, inside=False)
        cb_top = top + rows * (ph + vgap) + 0.02
        ps.colourbar(fig, at(left + 0.6, cb_top, W - left - right - 1.2, 0.1), norm, CMAP,
                     f"Trend ({tl.UNIT}); dots: significant over land (FDR q = 0.10, land only)")
        ps.save(fig, OUT / f"ta_global_maps_{MON}_{name.replace('-', '')}.png")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "compute" or (what != "plot" and not all(data_file(n).exists() for n in NAMES)):
        compute()
    plot()