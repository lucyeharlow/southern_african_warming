"""
October air-temperature trends on every pressure level over Southern Africa (10-40E, 35-10S):
ERA5, MERRA-2 and JRA-3Q. (temperature_levels_monthly.py draws the same figures for every
month from the same data files.)

Run:  python temperature_levels.py            compute (if the data files are missing) and plot
      python temperature_levels.py compute    re-read the raw data and rewrite the data files
      python temperature_levels.py plot       plot from the data files only
      python temperature_levels.py regions    compute only the tropics and globe means, then plot

FIGURES  results/temperature_levels/<month>/
  ta_levels_maps_<month>_<dataset>.png  one figure per dataset: a trend map for every level
           in LEVELS (top left 100 hPa ... bottom right 1000 hPa); one colour scale shared by
           the three datasets' figures; black dots: significant (FDR q = 0.10 over the land
           cells of each map); white: below the ground or sea
  ta_levels_by_level_<month>.png  the trends-by-level figure (temperature_levels_profile.py:
           profiles, sections and box-mean anomaly Hovmoellers, levels evenly spaced, ground
           masked) and its warming table
  ta_levels_summary.csv  box-mean trend and p per dataset, month and level

METHOD (stats.py, masks.py, as humidity_trends.py and rh_decomposition.py)
  Native grids; land cells (Natural Earth 50 m land fraction >= 0.5) above the ground
  (MERRA-2 climatological surface pressure of that month > level) with a value in every
  year; OLS trend per decade, lag-1 n_eff <= n; Benjamini-Hochberg FDR per map. The box mean
  is the area-weighted (cos latitude) mean of those cells, so near the surface it covers
  only the lower-lying cells (850 hPa leaves out the highveld; 1000 hPa only the coasts).
UNITS  °C (= K) per decade.

DATA (the temperature folders of rh_decomposition.py)
  ERA5     global/temperature/global_temperature_YYYY.nc: t
  MERRA-2  instM_3d_asm_Np T
  JRA-3Q   JRA3Q_T_SOURCE: "grib" = anl_p125_tmp 6-hourly GRIB (config.RAW['jra3q_grib']),
           "netcdf" = tmp-pres-an-ll125
  Levels in LEVELS that a dataset does not have are reported and left out of its panels.
TROPICS AND GLOBE (REGIONS_EXTRA: 30S-30N and the globe): land
  (REGION_LAND_ONLY) above the ground, cos-latitude weighted, the means taken as each file is
  read; OLS trend of each month and level.
  data/temperature_levels/ta_levels_regions_<dataset>.nc: series (year, month, region, lev),
  trend, p (month, region, lev)
DATA FILES  data/temperature_levels/ta_levels_<dataset>.nc
  trend, p, sig (month, lev, lat, lon); box_trend, box_p (month, lev); box_anom (year,
  month, lev: box-mean anomaly from the config.BASELINE climatology); sec_trend, sec_p,
  sec_sig (month, lev, lat)
"""
from __future__ import annotations

import calendar
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

import config
import masks
import plotstyle as ps
import readers as rd
import stats

READ = BOX = "southern_africa"          # area read, mapped and averaged
MONTH = 10
NAMES = ["ERA5", "MERRA-2", "JRA-3Q"]
LEVELS = [100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]   # hPa, map order
JRA3Q_T_SOURCE = "grib"
OUT = "temperature_levels"
CMAP = "RdBu_r"
MAP_COLS = 4
TICKS = dict(xticks=[15, 25, 35], yticks=[-30, -20])
P_PROFILE = 0.05                        # filled profile markers
UNIT = "°C decade$^{-1}$"


def data_file(name):
    return config.DATA / OUT / f"ta_levels_{name.replace('-', '')}.nc"


def fig_dir(month):
    return config.RESULTS / OUT / calendar.month_name[month].lower()


# ---------------------------------------------------------------- reading
def _levels_of(path, engine=None):
    kw = {}
    if engine == "cfgrib":
        kw = dict(engine="cfgrib", backend_kwargs={
            "indexpath": "", "filter_by_keys": {"typeOfLevel": "isobaricInhPa"}})
    with xr.open_dataset(path, **kw) as ds:
        da = rd.standardise(ds[list(ds.data_vars)[0]] if engine == "cfgrib" else
                            ds[[v for v in ds.data_vars if "lev" in rd.standardise(ds[v]).dims][0]])
        return set(float(v) for v in np.atleast_1d(da.lev.values))


def available(name):
    """The levels of LEVELS that the dataset's files hold (all of LEVELS if it cannot tell)."""
    try:
        if name == "ERA5":
            f = sorted(glob.glob(str(config.RAW["era5"] / "global/temperature/global_temperature_*.nc")))[0]
            have = _levels_of(f)
        elif name == "MERRA-2":
            have = _levels_of(next(iter(rd.merra2_files("instM_3d_asm_Np").values())))
        elif JRA3Q_T_SOURCE == "grib":
            d = str(config.RAW["jra3q_grib"] / "anl_p125_tmp")
            f = sorted(x for x in os.listdir(d) if x.startswith("anl_p125_tmp."))[0]
            have = _levels_of(os.path.join(d, f), "cfgrib")
        else:
            have = _levels_of(next(iter(rd.jra3q_files("tmp-pres-an-ll125").values())))
    except Exception as e:
        rd.log(f"  [WARN] {name}: could not list the levels ({type(e).__name__}: {e}); "
               "trying all of LEVELS")
        return list(LEVELS)
    use = [l for l in LEVELS if any(abs(l - h) < 0.5 for h in have)]
    miss = [l for l in LEVELS if l not in use]
    if miss:
        rd.log(f"  [WARN] {name}: no {', '.join(map(str, miss))} hPa in the files; left out")
    return use


def load(name):
    """T (K): (year, month, lev, lat, lon) over READ at the dataset's levels of LEVELS."""
    lev = available(name)
    if name == "ERA5":
        d = config.RAW["era5"] / "global/temperature"
        T = rd.era5_yearly(d, "global_temperature_*.nc", "t", READ, lev=lev)
    elif name == "MERRA-2":
        T = rd.merra2("instM_3d_asm_Np", "T", READ, lev=lev)
    elif JRA3Q_T_SOURCE == "grib":
        T = rd.jra3q_grib(str(config.RAW["jra3q_grib"] / "anl_p125_tmp"), "anl_p125_tmp",
                          READ, lev=lev, years=config.YEARS["JRA-3Q"])
    else:
        T = rd.jra3q("tmp-pres-an-ll125", "tmp-pres-an-ll125", READ, lev=lev)
    if "lev" not in T.dims:                                    # a single level
        T = T.expand_dims(lev=[float(lev[0])])
    T = T.assign_coords(lev=np.round(T.lev.values.astype(float)))
    return T.transpose("year", "month", "lev", "lat", "lon")


# ---------------------------------------------------------------- compute
def compute():
    (config.DATA / OUT).mkdir(parents=True, exist_ok=True)
    psc = rd.surface_pressure_clim(READ)
    for name in NAMES:
        rd.log(f"--- {name} ---")
        T = load(name)
        keep = masks.land_mask(T)
        if config.MASK_BELOW_GROUND:
            ps_ = psc.interp(lat=T.lat, lon=T.lon, kwargs={"fill_value": None})
            keep = keep & (T.lev <= ps_)
        T = stats.select_years(T.where(keep).rename(f"{name} T"), config.YEARS[name])
        T = T.astype("float64")
        st = stats.ols_stats(T)
        sig = stats.fdr_maps(st.p, over=("lat", "lon"))
        series = stats.regional_series(rd.cut(T, BOX))              # (year, month, lev)
        box = stats.ols_stats(series)
        anom = stats.anomalies(series)                              # config.BASELINE
        sec = stats.ols_stats(stats.complete(T).mean("lon"))
        sec_sig = stats.fdr_maps(sec.p, over=("lev", "lat"))
        ds = xr.Dataset({"trend": st.trend.astype("float32"), "p": st.p.astype("float32"),
                         "sig": sig, "box_trend": box.trend, "box_p": box.p,
                         "box_anom": anom.astype("float32"),
                         "sec_trend": sec.trend.astype("float32"), "sec_p": sec.p.astype("float32"),
                         "sec_sig": sec_sig})
        ds.attrs = {"dataset": name, "units": "degC per decade",
                    "years": f"{config.YEARS[name][0]}-{config.YEARS[name][1]}"}
        ds.to_netcdf(data_file(name), encoding={k: {"zlib": True} for k in ("trend", "p", "sig")})
        o = ds.sel(month=MONTH)
        txt = ", ".join(f"{int(l)}: {float(t):+.2f}{'*' if float(p) < P_PROFILE else ''}"
                        for l, t, p in zip(o.lev.values, o.box_trend.values, o.box_p.values))
        rd.log(f"  {calendar.month_abbr[MONTH]} box means (°C/decade, * p < {P_PROFILE}): {txt}")
    compute_regions()


# ---------------------------------------------------------------- tropics and globe
# Area means are taken as each file is read (the global fields are never kept), over land
# (REGION_LAND_ONLY, as the Southern Africa box and temperature_regions.py) above the ground
# (MERRA-2 climatological surface pressure of the month), cos-latitude weighted.
REGIONS_EXTRA = [("tropics_30", "Tropics (30°S-30°N)"), ("global", "Globe")]
REGION_LAND_ONLY = True
_PSC = None                       # global surface-pressure climatology (set in compute_regions)
_GRID = {}


def regions_file(name):
    return config.DATA / OUT / f"ta_levels_regions_{name.replace('-', '')}.nc"


def _grid(lat, lon):
    """(base weights, surface pressure (month, lat, lon), {region: inside}) on a grid."""
    key = (lat.size, lon.size, round(float(lat[0]), 3), round(float(lon[0]), 3))
    if key not in _GRID:
        base = np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size)
        if REGION_LAND_ONLY:
            base = base * np.asarray(masks.land_mask(lat, lon), float)
        psg = (_PSC.interp(lat=lat, lon=lon, kwargs={"fill_value": None}).values
               if config.MASK_BELOW_GROUND else None)
        inside = {}
        for r, _ in REGIONS_EXTRA:
            b = config.REGIONS[r]
            inside[r] = (((lat >= b["lat"][0]) & (lat <= b["lat"][1]))[:, None]
                         & ((lon >= b["lon"][0]) & (lon <= b["lon"][1]))[None, :])
        _GRID[key] = (base, psg, inside)
    return _GRID[key]


def _means(field, lat, lon, levs, month):
    """field (lev, lat, lon) -> (region, lev) area means."""
    base, psg, inside = _grid(np.asarray(lat, float), np.asarray(lon, float))
    v = np.asarray(field, float)
    above = (np.asarray(levs, float)[:, None, None] <= psg[month - 1][None]) if psg is not None \
        else np.ones(v.shape, bool)
    out = np.full((len(REGIONS_EXTRA), v.shape[0]), np.nan)
    for i, (r, _) in enumerate(REGIONS_EXTRA):
        w = (base * inside[r])[None] * above
        w = np.where(np.isfinite(v), w, 0.0)
        tot = w.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i] = np.where(tot > 0, np.nansum(w * np.nan_to_num(v), axis=(1, 2)) / tot, np.nan)
    return out


def _as_da(arr, levs, extra=None):
    da = xr.DataArray(arr, dims=("region", "lev"),
                      coords={"region": [r for r, _ in REGIONS_EXTRA], "lev": np.asarray(levs, float)})
    return da if extra is None else da.expand_dims(extra)


def load_regions(name):
    """(year, month, region, lev) tropics and global mean T (K)."""
    lev = available(name)
    tag = (f"ta_regions_{'land' if REGION_LAND_ONLY else 'all'}_"
           f"{'_'.join(r for r, _ in REGIONS_EXTRA)}_{name.replace('-', '')}{rd._levtag(lev)}")
    if name == "ERA5":
        files = {}
        for f in sorted(glob.glob(str(config.RAW["era5"] / "global/temperature/global_temperature_*.nc"))):
            m = re.search(r"(\d{4})\.nc$", f)
            if m:
                files[int(m[1])] = f

        def read(path, y):
            with xr.open_dataset(path) as ds:
                da = rd.pick_levels(rd.standardise(ds["t"]), lev)
                out = []
                for i in range(da.sizes["time"]):
                    t = da.time.values[i]
                    f = rd.clean(da.isel(time=i)).transpose("lev", "lat", "lon")
                    out.append(_means(f.values, f.lat.values, f.lon.values, f.lev.values,
                                      int(pd.Timestamp(t).month)))
                return xr.DataArray(np.array(out), dims=("time", "region", "lev"),
                                    coords={"time": da.time.values,
                                            "region": [r for r, _ in REGIONS_EXTRA],
                                            "lev": da.lev.values.astype(float)})
        _grid_from_first(files, name)
        return rd.from_months(rd.per_month(rd.cached(tag, files, read)))
    if name == "MERRA-2":
        files = rd.merra2_files("instM_3d_asm_Np")

        def read(path, y, m):
            with xr.open_dataset(path) as ds:
                da = rd.clean(rd.pick_levels(rd.standardise(ds["T"]), lev))
                if "time" in da.dims:
                    da = da.isel(time=0, drop=True)
                da = da.transpose("lev", "lat", "lon")
                return _as_da(_means(da.values, da.lat.values, da.lon.values, da.lev.values, m),
                              da.lev.values)
        _grid_from_first(files, name)
        return rd.from_months(rd.cached(tag, files, read))
    # JRA-3Q (1.25 degrees): the global monthly fields are small enough to go through readers
    T = (rd.jra3q_grib(str(config.RAW["jra3q_grib"] / "anl_p125_tmp"), "anl_p125_tmp",
                       "global", lev=lev, years=config.YEARS["JRA-3Q"])
         if JRA3Q_T_SOURCE == "grib" else
         rd.jra3q("tmp-pres-an-ll125", "tmp-pres-an-ll125", "global", lev=lev))
    if "lev" not in T.dims:
        T = T.expand_dims(lev=[float(lev[0])])
    T = T.transpose("year", "month", "lev", "lat", "lon")
    out = np.full((T.sizes["year"], 12, len(REGIONS_EXTRA), T.sizes["lev"]), np.nan)
    for iy in range(T.sizes["year"]):
        for im in range(12):
            f = T.isel(year=iy, month=im)
            out[iy, im] = _means(f.values, T.lat.values, T.lon.values, T.lev.values, im + 1)
    return xr.DataArray(out, dims=("year", "month", "region", "lev"),
                        coords={"year": T.year, "month": T.month,
                                "region": [r for r, _ in REGIONS_EXTRA],
                                "lev": T.lev.values.astype(float)})


def _grid_from_first(files, name):
    """Build the weights for the dataset's grid before the reading processes fork."""
    try:
        path = next(iter(files.values()))
        with xr.open_dataset(path) as ds:
            da = rd.standardise(ds["t" if name == "ERA5" else "T"])
            _grid(da.lat.values.astype(float), da.lon.values.astype(float))
    except Exception as e:
        rd.log(f"  [WARN] {name}: grid weights not prepared ({type(e).__name__}: {e})")


def compute_regions():
    """Tropics and global mean T on every level, their OLS trends: regions_file(name)."""
    global _PSC
    (config.DATA / OUT).mkdir(parents=True, exist_ok=True)
    _PSC = rd.surface_pressure_clim("global") if config.MASK_BELOW_GROUND else None
    for name in NAMES:
        rd.log(f"--- {name}: tropics and globe ---")
        s = load_regions(name)
        s = s.assign_coords(lev=np.round(s.lev.values.astype(float)))
        s = stats.select_years(s.rename(f"{name} region T"), config.YEARS[name])
        st = stats.ols_stats(s)
        ds = xr.Dataset({"series": s.astype("float32"), "trend": st.trend, "p": st.p})
        ds.attrs = {"dataset": name, "units": "K (series), degC per decade (trend)",
                    "land_only": int(REGION_LAND_ONLY),
                    "years": f"{config.YEARS[name][0]}-{config.YEARS[name][1]}"}
        ds.to_netcdf(regions_file(name))
        o = ds.sel(month=MONTH)
        for r, lab in REGIONS_EXTRA:
            q = o.sel(region=r)
            txt = ", ".join(f"{int(l)}: {float(t):+.2f}{'*' if float(p) < P_PROFILE else ''}"
                            for l, t, p in zip(q.lev.values, q.trend.values, q.p.values))
            rd.log(f"  {calendar.month_abbr[MONTH]} {lab}: {txt}")


def read_regions():
    """{name: Dataset} of the tropics/globe files that exist and hold REGIONS_EXTRA."""
    out, want = {}, {r for r, _ in REGIONS_EXTRA}
    for n in NAMES:
        if regions_file(n).exists():
            d = xr.load_dataset(regions_file(n))
            if want <= set(d.region.values):
                out[n] = d
            else:
                print(f"[WARN] {regions_file(n).name} holds {list(d.region.values)}, not "
                      f"{sorted(want)}: run 'python temperature_levels.py regions'", flush=True)
    return out


def read_all():
    res = {n: xr.load_dataset(data_file(n)) for n in NAMES if data_file(n).exists()}
    if not res:
        raise SystemExit("no data files: run 'python temperature_levels.py compute' first")
    return res


def summary_csv(res):
    rows = [{"dataset": n, "years": d.attrs["years"], "month": int(m), "level_hPa": int(l),
             "box_trend_degC_per_decade": float(d.box_trend.sel(month=m, lev=l)),
             "box_p": float(d.box_p.sel(month=m, lev=l)),
             "pct_box_significant": stats.pct_area(d.sig.sel(month=m, lev=l),
                                                   d.trend.sel(month=m, lev=l).notnull())}
            for n, d in res.items() for m in d.month.values for l in d.lev.values]
    p = config.RESULTS / OUT / "ta_levels_summary.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False, float_format="%.4f")
    print(f"Saved: {p}", flush=True)


# ---------------------------------------------------------------- plot
def norm_for(res, months):
    """One colour scale: the 98th percentile of |trend| over the datasets, levels and months."""
    return ps.sym_norm([d.trend.sel(month=m).values for d in res.values() for m in months],
                       cmap=CMAP)


def plot_maps(res, month, norm):
    import cartopy.crs as ccrs
    fs, W = config.FS, config.WIDTH["full"]
    r = config.REGIONS[BOX]
    left, right, gap, vgap = 0.45, 0.1, 0.08, 0.12
    pw = (W - left - right - (MAP_COLS - 1) * gap) / MAP_COLS
    ph = pw * (r["lat"][1] - r["lat"][0]) / (r["lon"][1] - r["lon"][0])
    rows = int(np.ceil(len(LEVELS) / MAP_COLS))
    top = 0.55
    H = top + rows * (ph + vgap) + 0.75
    for name, d in res.items():
        fig, at = ps.figure("full", H)
        ps.text(fig, W / 2, top - 0.12,
                f"{calendar.month_name[month]} temperature trends, {ps.label(name)} "
                f"({d.attrs['years']})", ha="center", fontsize=fs["title"], fontweight="bold",
                color=ps.colour(name))
        for i, lev in enumerate(LEVELS):
            rr, cc = divmod(i, MAP_COLS)
            ax = at(left + cc * (pw + gap), top + rr * (ph + vgap), pw, ph,
                    projection=ccrs.PlateCarree())
            if lev in d.lev.values:
                o = d.sel(month=month, lev=lev)
                ps.map_panel(ax, o.trend, norm, CMAP, o.sig.values, BOX, left=(cc == 0),
                             bottom=(rr == rows - 1), **TICKS)
                if o.trend.notnull().sum() == 0:
                    ax.text(0.5, 0.5, "below ground", transform=ax.transAxes, ha="center",
                            va="center", fontsize=fs["small"], color="0.4")
            else:
                ps.map_frame(ax, BOX, left=(cc == 0), bottom=(rr == rows - 1), **TICKS)
                ax.text(0.5, 0.5, "level not in the files", transform=ax.transAxes,
                        ha="center", va="center", fontsize=fs["small"], color="0.4")
            ax.text(0.98, 0.04, f"{lev} hPa", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=fs["small"], fontweight="bold", zorder=10,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
            ps.letter(ax, i)
        cb_top = top + rows * (ph + vgap) + 0.12
        ps.colourbar(fig, at(left + 0.6, cb_top, W - left - right - 1.2, 0.1), norm, CMAP,
                     f"Trend ({UNIT}); dots: significant (FDR q = 0.10)")
        ps.save(fig, fig_dir(month) / f"ta_levels_maps_{calendar.month_abbr[month].lower()}_"
                                      f"{name.replace('-', '')}.png")


def profile_xlim(res, months):
    v = [abs(float(x)) for d in res.values() for m in months
         for x in d.box_trend.sel(month=m).values if np.isfinite(x)]
    lim = max(v + [0.05]) * 1.1
    return -lim, lim


def plot_month(res, month, norm=None, sec_norm=None, xlim=None, anom_norm=None):
    import temp_levels_profile as tp            # the trends-by-level figure
    plot_maps(res, month, norm or norm_for(res, [month]))
    regs, g = read_regions(), tp.ground()
    xlim = xlim or tp.regions_xlim(res, regs, [month])
    tp.plot_month(res, month, g, sec_norm, xlim, anom_norm, regs)
    tp.plot_regions(res, regs, month, g, xlim)
    tp.warming_table(res, month, g, regs)


def plot():
    ps.setup()
    res = read_all()
    summary_csv(res)
    plot_month(res, MONTH)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "regions":                       # tropics and globe only (the box is done)
        compute_regions()
    elif what == "compute" or (what != "plot" and not all(data_file(n).exists() for n in NAMES)):
        compute()
    plot()
