"""
Temperature trends by level over Southern Africa (10-40E, 35-10S), ERA5, MERRA-2 and JRA-3Q:
profiles, latitude sections and box-mean anomaly Hovmoellers, with the levels evenly spaced
(one row per level) and the ground masked in grey. Also a table of the trend on every level
and the level of greatest warming for each dataset.

Run:  python temperature_levels_profile.py            October (MONTHS)
      python temperature_levels_profile.py 9 10 11    these months
      (the data files come from 'python temperature_levels.py compute'; run that first)

FIGURES  results/temperature_levels/<month>/
ta_levels_by_level_<mon>.png  one column per dataset (ERA5, MERRA-2, JRA-3Q)
  a-c) mean trend on every level: Southern Africa (solid), tropics 30S-30N (dashed), globe
     (dotted), all land above the ground (circles: p < 0.05 for the regional series;
     crosses: not significant); one x axis for the three panels. The grey is the box's
     ground; the tropics and globe lines are left out below their own ground and drawn over
     the grey.
  d-f) latitude-level sections of the trend of the 10-40E land mean (dots: FDR q = 0.10 over
     each section)
  g-i) box-mean anomaly (from the config.BASELINE = 1991-2020 climatology of that month) for
     every year (x) and level (y)
  Grey: the ground.
    a-c, g-i  levels below the median surface pressure of the box's land (area-weighted),
            i.e. where more than half of the box's land is below the ground; those levels are
            left out of a-c and of the table's greatest-warming level.
    d-f     below the 10-40E land-mean surface pressure at each latitude, and wherever no
            land is above the ground.
ta_levels_regions_<mon>.png  a) Southern Africa, b) tropics, c) globe: the mean trend
  profiles of the three datasets, each panel with its own ground (grey, the same rule as
  a-c above). The tropics and globe come from 'python temperature_levels.py regions' (or compute).
  Surface pressure: MERRA-2 climatology of that month (rd.surface_pressure_clim), placed
  between the rows by linear interpolation in pressure.
TABLE  results/temperature_levels/<month>/ta_levels_warming_table_<mon>.csv (long: region,
  dataset, level, trend, p, significant, % of the region's land above the ground, masked) and
  .txt (for each region: levels x datasets, then the greatest-warming level of each dataset);
  the .txt is also printed to the screen.
DATA FILES  data/temperature_levels/ta_levels_<dataset>.nc (temperature_levels.py)
            data/temperature_levels/ta_levels_regions_<dataset>.nc (tropics and globe)
            data/temperature_levels/ground_land_regions.nc: sec_ps (month, lat), box_ps
            (month), cover (month, lev: fraction of the box's land above the ground), reg_ps
            (month, region), reg_cover (month, region, lev) for the tropics and globe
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

MONTHS = [10]
LEVELS = sorted(tl.LEVELS)              # top to bottom: 100 ... 1000 hPa
C_GROUND = "0.7"                        # grey: the ground, and no land above the ground
CMAP_ANOM = "RdBu_r"
SAME_SCALE_ALL_MONTHS = True            # with several months: one set of scales
GROUND_FILE = config.DATA / tl.OUT / "ground_land_regions.nc"
SA = ("southern_africa", "Southern Africa (10-40°E, 35-10°S)")
REGIONS = [SA] + tl.REGIONS_EXTRA
STYLE = {"southern_africa": "-", "tropics_30": "--", "global": ":"}
SHORT = {"southern_africa": "Southern Africa", "tropics_30": "Tropics", "global": "Globe"}


# ---------------------------------------------------------------- ground
def ground():
    """Surface-pressure lines for the masks, from the MERRA-2 climatology (hPa)."""
    if GROUND_FILE.exists():
        ds = xr.load_dataset(GROUND_FILE)
        if set(ds.region.values) == {r for r, _ in tl.REGIONS_EXTRA}:
            return ds                                  # else the regions changed: rebuild
    psc = rd.cut(rd.surface_pressure_clim(tl.BOX), tl.BOX)
    land = psc.where(masks.land_mask(psc))
    lev = xr.DataArray(np.asarray(LEVELS, float), dims="lev", coords={"lev": LEVELS})
    w = stats.weights(land)
    ds = xr.Dataset({
        "sec_ps": land.mean("lon"),
        "box_ps": xr.DataArray([stats.wmedian(land.sel(month=m)) for m in land.month.values],
                               dims="month", coords={"month": land.month}),
        "cover": ((w * (land > lev)).sum(("lat", "lon")) / w.sum(("lat", "lon"))
                  ).transpose("month", "lev")})
    # tropics and globe (land if tl.REGION_LAND_ONLY): median surface pressure and cover
    pg = rd.surface_pressure_clim("global")
    if tl.REGION_LAND_ONLY:
        pg = pg.where(masks.land_mask(pg))
    med, cov = [], []
    for r, _ in tl.REGIONS_EXTRA:
        pr = rd.cut(pg, r)
        wr = stats.weights(pr)
        med.append([stats.wmedian(pr.sel(month=m)) for m in pr.month.values])
        cov.append(((wr * (pr > lev)).sum(("lat", "lon")) / wr.sum(("lat", "lon"))
                    ).transpose("month", "lev").values)
    reg = [r for r, _ in tl.REGIONS_EXTRA]
    ds["reg_ps"] = xr.DataArray(np.array(med).T, dims=("month", "region"),
                                coords={"month": ds.month, "region": reg})
    ds["reg_cover"] = xr.DataArray(np.array(cov).transpose(1, 0, 2), dims=("month", "region", "lev"),
                                   coords={"month": ds.month, "region": reg, "lev": LEVELS})
    ds.attrs = {"units": "hPa", "source": "MERRA-2 instM_3d_asm_Np PS climatology, land, "
                "10-40E 35-10S (box_ps: area-weighted median); reg_ps, reg_cover: tropics and "
                "globe"}
    GROUND_FILE.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(GROUND_FILE)
    return ds


def to_row(p):
    """Pressure (hPa) -> row position (0 = LEVELS[0]), linear in pressure between levels and
    extended past the end levels with the end spacing."""
    lv, idx = np.asarray(LEVELS, float), np.arange(len(LEVELS), dtype=float)
    p = np.atleast_1d(np.asarray(p, float))
    r = np.interp(p, lv, idx)
    lo, hi = p < lv[0], p > lv[-1]
    r[lo] = (p[lo] - lv[0]) / (lv[1] - lv[0])
    r[hi] = idx[-1] + (p[hi] - lv[-1]) / (lv[-1] - lv[-2])
    return r


def rows_of(levs):
    return np.array([LEVELS.index(int(round(l))) for l in levs], float)


def ground_ps(g, region, month):
    """Median land surface pressure (hPa) of a region: the masks of the profiles."""
    if region == SA[0]:
        return float(g.box_ps.sel(month=month))
    return float(g.reg_ps.sel(month=month, region=region))


def cover(g, region, month, lev):
    if region == SA[0]:
        return float(g.cover.sel(month=month, lev=lev))
    return float(g.reg_cover.sel(month=month, region=region, lev=lev))


def above_box_ground(levs, g, month, region=SA[0]):
    """True for levels above the region's median land surface pressure."""
    return np.asarray(levs, float) <= ground_ps(g, region, month)


def profile(res, regs, name, region, month):
    """(levels, trend, p, years) of a dataset's mean profile, or None."""
    if region == SA[0]:
        if name not in res:
            return None
        o = res[name].sel(month=month)
        return o.lev.values, o.box_trend.values, o.box_p.values, res[name].attrs["years"]
    if name not in regs or region not in regs[name].region.values:
        return None
    o = regs[name].sel(month=month, region=region)
    return o.lev.values, o.trend.values, o.p.values, regs[name].attrs["years"]


def draw_profile(ax, prof, colour, ls, ok, z=3):
    lev, t, p, _ = prof
    y = rows_of(lev)
    ok = ok & np.isfinite(t)
    k = np.argsort(y[ok])
    ax.plot(t[ok][k], y[ok][k], color=colour, lw=1.1, ls=ls, zorder=z)
    s, ns = ok & (p < tl.P_PROFILE), ok & ~(p < tl.P_PROFILE)
    ax.scatter(t[s], y[s], s=16, color=colour, edgecolor="black", lw=0.4, marker="o", zorder=z + 1)
    ax.scatter(t[ns], y[ns], s=20, color=colour, lw=1.1, marker="x", zorder=z + 1)


# ---------------------------------------------------------------- table
def warming_table(res, month, g, regs=None):
    regs = tl.read_regions() if regs is None else regs
    rows = []
    for region, lab in REGIONS:
        for name in tl.NAMES:
            prof = profile(res, regs, name, region, month)
            if prof is None:
                continue
            lev, tr, pv, years = prof
            ok = above_box_ground(lev, g, month, region)
            for l, t, p, keep in zip(lev, tr, pv, ok):
                rows.append({"region": SHORT[region], "dataset": name, "years": years,
                             "level_hPa": int(l), "trend_degC_per_decade": float(t), "p": float(p),
                             "significant_p05": bool(p < tl.P_PROFILE),
                             "pct_land_above_ground": 100 * cover(g, region, month, l),
                             "masked_below_ground": bool(not keep)})
    df = pd.DataFrame(rows)
    out = tl.fig_dir(month)
    out.mkdir(parents=True, exist_ok=True)
    mon = calendar.month_abbr[month].lower()
    df.to_csv(out / f"ta_levels_warming_table_{mon}.csv", index=False, float_format="%.4f")

    def cell(r):
        if not np.isfinite(r.trend_degC_per_decade):
            return "-"
        s_ = f"{r.trend_degC_per_decade:+.3f}{'*' if r.significant_p05 else ' '}"
        return f"({s_})" if r.masked_below_ground else f" {s_} "
    lines = [f"{calendar.month_name[month]} mean temperature trends by level (°C per decade), "
             f"{'land' if tl.REGION_LAND_ONLY else 'land and sea'} above the ground",
             f"* p < {tl.P_PROFILE} (regional series, lag-1 n_eff); ( ): more than half of the "
             "region's land below the ground at that level (masked in the figures)"]
    for region, lab in REGIONS:
        d = df[df.region == SHORT[region]]
        if d.empty:
            continue
        wide = d.assign(c=d.apply(cell, axis=1)).pivot(index="level_hPa", columns="dataset",
                                                       values="c")
        wide = wide[[n for n in tl.NAMES if n in wide.columns]]
        wide.index.name, wide.columns.name = "hPa", None
        wide.insert(0, "land above ground", [f"{v:.0f}%" for v in d.groupby("level_hPa")
                                             .pct_land_above_ground.first().loc[wide.index]])
        lines += ["", f"{lab}", wide.to_string(), "Greatest warming level (levels above the ground):"]
        for name in wide.columns[1:]:
            q = d[(d.dataset == name) & ~d.masked_below_ground].dropna(
                subset=["trend_degC_per_decade"])
            if q.empty:
                continue
            b_ = q.loc[q.trend_degC_per_decade.idxmax()]
            lines.append(f"  {name:8s} {b_.level_hPa:4d} hPa: {b_.trend_degC_per_decade:+.3f} °C "
                         f"per decade ({stats.p_text(b_.p)}; {b_.years})")
    if not regs:
        lines += ["", "(no tropics/globe files yet: run 'python temperature_levels.py regions')"]
    txt = "\n".join(lines)
    (out / f"ta_levels_warming_table_{mon}.txt").write_text(txt + "\n")
    print("\n" + txt + "\n", flush=True)
    print(f"Saved: {out / f'ta_levels_warming_table_{mon}.csv'} (and .txt)", flush=True)
    return df


# ---------------------------------------------------------------- plot
def level_axis(ax, label=True, ticklabels=True, room=0.0):
    """Evenly spaced levels; room: extra rows above the top level (for the panel letter)."""
    n = len(LEVELS)
    ax.set_ylim(n - 0.5, -0.5 - room)
    ax.set_yticks(range(n))
    ax.set_yticklabels([str(l) for l in LEVELS])
    ax.tick_params(labelsize=config.FS["tick"], length=2, labelleft=ticklabels)
    if label:
        ax.set_ylabel("Pressure (hPa)", fontsize=config.FS["label"])


def anom_norm(res, months):
    return ps.sym_norm([d.box_anom.sel(month=months).values for d in res.values()],
                       cmap=CMAP_ANOM)


def sec_norm_of(res, months):
    return ps.sym_norm([d.sec_trend.sel(month=months).values for d in res.values()], cmap=tl.CMAP)


def plot_month(res, month, g, sec_norm=None, xlim=None, a_norm=None, regs=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if "box_anom" not in next(iter(res.values())):
        raise SystemExit("the data files have no anomaly series yet: run "
                         "'python temperature_levels.py compute' (it reads from the caches)")
    regs = tl.read_regions() if regs is None else regs
    sec_norm = sec_norm or sec_norm_of(res, [month])
    a_norm = a_norm or anom_norm(res, [month])
    xlim = xlim or regions_xlim(res, regs, [month])
    fs, W = config.FS, config.WIDTH["full"]
    n = len(LEVELS)
    left, gap, right = 0.6, 0.12, 0.08
    pw = (W - left - 2 * gap - right) / 3
    h = 1.8
    top1 = 0.65                      # a-c) profiles
    top2 = top1 + h + 1.1            # d-f) sections (legend of a-c above)
    top3 = top2 + h + 1.05           # g-i) Hovmoellers
    H = top3 + h + 0.95
    fig, at = ps.figure("full", H)
    g_box = float(to_row(g.box_ps.sel(month=month))[0])
    gs = g.sec_ps.sel(month=month)
    gs_lat, gs_row = gs.lat.values, to_row(gs.values)
    r = config.REGIONS[tl.BOX]
    for i, name in enumerate(tl.NAMES):
        x = left + i * (pw + gap)
        # a-c) mean profiles of this dataset: Southern Africa (solid; grey: its ground),
        #      tropics (dashed) and globe (dotted), each left out below its own ground
        ax1 = at(x, top1, pw, h)
        for region, _ in REGIONS:
            prof = profile(res, regs, name, region, month)
            if prof is not None:
                draw_profile(ax1, prof, ps.colour(name), STYLE[region],
                             above_box_ground(prof[0], g, month, region),
                             z=3 if region == SA[0] else 7)
        ax1.axhspan(g_box, n + 1, color=C_GROUND, lw=0, zorder=5)
        ax1.axvline(0, color="black", lw=0.6, zorder=2)
        ax1.set_xlim(*xlim)
        ax1.grid(alpha=0.3, lw=0.4)
        level_axis(ax1, label=(i == 0), ticklabels=(i == 0), room=0.6)
        ps.letter(ax1, i)
        years = res[name].attrs["years"] if name in res else ""
        ax1.set_title(f"{ps.label(name)} ({years})", fontsize=fs["small"], fontweight="bold",
                      color=ps.colour(name), pad=3)
        # d-f) sections, g-i) Hovmoellers
        ax = at(x, top2, pw, h)
        ax.set_facecolor(C_GROUND)
        ax2 = at(x, top3, pw, h)
        ax2.set_facecolor(C_GROUND)
        if name in res:
            o = res[name].sel(month=month)
            lat, y = o.lat.values, rows_of(o.lev.values)
            k = np.argsort(y)
            v = o.sec_trend.values[k]
            ax.pcolormesh(lat, y[k], v, cmap=tl.CMAP, norm=sec_norm, shading="nearest",
                          rasterized=True, zorder=1)
            ps.section_dots(ax, lat, y[k], o.sec_sig.values[k], np.isfinite(v))
            an = o.box_anom.transpose("lev", "year")
            ax2.pcolormesh(an.year.values, y[k], an.values[k], cmap=CMAP_ANOM, norm=a_norm,
                           shading="nearest", rasterized=True, zorder=1)
            ax2.set_xlim(an.year.values[0] - 0.5, an.year.values[-1] + 0.5)
        ax.fill_between(gs_lat, gs_row, n + 1, color=C_GROUND, lw=0, zorder=6)
        ax.set_xlim(*r["lat"])
        ax.set_xticks([-30, -20])
        ax.set_xticklabels(["30°S", "20°S"])
        level_axis(ax, label=(i == 0), ticklabels=(i == 0))
        ps.letter(ax, 3 + i)
        ax2.axhspan(g_box, n + 1, color=C_GROUND, lw=0, zorder=6)
        ax2.set_xticks([1990, 2010])
        ax2.set_xticks([1980, 2000, 2020], minor=True)
        level_axis(ax2, label=(i == 0), ticklabels=(i == 0))
        ax2.tick_params(axis="x", which="both", labelsize=fs["tick"], length=2)
        ps.letter(ax2, 6 + i)
        if i == 1:
            ax1.set_xlabel(f"Mean trend ({tl.UNIT})", fontsize=fs["label"])
            ax.set_xlabel("Latitude (10-40°E land mean)", fontsize=fs["label"])
            ax2.set_xlabel("Year", fontsize=fs["label"])
    # legend of a-c)
    hd = [Line2D([], [], color="0.25", lw=1.1, ls=STYLE[rg], label=lab)
          for rg, lab in REGIONS if rg == SA[0] or regs]
    hd += [Line2D([], [], ls="none", marker="o", markersize=4, markerfacecolor="0.5",
                  markeredgecolor="black", markeredgewidth=0.4, label=f"p < {tl.P_PROFILE}"),
           Line2D([], [], ls="none", marker="x", markersize=4.5, color="0.4", markeredgewidth=1.2,
                  label=f"p ≥ {tl.P_PROFILE}"),
           Patch(facecolor=C_GROUND, label="Ground (Southern Africa)")]
    if len(hd) == 6:                     # columns fill first: regions on row 1, keys on row 2
        hd = [hd[0], hd[3], hd[1], hd[4], hd[2], hd[5]]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (top1 + h + 0.47) / H),
               ncol=3, frameon=False, fontsize=fs["small"], handlelength=2.2, columnspacing=1.2,
               labelspacing=0.3)
    wb = 3 * pw + 2 * gap
    ps.colourbar(fig, at(left + 0.15 * wb, top2 + h + 0.5, 0.7 * wb, 0.08), sec_norm, tl.CMAP,
                 f"Trend ({tl.UNIT}); dots: FDR q = 0.10", nticks=5)
    b0, b1 = config.BASELINE
    ps.colourbar(fig, at(left + 0.15 * wb, top3 + h + 0.42, 0.7 * wb, 0.08), a_norm, CMAP_ANOM,
                 f"Box-mean {calendar.month_abbr[month]} anomaly (°C, from {b0}-{b1})", nticks=5)
    ps.text(fig, W / 2, top1 - 0.45, f"{calendar.month_name[month]} temperature trends by level",
            ha="center", fontsize=fs["title"], fontweight="bold")
    ps.save(fig, tl.fig_dir(month) / f"ta_levels_by_level_{calendar.month_abbr[month].lower()}.png")


def regions_xlim(res, regs, months):
    v = [abs(float(x)) for m in months for r, _ in REGIONS for nm in tl.NAMES
         for x in (profile(res, regs, nm, r, m) or ([], [], [], ""))[1] if np.isfinite(x)]
    lim = max(v + [0.05]) * 1.1
    return -lim, lim


def plot_regions(res, regs, month, g, xlim=None):
    """Three panels: the mean trend profiles of Southern Africa, the tropics and the globe."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fs, W = config.FS, config.WIDTH["full"]
    n = len(LEVELS)
    left, gap, right = 0.6, 0.15, 0.1
    pw = (W - left - right - 2 * gap) / 3
    top, h = 0.55, 2.8
    H = top + h + 1.0
    fig, at = ps.figure("full", H)
    xlim = xlim or regions_xlim(res, regs, [month])
    for i, (region, lab) in enumerate(REGIONS):
        ax = at(left + i * (pw + gap), top, pw, h)
        for name in tl.NAMES:
            prof = profile(res, regs, name, region, month)
            if prof is not None:
                draw_profile(ax, prof, ps.colour(name), "-",
                             above_box_ground(prof[0], g, month, region))
        if region == SA[0] or regs:
            ax.axhspan(float(to_row(ground_ps(g, region, month))[0]), n + 1, color=C_GROUND,
                       lw=0, zorder=5)
        else:
            ax.text(0.5, 0.5, "run 'temperature_levels.py regions'", transform=ax.transAxes,
                    ha="center", va="center", fontsize=fs["small"], color="0.4")
        ax.axvline(0, color="black", lw=0.6, zorder=2)
        ax.set_xlim(*xlim)
        ax.grid(alpha=0.3, lw=0.4)
        level_axis(ax, label=(i == 0), ticklabels=(i == 0), room=0.6)
        ax.set_title(lab, fontsize=fs["small"], fontweight="bold", pad=3)
        ps.letter(ax, i)
        if i == 1:
            ax.set_xlabel(f"Trend ({tl.UNIT})", fontsize=fs["label"])
    years = {nm: (profile(res, regs, nm, SA[0], month) or [None] * 4)[3] for nm in tl.NAMES}
    hd = [Line2D([], [], color=ps.colour(nm), lw=1.1, marker="o", markersize=3.5,
                 markeredgecolor="black", markeredgewidth=0.4,
                 label=f"{ps.label(nm)} ({years[nm]})") for nm in tl.NAMES if years[nm]]
    hd += [Line2D([], [], ls="none", marker="o", markersize=4, markerfacecolor="0.5",
                  markeredgecolor="black", markeredgewidth=0.4, label=f"p < {tl.P_PROFILE}"),
           Line2D([], [], ls="none", marker="x", markersize=4.5, color="0.4",
                  markeredgewidth=1.2, label=f"p ≥ {tl.P_PROFILE}"),
           Patch(facecolor=C_GROUND, label="Ground")]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (top + h + 0.5) / H),
               ncol=3, frameon=False, fontsize=fs["small"], handlelength=1.6, columnspacing=1.2)
    ps.text(fig, W / 2, top - 0.35, f"{calendar.month_name[month]} temperature trends by level, "
            f"{'land' if tl.REGION_LAND_ONLY else 'land and sea'} means", ha="center",
            fontsize=fs["title"], fontweight="bold")
    ps.save(fig, tl.fig_dir(month) / f"ta_levels_regions_{calendar.month_abbr[month].lower()}.png")


def plot(months):
    ps.setup()
    res = tl.read_all()
    regs = tl.read_regions()
    if not regs:
        print("[WARN] no tropics/globe files: run 'python temperature_levels.py regions'", flush=True)
    g = ground()
    same = SAME_SCALE_ALL_MONTHS and len(months) > 1
    sn = sec_norm_of(res, months) if same else None
    an = anom_norm(res, months) if same else None
    xlim = regions_xlim(res, regs, months) if same else None
    for m in months:
        x = xlim or regions_xlim(res, regs, [m])            # one axis for all regions
        plot_month(res, m, g, sn, x, an, regs)
        plot_regions(res, regs, m, g, x)
        warming_table(res, m, g, regs)


if __name__ == "__main__":
    plot([int(a) for a in sys.argv[1:]] or MONTHS)
