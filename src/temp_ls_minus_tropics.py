"""
How much faster does Southern Africa warm than the tropics, level by level? Land only, ERA5,
MERRA-2 and JRA-3Q.

For every pressure level p and year t (one calendar month at a time):
    D(t, p) = T_SA(t, p) - T_tropics(t, p)
with T_SA the land mean over 10-40E, 35-10S and T_tropics the land mean over 30S-30N, both
above the ground and as anomalies from the config.BASELINE (1991-2020) climatology of that
month. The trend of D is estimated with the same OLS (lag-1 n_eff <= n) as everything else.
Because OLS is linear and the years are identical,
    beta_D(p) = beta_SA(p) - beta_tropics(p)
(the script checks this); what D adds is the significance of the difference: SA and tropics
share their year-to-year variability, so the test on D is not the same as comparing the two
trends' own p values.

Run:  python temperature_sa_minus_tropics.py            October (MONTHS)
      python temperature_sa_minus_tropics.py 9 10 11    these months
      (needs the data files of 'python temperature_levels.py compute' and '... regions')

FIGURES  results/temperature_levels/sa_minus_tropics/
  ta_sa_minus_tropics_<mon>.png  one column per dataset
    a-c) trend profiles: Southern Africa (solid), tropics (dashed) and D (black, 95%
         confidence interval as a bar; circles: p < 0.05 for D, crosses: not significant)
    d-f) D(t, p) for every year (x) and level (y)
    g-i) beta_D for every month (x) and level (y) (dots: p < 0.05; the plotted month boxed)
    Grey: below the ground (more than half of the box's land below that level, as in
    temperature_levels_profile.py); those levels are left out of D.
  ta_sa_minus_tropics_month_level.png  a-c) beta_D for every month (x) and level (y), one
    panel per dataset (dots: p < 0.05)
TABLE  ta_sa_minus_tropics_<mon>.csv / .txt (printed): per dataset and level beta_SA,
  beta_tropics, beta_D, its 95% CI and p, and beta_SA - beta_tropics as the check
"""
from __future__ import annotations

import calendar
import sys

import numpy as np
import pandas as pd
import scipy.stats as sps
import xarray as xr

import config
import plotstyle as ps
import stats
import temperature_levels as tl
import temp_levels_profile as tp

MONTHS = [10]
TROPICS = "tropics_30"
P_SIG = 0.05
OUT = config.RESULTS / tl.OUT / "sa_minus_tropics"
CMAP_D = "RdBu_r"


def series(res, regs, name):
    """(sa, tropics, D) anomalies (year, month, lev) over the dataset's common years."""
    sa = res[name].box_anom
    tr = stats.anomalies(regs[name].series.sel(region=TROPICS, drop=True))
    yrs = np.intersect1d(sa.year.values, tr.year.values)
    levs = np.intersect1d(sa.lev.values, tr.lev.values)
    sa, tr = (x.sel(year=yrs, lev=levs).astype("float64") for x in (sa, tr))
    return sa, tr, sa - tr


def ci95(trend, p, n_eff):
    """Half-width of the 95% interval, from the trend, its p and n_eff (t with n_eff - 2)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        df = n_eff - 2
        se = np.abs(trend) / sps.t.isf(p / 2, df)
        return se * sps.t.isf(0.025, df)


def compute(res, regs, g):
    """Dataset {name: Dataset(month, lev)} with the three trends, p, n_eff, the CI of D."""
    out = {}
    for name in tl.NAMES:
        if name not in res or name not in regs:
            continue
        sa, tr, D = series(res, regs, name)
        keep = xr.DataArray(np.array([[l <= float(g.box_ps.sel(month=m)) for l in D.lev.values]
                                      for m in D.month.values]),
                            dims=("month", "lev"), coords={"month": D.month, "lev": D.lev})
        st = {k: stats.ols_stats(v.where(keep)) for k, v in (("sa", sa), ("tr", tr), ("D", D))}
        ds = xr.Dataset({
            "beta_sa": st["sa"].trend, "p_sa": st["sa"].p,
            "beta_tr": st["tr"].trend, "p_tr": st["tr"].p,
            "beta_D": st["D"].trend, "p_D": st["D"].p, "n_eff_D": st["D"].n_eff,
            "ci_D": ci95(st["D"].trend, st["D"].p, st["D"].n_eff),
            "D": D.where(keep).astype("float32")})
        ds.attrs = {"dataset": name, "years": f"{int(D.year[0])}-{int(D.year[-1])}"}
        err = float(np.nanmax(np.abs(ds.beta_D - (ds.beta_sa - ds.beta_tr))))
        print(f"{name}: max |beta_D - (beta_SA - beta_tropics)| = {err:.2e} °C/decade "
              "(0 up to rounding: same years, linear OLS)", flush=True)
        out[name] = ds
    if not out:
        raise SystemExit("no tropics files: run 'python temperature_levels.py regions' first")
    return out


def table(out, month):
    rows = []
    for name, ds in out.items():
        o = ds.sel(month=month)
        for l in o.lev.values:
            q = o.sel(lev=l)
            rows.append({"dataset": name, "years": ds.attrs["years"], "level_hPa": int(l),
                         "beta_SA": float(q.beta_sa), "p_SA": float(q.p_sa),
                         "beta_tropics": float(q.beta_tr), "p_tropics": float(q.p_tr),
                         "beta_D": float(q.beta_D), "ci95_D": float(q.ci_D), "p_D": float(q.p_D),
                         "n_eff_D": float(q.n_eff_D),
                         "check_beta_SA_minus_beta_tropics": float(q.beta_sa - q.beta_tr)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    mon = calendar.month_abbr[month].lower()
    df.to_csv(OUT / f"ta_sa_minus_tropics_{mon}.csv", index=False, float_format="%.4f")
    lines = [f"{calendar.month_name[month]}: Southern Africa (10-40E, 35-10S) minus tropics "
             f"(30S-30N), land above the ground, °C per decade",
             f"D = T_SA - T_tropics; * p < {P_SIG} (lag-1 n_eff); levels below the box's "
             "ground left out"]
    for name in out:
        d = df[(df.dataset == name) & df.beta_D.notna()]
        if d.empty:
            continue
        lines += ["", f"{name} ({d.years.iloc[0]})",
                  f"{'hPa':>5} {'beta_SA':>9} {'beta_trop':>10} {'beta_D':>9} {'95% CI':>9} "
                  f"{'p_D':>7}"]
        for r in d.itertuples():
            lines.append(f"{r.level_hPa:>5} {r.beta_SA:+9.3f} {r.beta_tropics:+10.3f} "
                         f"{r.beta_D:+8.3f}{'*' if r.p_D < P_SIG else ' '} ±{r.ci95_D:7.3f} "
                         f"{r.p_D:7.3f}")
        b = d.loc[d.beta_D.idxmax()]
        lines.append(f"  largest SA excess: {b.level_hPa} hPa, {b.beta_D:+.3f} °C per decade "
                     f"({stats.p_text(b.p_D)})")
    txt = "\n".join(lines)
    (OUT / f"ta_sa_minus_tropics_{mon}.txt").write_text(txt + "\n")
    print("\n" + txt + "\n", flush=True)


def month_level_panel(ax, ds, g, norm, month=None):
    """beta_D by month (x) and level (y): dots p < P_SIG; grey: the box's ground."""
    n = len(tp.LEVELS)
    ax.set_facecolor(tp.C_GROUND)
    if ds is not None:
        d = ds[["beta_D", "p_D"]].transpose("lev", "month")
        m, y = d.month.values, tp.rows_of(d.lev.values)
        ax.pcolormesh(m, y, d.beta_D.values, cmap=CMAP_D, norm=norm, shading="nearest",
                      rasterized=True, zorder=1)
        s = d.p_D.values < P_SIG
        mm, yy = np.meshgrid(m, y)
        ax.scatter(mm[s], yy[s], s=4, color=config.DOT_COLOUR, linewidths=0, zorder=3)
    gr = tp.to_row(g.box_ps.values)
    ax.fill_between(np.arange(1, 13), gr, n + 1, step="mid", color=tp.C_GROUND, lw=0, zorder=5)
    if month is not None:                                  # the month of rows a-f
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((month - 0.5, -0.5), 1, n, fill=False, ec="black", lw=1.0,
                               zorder=6, clip_on=False))
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([c[0] for c in calendar.month_abbr[1:]])
    ax.tick_params(axis="x", labelsize=config.FS["tick"], length=2)


def bD_norm(out):
    return ps.sym_norm([ds.beta_D.values for ds in out.values()], cmap=CMAP_D)


def plot_month(out, month, g, xlim=None, dnorm=None, mnorm=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fs, W = config.FS, config.WIDTH["full"]
    n = len(tp.LEVELS)
    left, gap, right = 0.6, 0.12, 0.08
    pw = (W - left - 2 * gap - right) / 3
    h = 1.75                            # three rows: H about 9 in
    top1 = 0.65
    top2 = top1 + h + 1.1               # d-f) D(t, p)
    top3 = top2 + h + 1.0               # g-i) beta_D by month and level
    H = top3 + h + 0.95
    fig, at = ps.figure("full", H)
    g_box = float(tp.to_row(g.box_ps.sel(month=month))[0])
    if xlim is None:
        v = [abs(float(x)) for ds in out.values() for k in ("beta_sa", "beta_tr")
             for x in ds[k].sel(month=month).values if np.isfinite(x)]
        v += [abs(float(b)) + float(c) for ds in out.values()
              for b, c in zip(ds.beta_D.sel(month=month).values, ds.ci_D.sel(month=month).values)
              if np.isfinite(b) and np.isfinite(c)]
        lim = max(v + [0.05]) * 1.08
        xlim = (-lim, lim)
    dnorm = dnorm or ps.sym_norm([ds.D.sel(month=month).values for ds in out.values()], cmap=CMAP_D)
    mnorm = mnorm or bD_norm(out)
    for i, name in enumerate(tl.NAMES):
        x = left + i * (pw + gap)
        ax1 = at(x, top1, pw, h)
        ax2 = at(x, top2, pw, h)
        ax2.set_facecolor(tp.C_GROUND)
        ax3 = at(x, top3, pw, h)
        month_level_panel(ax3, out.get(name), g, mnorm, month)
        tp.level_axis(ax3, label=(i == 0), ticklabels=(i == 0))
        ps.letter(ax3, 6 + i)
        if i == 1:
            ax3.set_xlabel("Month", fontsize=fs["label"])
        if name in out:
            ds = out[name]
            o = ds.sel(month=month)
            y = tp.rows_of(o.lev.values)
            ok = np.isfinite(o.beta_D.values)
            k = np.argsort(y[ok])
            c = ps.colour(name)
            ax1.plot(o.beta_sa.values[ok][k], y[ok][k], color=c, lw=1.1, ls="-", zorder=3)
            ax1.plot(o.beta_tr.values[ok][k], y[ok][k], color=c, lw=1.1, ls="--", zorder=3)
            b, ci, p = o.beta_D.values, o.ci_D.values, o.p_D.values
            ax1.errorbar(b[ok], y[ok], xerr=ci[ok], fmt="none", ecolor="black", elinewidth=0.8,
                         capsize=1.5, zorder=4)
            ax1.plot(b[ok][k], y[ok][k], color="black", lw=1.3, zorder=5)
            s, ns = ok & (p < P_SIG), ok & ~(p < P_SIG)
            ax1.scatter(b[s], y[s], s=18, color="black", marker="o", zorder=6)
            ax1.scatter(b[ns], y[ns], s=22, color="black", marker="x", lw=1.1, zorder=6)
            ax1.set_title(f"{ps.label(name)} ({ds.attrs['years']})", fontsize=fs["small"],
                          fontweight="bold", color=c, pad=3)
            Dm = o.D.transpose("lev", "year")
            kk = np.argsort(y)
            ax2.pcolormesh(Dm.year.values, y[kk], Dm.values[kk], cmap=CMAP_D, norm=dnorm,
                           shading="nearest", rasterized=True, zorder=1)
            ax2.set_xlim(Dm.year.values[0] - 0.5, Dm.year.values[-1] + 0.5)
        for ax in (ax1, ax2):
            ax.axhspan(g_box, n + 1, color=tp.C_GROUND, lw=0, zorder=7)
        ax1.axvline(0, color="0.3", lw=0.6, zorder=2)
        ax1.set_xlim(*xlim)
        ax1.grid(alpha=0.3, lw=0.4)
        tp.level_axis(ax1, label=(i == 0), ticklabels=(i == 0), room=0.6)
        tp.level_axis(ax2, label=(i == 0), ticklabels=(i == 0))
        ax2.set_xticks([1990, 2010])
        ax2.set_xticks([1980, 2000, 2020], minor=True)
        ax2.tick_params(axis="x", which="both", labelsize=fs["tick"], length=2)
        ps.letter(ax1, i)
        ps.letter(ax2, 3 + i)
        if i == 1:
            ax1.set_xlabel(f"Trend ({tl.UNIT})", fontsize=fs["label"])
            ax2.set_xlabel("Year", fontsize=fs["label"])
    hd = [Line2D([], [], color="0.4", lw=1.1, ls="-", label="Southern Africa (10-40°E, 35-10°S)"),
          Line2D([], [], color="0.4", lw=1.1, ls="--", label="Tropics (30°S-30°N)"),
          Line2D([], [], color="black", lw=1.3, label="D = SA − tropics (95% CI)"),
          Line2D([], [], ls="none", marker="o", markersize=4, color="black", label=f"D: p < {P_SIG}"),
          Line2D([], [], ls="none", marker="x", markersize=4.5, color="black", markeredgewidth=1.1,
                 label=f"D: p ≥ {P_SIG}"),
          Patch(facecolor=tp.C_GROUND, label="Ground")]
    hd = [hd[0], hd[3], hd[1], hd[4], hd[2], hd[5]]       # regions on row 1
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - (top1 + h + 0.47) / H),
               ncol=3, frameon=False, fontsize=fs["small"], handlelength=2.2, columnspacing=1.0,
               labelspacing=0.3)
    wb = 3 * pw + 2 * gap
    ps.colourbar(fig, at(left + 0.15 * wb, top2 + h + 0.42, 0.7 * wb, 0.08), dnorm, CMAP_D,
                 f"D: SA − tropics {calendar.month_abbr[month]} anomaly (°C)", nticks=5)
    ps.colourbar(fig, at(left + 0.15 * wb, top3 + h + 0.42, 0.7 * wb, 0.08), mnorm, CMAP_D,
                 f"Trend of D, every month ({tl.UNIT}); dots: p < {P_SIG}", nticks=5)
    ps.text(fig, W / 2, top1 - 0.45, f"{calendar.month_name[month]} warming of Southern Africa "
            "relative to the tropics, land", ha="center", fontsize=fs["title"], fontweight="bold")
    ps.save(fig, OUT / f"ta_sa_minus_tropics_{calendar.month_abbr[month].lower()}.png")


def plot_month_level(out, g):
    fs, W = config.FS, config.WIDTH["full"]
    left, gap, right = 0.6, 0.12, 0.08
    pw = (W - left - 2 * gap - right) / 3
    top, h = 0.6, 2.3
    H = top + h + 0.95
    fig, at = ps.figure("full", H)
    norm = bD_norm(out)
    for i, name in enumerate(tl.NAMES):
        ax = at(left + i * (pw + gap), top, pw, h)
        month_level_panel(ax, out.get(name), g, norm)
        if name in out:
            ax.set_title(f"{ps.label(name)} ({out[name].attrs['years']})", fontsize=fs["small"],
                         fontweight="bold", color=ps.colour(name), pad=3)
        tp.level_axis(ax, label=(i == 0), ticklabels=(i == 0))
        ps.letter(ax, i)
    ps.colourbar(fig, at(left + 0.6, top + h + 0.4, W - left - right - 1.2, 0.1), norm, CMAP_D,
                 f"Trend of D = SA − tropics ({tl.UNIT}); dots: p < {P_SIG}")
    ps.text(fig, W / 2, top - 0.4, "Southern Africa minus tropics warming by month and level, land",
            ha="center", fontsize=fs["title"], fontweight="bold")
    ps.save(fig, OUT / "ta_sa_minus_tropics_month_level.png")


def main(months):
    ps.setup()
    res, regs, g = tl.read_all(), tl.read_regions(), tp.ground()
    out = compute(res, regs, g)
    plot_month_level(out, g)
    for m in months:
        plot_month(out, m, g)
        table(out, m)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or MONTHS)