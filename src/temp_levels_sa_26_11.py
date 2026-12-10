"""
Southern Africa temperature trends by level: one summary figure. ERA5, MERRA-2 and JRA-3Q;
land (10-40E, 35-10S), from the data files of temperature_levels.py (nothing is recomputed).

Run:  python temp_levels_sa_summary.py          October (MONTH)
      python temp_levels_sa_summary.py 9        another month for d) and e-g)

FIGURE  results/temperature_levels/<month>/ta_sa_summary_<mon>.png
  a-c) box-mean trend for every month (x) and level (y), one panel per dataset (dots:
       p < 0.05; the month of d) boxed)
  d)   area-weighted box-mean trend on every level, the three datasets overlaid (circles:
       p < 0.05 for the regional series, lag-1 n_eff; crosses: not significant)
  e-g) box-mean October anomaly (from config.BASELINE = 1991-2020) for every year and level
       (CMAP_ANOM)
  Levels evenly spaced, one row each. Grey: whole levels below the ground, i.e. below the
  median surface pressure of the box's land (MERRA-2 climatology of that month): more than
  half of the box's land is below the level (temp_levels_profile.ground); those levels are
  left out of d).
"""
from __future__ import annotations

import calendar
import sys

import numpy as np

import config
import plotstyle as ps
import temperature_levels as tl

try:
    import temp_levels_profile as tp
except ImportError:                          # the module's original name
    import temperature_levels_profile as tp

MONTH = 10
CMAP_ANOM = "bwr"


def ground_row(ps_hpa):
    """Upper edge (row units) of the grey: the whole rows of the levels below ps_hpa."""
    return np.array([sum(l <= p for l in tp.LEVELS) - 0.5 for p in np.atleast_1d(ps_hpa)])


def month_panel(ax, d, g, norm, month=None):
    """Box-mean trend by month (x) and level (y); dots: p < P_PROFILE; grey: the ground;
    the month of a) boxed."""
    from matplotlib.patches import Rectangle
    n = len(tp.LEVELS)
    ax.set_facecolor(tp.C_GROUND)
    if d is not None:
        q = d[["box_trend", "box_p"]].transpose("lev", "month")
        m, y = q.month.values, tp.rows_of(q.lev.values)
        ax.pcolormesh(m, y, q.box_trend.values, cmap=tl.CMAP, norm=norm, shading="nearest",
                      rasterized=True, zorder=1)
        s = q.box_p.values < tl.P_PROFILE
        mm, yy = np.meshgrid(m, y)
        ax.scatter(mm[s], yy[s], s=4, color=config.DOT_COLOUR, linewidths=0, zorder=3)
    edge = ground_row(g.box_ps.sel(month=range(1, 13)).values)   # whole cells, Jan-Dec
    ax.fill_between(np.arange(0.5, 13.5), np.append(edge, edge[-1]), n + 1, step="post",
                    color=tp.C_GROUND, lw=0, zorder=5)
    if month is not None:
        ax.add_patch(Rectangle((month - 0.5, -0.5), 1, n, fill=False, ec="black", lw=1.0,
                               zorder=6, clip_on=False))
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([c[0] for c in calendar.month_abbr[1:]])
    ax.tick_params(axis="x", labelsize=config.FS["tick"], length=2)


def plot(month=MONTH):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ps.setup()
    res = tl.read_all()
    if "box_anom" not in next(iter(res.values())):
        raise SystemExit("no anomaly series in the data files: run "
                         "'python temperature_levels.py compute' (it reads from the caches)")
    g = tp.ground()
    fs, W = config.FS, config.WIDTH["full"]
    n = len(tp.LEVELS)
    mon = calendar.month_abbr[month]
    names = [nm for nm in tl.NAMES if nm in res]
    # ---- layout (inches)
    left, right = 0.55, 0.08
    pa, gap_a, gap = 1.3, 0.15, 0.08                     # row 1: three month panels, then
    pm = (W - left - pa - gap_a - 2 * gap - right) / 3   # the month's profile (d)
    xa = left + 3 * pm + 2 * gap + gap_a
    gap3 = 0.28                                          # row 2: room for 2020 | 1980
    p3 = (W - left - 2 * gap3 - right) / 3
    top1, h1 = 0.95, 1.9
    top2, h2 = top1 + h1 + 1.55, 1.8                     # room for the row heading
    H = top2 + h2 + 0.95
    fig, at = ps.figure("full", H)

    tnorm = ps.sym_norm([d.box_trend.values for d in res.values()], cmap=tl.CMAP)
    anorm = ps.sym_norm([d.box_anom.sel(month=month).values for d in res.values()],
                        cmap=CMAP_ANOM)
    g_box = float(ground_row(float(g.box_ps.sel(month=month)))[0])

    # d) box-mean profiles, overlaid (right end of row 1)
    ax = at(xa, top1, pa, h1)
    for nm in names:
        o = res[nm].sel(month=month)
        tp.draw_profile(ax, (o.lev.values, o.box_trend.values, o.box_p.values, ""),
                        ps.colour(nm), "-", tp.above_box_ground(o.lev.values, g, month))
    ax.axhspan(g_box, n + 1, color=tp.C_GROUND, lw=0, zorder=8)
    ax.axvline(0, color="black", lw=0.6, zorder=2)
    ax.grid(alpha=0.3, lw=0.4)
    tp.level_axis(ax, label=False, ticklabels=False)     # rows line up with a-c
    ax.set_xlabel(f"{mon} trend ({tl.UNIT})", fontsize=fs["label"])
    ax.set_title(f"{calendar.month_name[month]} trends", fontsize=fs["small"],
                 fontweight="bold", pad=3)
    ps.letter(ax, 3)

    # a-c) every month
    for i, nm in enumerate(tl.NAMES):
        ax = at(left + i * (pm + gap), top1, pm, h1)
        month_panel(ax, res.get(nm), g, tnorm, month)
        tp.level_axis(ax, label=(i == 0), ticklabels=(i == 0))
        if nm in res:
            ax.set_title(f"{ps.label(nm)} ({res[nm].attrs['years']})", fontsize=fs["small"],
                         fontweight="bold", color=ps.colour(nm), pad=3)
        ps.letter(ax, i)
    x0 = left
    wb = 3 * pm + 2 * gap
    ps.text(fig, x0 + wb / 2, top1 - 0.36, "Monthly vertical temperature trends", ha="center",
            fontsize=fs["label"], fontweight="bold")
    ps.colourbar(fig, at(x0 + 0.1 * wb, top1 + h1 + 0.45, 0.8 * wb, 0.08), tnorm, tl.CMAP,
                 f"Trend ({tl.UNIT}); dots: p < {tl.P_PROFILE}", nticks=5)

    # e-g) anomaly Hovmoellers
    for i, nm in enumerate(tl.NAMES):
        x = left + i * (p3 + gap3)
        ax = at(x, top2, p3, h2)
        ax.set_facecolor(tp.C_GROUND)
        if nm in res:
            an = res[nm].box_anom.sel(month=month).transpose("lev", "year")
            y = tp.rows_of(an.lev.values)
            k = np.argsort(y)
            ax.pcolormesh(an.year.values, y[k], an.values[k], cmap=CMAP_ANOM, norm=anorm,
                          shading="nearest", rasterized=True, zorder=1)
            ax.set_xlim(an.year.values[0] - 0.5, an.year.values[-1] + 0.5)
            ax.set_title(ps.label(nm), fontsize=fs["small"], fontweight="bold",
                         color=ps.colour(nm), pad=3)
        ax.axhspan(g_box, n + 1, color=tp.C_GROUND, lw=0, zorder=6)
        ax.set_xticks([1980, 2000, 2020])
        ax.set_xticks([1990, 2010], minor=True)
        ax.tick_params(axis="x", which="both", labelsize=fs["tick"], length=2)
        tp.level_axis(ax, label=(i == 0), ticklabels=(i == 0))
        ps.letter(ax, 4 + i)
        if i == 1:
            ax.set_xlabel("Year", fontsize=fs["label"])

    wb3 = 3 * p3 + 2 * gap3
    b0, b1 = config.BASELINE
    ps.text(fig, left + wb3 / 2, top2 - 0.33,
            f"{calendar.month_name[month]} anomaly timeseries", ha="center",
            fontsize=fs["label"], fontweight="bold")
    ps.colourbar(fig, at(left + 0.15 * wb3, top2 + h2 + 0.42, 0.7 * wb3, 0.08), anorm, CMAP_ANOM,
                 f"Box-mean anomaly from {b0}-{b1} (°C)", nticks=5)

    # legend and title
    hd = [Line2D([], [], color=ps.colour(nm), lw=1.1, label=ps.label(nm)) for nm in names]
    hd += [Line2D([], [], ls="none", marker="o", markersize=4, markerfacecolor="0.5",
                  markeredgecolor="black", markeredgewidth=0.4, label=f"p < {tl.P_PROFILE}"),
           Line2D([], [], ls="none", marker="x", markersize=4.5, color="0.4",
                  markeredgewidth=1.2, label=f"p ≥ {tl.P_PROFILE}"),
           Patch(facecolor=tp.C_GROUND, label="Ground")]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.08 / H), ncol=6,
               frameon=False, fontsize=fs["small"], handlelength=1.6, columnspacing=1.0)
    ps.save(fig, tl.fig_dir(month) / f"ta_sa_summary_{mon.lower()}.png")


if __name__ == "__main__":
    plot(int(sys.argv[1]) if len(sys.argv) > 1 else MONTH)
