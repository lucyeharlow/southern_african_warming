"""
What explains October warming (and surface sunshine) over Southern Africa? Multiple linear
regressions, ERA5, MERRA-2 and JRA-3Q separately, land only:

    Y(t) = a + sum_i beta_i X_i(t) + beta_time * t + e(t)

TARGETS AND PREDICTORS (FULL; CIRCULATION = omega300, chi200 only, for every target)
  t2m   2 m temperature      SW down, total cloud, q 2 m, omega300, chi200
  t850  850 hPa temperature  SW down, total cloud, q850, omega300, chi200
  t300  300 hPa temperature  SW down, total cloud, q850, omega300, chi200
  sw    surface SW down      total cloud, q 2 m, omega300, chi200, 2 m temperature
  Near-surface humidity (q2m) for the surface targets: q850 is below the ground over the
  plateau, so those cells (the highveld, Lesotho, the Namibian highlands) would drop out.
  If a dataset has no near-surface humidity file, q850 is used instead (logged, and marked
  in the table).

Run:  python temperature_regression.py            box regressions and maps
      python temperature_regression.py box        box regressions only (quick)
      python temperature_regression.py maps       maps only
      python temperature_regression.py plot       redraw from the saved table and map files
      python temperature_regression.py check      print the years every variable has (no fit)
      (reads through the caches of temperature_trends.py, temperature_levels.py,
      sw_down_trends.py, cloud_fraction_trends.py, humidity_trends.py, omega_trends.py and
      velocity_potential.py; any not made yet are read from the raw files)

WHY TIME IS IN THE MODEL, AND THE TREND ATTRIBUTION
  With time as a predictor, the other betas equal those of the detrended anomalies regressed
  on the detrended predictors (Frisch-Waugh-Lovell): year-to-year sensitivities, not driven
  by shared trends. The OLS normal equations then split the target's trend exactly:
      trend(Y) = sum_i beta_i * trend(X_i) + beta_time
  beta_i * trend(X_i): the change explained through X_i's own trend; beta_time: the trend left
  over. The script checks the identity.
TWO MODELS  FULL and CIRCULATION (omega300, chi200, time). Circulation can act through cloud,
  SW and humidity, which then take up its effect in FULL; comparing the time terms shows how
  much of the trend circulation explains on its own, and how much the local thermodynamic
  predictors add.
STANDARDISED COEFFICIENTS  beta_i * SD(detrended X_i), per standard deviation of the predictor.
  COLLINEARITY: the VIF of each predictor (VIF > 5-10: its own beta is poorly determined;
  the fit and the attribution of the related predictors' sum still hold).
SKILL  R2, adjusted R2 and leave-one-out cross-validated R2 (hat matrix).
SIGNIFICANCE  t tests with the residuals' lag-1 n_eff = n (1 - r1) / (1 + r1) <= n and
  n_eff - k - 2 degrees of freedom; maps: Benjamini-Hochberg FDR over each map's land cells.

DATA (October, the dataset's config.YEARS, the years every variable has)
  t2m     temperature_trends.load          t850, t300  temperature_levels.load
  sw      sw_down_trends.load (W m-2)      cf    cloud_fraction_trends.load: total (%)
  q850    humidity_trends.load q (g kg-1)  w300  omega_trends.load at 300 hPa (10^-2 Pa s-1)
  chi200  velocity_potential.load_reanalysis (10^6 m2 s-1)
  q2m     ERA5: 2 m dewpoint file (Q2M_ERA5_PATTERNS) -> q with the MERRA-2 climatological
          October surface pressure; MERRA-2: instM_2d_asm_Nx QV2M; JRA-3Q: Q2M_JRA3Q
          (g kg-1)
  850 hPa fields are masked below the ground (MERRA-2 climatological surface pressure).
  Box (10-40E, 35-10S): area-weighted land means; chi200 over the whole box (a large-scale
  index). Years missing entirely are dropped before the box mean.
  Maps: predictors interpolated (bilinear) to the target's grid; chi200 is the box index at
  every cell (CHI_LOCAL = False).

OUTPUTS  results/temperature_regression/
  regression_box_temperature.png  rows: t2m, t850, t300; left: standardised betas (95% CI;
      filled: p < 0.05); right: trend attribution (diamond: observed trend)
  regression_box_sw.png  the same for surface SW down
  regression_models_box.png  per target: the observed trend and the trend left unexplained
      (beta_time) by the CIRCULATION and FULL models, with their R2 and LOO R2
  regression_box.csv / .txt (printed): every model's coefficients, p, VIF, predictor trends,
      contributions, R2, LOO R2, the predictor correlations and the identity check
  regression_sensitivity_<target>.png, regression_attribution_<target>.png: FULL model maps
      (rows: datasets)
DATA FILES  data/temperature_regression/maps_<target>_<dataset>.nc
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd
import scipy.signal as spsig
import scipy.stats as sps
import xarray as xr

import config
import masks
import plotstyle as ps
import readers as rd
import stats

MONTH = 10
BOX = "southern_africa"
NAMES = ["ERA5", "MERRA-2", "JRA-3Q"]
TARGETS = ["t2m", "t850", "t300", "sw"]
FULL = {"t2m": ["sw", "cf", "q2m", "w300", "chi200"],
        "t850": ["sw", "cf", "q850", "w300", "chi200"],
        "t300": ["sw", "cf", "q850", "w300", "chi200"],
        "sw": ["cf", "q2m", "w300", "chi200", "t2m"]}
CIRCULATION = ["w300", "chi200"]
MODELS = {"full": FULL, "circulation": {t: CIRCULATION for t in TARGETS}}
TITLE = {"t2m": "2 m temperature", "t850": "850 hPa temperature",
         "t300": "300 hPa temperature", "sw": "Surface SW↓"}
LABEL = {"sw": "SW↓ (surface)", "cf": "Total cloud", "q850": "q (850 hPa)", "q2m": "q (2 m)",
         "w300": "ω (300 hPa)", "chi200": "χ (200 hPa)", "t2m": "T (2 m)",
         "t850": "T (850 hPa)", "t300": "T (300 hPa)", "time": "Time (residual trend)"}
UNIT = {"sw": "W m$^{-2}$", "cf": "%", "q850": "g kg$^{-1}$", "q2m": "g kg$^{-1}$",
        "w300": "10$^{-2}$ Pa s$^{-1}$", "chi200": "10$^6$ m$^2$ s$^{-1}$", "t2m": "°C",
        "t850": "°C", "t300": "°C"}
PLAIN_UNIT = {"sw": "W m-2", "cf": "%", "q850": "g kg-1", "q2m": "g kg-1",
              "w300": "1e-2 Pa s-1", "chi200": "1e6 m2 s-1", "t2m": "degC", "t850": "degC",
              "t300": "degC"}
Q2M_ERA5_PATTERNS = ["global_2m_dewpoint_temperature.nc", "*2m_dewpoint*.nc",
                     "global/*dewpoint*.nc", "global/*2m_dewpoint*/*.nc"]
Q2M_JRA3Q = "spfh2m-hgt-an-gauss"           # JRA-3Q 2 m specific humidity (kg kg-1)
CHI_LOCAL = False
PAD = 1.5                                   # degrees read around the box (interpolation)
P_SIG = 0.05
OUT = config.RESULTS / "temperature_regression"
OUT_DATA = config.DATA / "temperature_regression"
TICKS = dict(xticks=[15, 25, 35], yticks=[-30, -20])


def per_decade(target):
    return f"{UNIT[target]} decade$^{{-1}}$"


def needed():
    return sorted({v for m in MODELS.values() for t in TARGETS for v in m[t]} | set(TARGETS))


# ---------------------------------------------------------------- reading
def october(da):
    """(year, lat, lon) October field, without scalar month/lev coordinates."""
    if "month" in da.dims:
        da = da.sel(month=MONTH)
    da = da.squeeze(drop=True) if "lev" in da.dims and da.sizes["lev"] == 1 else da
    drop = [c for c in da.coords if c not in da.dims and c not in ("lat", "lon", "year")]
    return da.drop_vars(drop).transpose("year", "lat", "lon").astype("float64")


_PSC = {}


def ps_october(da):
    """MERRA-2 climatological October surface pressure (hPa) on da's grid."""
    if "psc" not in _PSC:
        _PSC["psc"] = rd.surface_pressure_clim(BOX, pad=PAD + 1).sel(month=MONTH, drop=True)
    return _PSC["psc"].interp(lat=da.lat, lon=da.lon, kwargs={"fill_value": None})


def below_ground_masked(da, lev):
    return da.where(lev <= ps_october(da)) if config.MASK_BELOW_GROUND else da


def q_from_dewpoint(td_c, p_hpa):
    """Specific humidity (g kg-1) from dewpoint (degC) and pressure (hPa), Bolton (1980)."""
    e = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    return 1000.0 * 0.622 * e / (p_hpa - 0.378 * e)


def load_q2m(name):
    if name == "ERA5":
        for pat in Q2M_ERA5_PATTERNS:
            hits = sorted(glob.glob(str(config.RAW["era5"] / pat)))
            if not hits:
                continue
            if len(hits) == 1:
                with xr.open_dataset(hits[0]) as ds:
                    var = "d2m" if "d2m" in ds else list(ds.data_vars)[0]
                td = rd.single_file(hits[0], var, BOX, offset=-273.15, pad=PAD, months=[MONTH])
            else:
                with xr.open_dataset(hits[0]) as ds:
                    var = "d2m" if "d2m" in ds else list(ds.data_vars)[0]
                d = str(config.RAW["era5"] / pat).rsplit("/", 1)[0]
                td = rd.era5_yearly(d, pat.rsplit("/", 1)[-1], var, BOX, offset=-273.15, pad=PAD,
                                    months=[MONTH])
            td = october(td)
            return q_from_dewpoint(td, ps_october(td))
        raise FileNotFoundError(f"no ERA5 2 m dewpoint file ({', '.join(Q2M_ERA5_PATTERNS)})")
    if name == "MERRA-2":
        return rd.merra2("instM_2d_asm_Nx", "QV2M", BOX, scale=1000.0, pad=PAD, months=[MONTH])
    return rd.jra3q("", Q2M_JRA3Q, BOX, scale=1000.0, pad=PAD, months=[MONTH])


def load_var(name, var):
    """October field (year, lat, lon) over the box + PAD."""
    if var == "t2m":
        import temperature_trends as tt
        da = tt.load(name)
    elif var in ("t850", "t300"):
        import temperature_levels as tl
        lev = float(var[1:])
        da = below_ground_masked(october(rd.cut(tl.load(name).sel(lev=lev), BOX, PAD)), lev)
    elif var == "sw":
        import sw_trends as swt
        da = swt.load(name)
    elif var == "cf":
        import cloud_fraction_trends as cft
        da = cft.load(name)["total"]
    elif var == "q850":
        import humidity_850 as ht
        da = below_ground_masked(october(rd.cut(ht.load(name, 850)["q"], BOX, PAD)), 850.0)
    elif var == "q2m":
        da = load_q2m(name)
    elif var == "w300":
        import omega_trends as ot
        da = ot.load(name).sel(lev=300.0) * 100.0
    elif var == "chi200":
        import vpot as vp
        da = vp.load_reanalysis(name) * 1e-6
    else:
        raise KeyError(var)
    return october(rd.cut(da, BOX, PAD))


NOTES = {}                                   # {name: [substitutions]}


def load_all(name):
    """{var: October field} for every variable the models need; q2m falls back to q850."""
    out = {}
    for v in needed():
        rd.log(f"  {name}: {v}")
        try:
            out[v] = load_var(name, v)
        except Exception as e:
            rd.log(f"  [WARN] {name}: {v} not read ({type(e).__name__}: {e})")
    if "q2m" not in out and "q850" in out:
        out["q2m"] = out["q850"]
        NOTES.setdefault(name, []).append("q (2 m) -> q (850 hPa): no near-surface humidity")
        rd.log(f"  [WARN] {name}: using q850 in place of q2m")
    return out


def box_series(da, land=True):
    """Area-weighted box mean over the cells with a value in every year that has data (years
    missing entirely are dropped first, so one missing file does not blank the series)."""
    b = rd.cut(da, BOX)
    if land:
        b = b.where(masks.land_mask(b))
    b = b.dropna("year", how="all")
    return stats.regional_series(b) if b.sizes["year"] else b.mean(("lat", "lon"))


class TooFewYears(ValueError):
    pass


def coverage(s):
    """'1980-2025 (46 years)' for the years where a box series has a value."""
    yrs = np.asarray(s.year.values)
    have = yrs[np.isfinite(s.values)]
    if have.size == 0:
        return (f"no values (all NaN over the box; {yrs.size} year steps, "
                f"{yrs.min() if yrs.size else '-'}-{yrs.max() if yrs.size else '-'})")
    return f"{have.min()}-{have.max()} ({have.size} years with values, year type {yrs.dtype})"


def common_years(name, series):
    """The longest gap-free run of years inside config.YEARS that every series has.
    series: {label: box series}."""
    y0, y1 = config.YEARS[name]
    ok = np.arange(y0, y1 + 1)
    for s in series.values():
        have = np.asarray(s.year.values)[np.isfinite(s.values)]
        ok = np.intersect1d(ok, have.astype(int) if have.dtype.kind == "f" else have)
    if ok.size < 10:
        lines = [f"{name}: only {ok.size} years ({y0}-{y1}) that every variable has; "
                 "years with values in the box:"]
        lines += [f"    {k:8s} {coverage(v)}" for k, v in series.items()]
        raise TooFewYears("\n".join(lines))
    runs = np.split(ok, np.where(np.diff(ok) != 1)[0] + 1)
    run = max(runs, key=len)
    if len(run) < len(ok):
        rd.log(f"  [WARN] {name}: gaps in the common years; using {run[0]}-{run[-1]}")
    return run


# ---------------------------------------------------------------- regression
def lag1(res):
    r = res - res.mean(axis=-1, keepdims=True)
    num = (r[..., 1:] * r[..., :-1]).sum(-1)
    den = (r * r).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def ols_trend(x, years):
    """Slope per decade of x (..., n) against years."""
    t = (years - years.mean()) / 10.0
    xa = x - x.mean(axis=-1, keepdims=True)
    return (xa * t).sum(-1) / (t * t).sum()


def fit(y, X, years):
    """Batched OLS. y (m, n), X (m, n, k) predictors (no intercept or time); returns a dict of
    arrays: beta (m, k+1: predictors then time, per decade), se, p, r2, r2_adj, r2_loo,
    n_eff, beta_std (m, k), trend_x (m, k), contrib (m, k), trend_y (m), vif (m, k)."""
    m, n, k = X.shape
    t = (years - years.mean()) / 10.0
    A = np.concatenate([np.ones((m, n, 1)), X, np.broadcast_to(t[None, :, None], (m, n, 1))], 2)
    q = k + 2                                                 # intercept, k, time
    AtA = np.einsum("mni,mnj->mij", A, A)
    Aty = np.einsum("mni,mn->mi", A, y)
    inv = np.linalg.pinv(AtA)
    b = np.einsum("mij,mj->mi", inv, Aty)
    res = y - np.einsum("mni,mi->mn", A, b)
    ssr = (res ** 2).sum(1)
    sst = ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
    r1 = lag1(res)
    n_eff = np.minimum(n * (1 - r1) / (1 + r1), n)
    df = n_eff - q
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = ssr / df
        se = np.sqrt(np.clip(s2[:, None] * np.einsum("mii->mi", inv), 0, None))
        p = 2 * sps.t.sf(np.abs(b / se), df[:, None])
        p = np.where(df[:, None] > 0, p, np.nan)
        r2 = 1 - ssr / sst
        r2_adj = 1 - (1 - r2) * (n - 1) / (n - q)
        h = np.einsum("mni,mij,mnj->mn", A, inv, A)            # leverages
        press = ((res / (1 - h)) ** 2).sum(1)
        r2_loo = 1 - press / sst
    # detrended predictor SD, predictor trends, contributions, trend of y
    tx = ols_trend(np.moveaxis(X, 1, 2), years)                # (m, k)
    Xd = X - (X.mean(1, keepdims=True) + t[None, :, None] * tx[:, None, :])
    sd = Xd.std(1, ddof=1)
    ty = ols_trend(y, years)
    # VIF of each predictor (time among the others)
    vif = np.full((m, k), np.nan)
    Z = A[:, :, 1:]                                            # k predictors + time
    for j in range(k):
        others = np.concatenate([np.ones((m, n, 1)), np.delete(Z, j, axis=2)], 2)
        oo = np.linalg.pinv(np.einsum("mni,mnj->mij", others, others))
        c = np.einsum("mij,mnj,mn->mi", oo, others, Z[:, :, j])
        rj = Z[:, :, j] - np.einsum("mni,mi->mn", others, c)
        zj = Z[:, :, j] - Z[:, :, j].mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            vif[:, j] = (zj ** 2).sum(1) / (rj ** 2).sum(1)
    return {"beta": b[:, 1:], "se": se[:, 1:], "p": p[:, 1:], "r2": r2, "r2_adj": r2_adj,
            "r2_loo": r2_loo, "n_eff": n_eff, "beta_std": b[:, 1:k + 1] * sd, "sd": sd,
            "trend_x": tx, "contrib": b[:, 1:k + 1] * tx, "trend_y": ty, "vif": vif}




# ---------------------------------------------------------------- box regressions
def box_regression(data):
    """data {name: fields}: every model and target; the table and the text summary."""
    rows, corr_txt, checks = [], [], []
    for name, F in data.items():
        S = {v: box_series(F[v], land=(v != "chi200")) for v in F}
        for model, spec in MODELS.items():
            for target in TARGETS:
                preds = spec[target]
                if target not in S or any(p not in S for p in preds):
                    rd.log(f"  [SKIP] {name} {model} {target}: missing "
                           f"{[v for v in [target] + preds if v not in S]}")
                    continue
                try:
                    yrs = common_years(name, {target: S[target], **{p: S[p] for p in preds}})
                except TooFewYears as e:
                    rd.log(f"  [SKIP] {model} {target}: {e}")
                    continue
                y = S[target].sel(year=yrs).values[None]
                Xm = np.stack([S[p].sel(year=yrs).values for p in preds], 1)[None]
                f = fit(y, Xm, yrs.astype(float))
                err = abs(float(f["trend_y"][0] - f["contrib"][0].sum() - f["beta"][0, -1]))
                checks.append(f"{name} {model} {target}: |trend - (contributions + time)| = {err:.1e}")
                for j, v in enumerate(preds + ["time"]):
                    isx = j < len(preds)
                    rows.append({
                        "model": model, "target": target, "dataset": name,
                        "years": f"{yrs[0]}-{yrs[-1]}", "n": len(yrs),
                        "n_eff": float(f["n_eff"][0]), "term": v,
                        "beta": float(f["beta"][0, j]),
                        "beta_units": (f"{PLAIN_UNIT[target]} per {PLAIN_UNIT[v]}" if isx
                                       else f"{PLAIN_UNIT[target]} per decade"),
                        "se": float(f["se"][0, j]), "p": float(f["p"][0, j]),
                        "beta_std_per_sd": float(f["beta_std"][0, j]) if isx else np.nan,
                        "vif": float(f["vif"][0, j]) if isx else np.nan,
                        "predictor_trend_per_decade": float(f["trend_x"][0, j]) if isx else np.nan,
                        "contribution_per_decade": (float(f["contrib"][0, j]) if isx
                                                    else float(f["beta"][0, j])),
                        "observed_trend_per_decade": float(f["trend_y"][0]),
                        "r2": float(f["r2"][0]), "r2_adj": float(f["r2_adj"][0]),
                        "r2_loo": float(f["r2_loo"][0]),
                        "note": "; ".join(NOTES.get(name, []))})
        xs = [v for v in ("sw", "cf", "q2m", "q850", "w300", "chi200", "t2m") if v in S]
        try:
            yrs = common_years(name, {v: S[v] for v in xs})
            det = pd.DataFrame({v: spsig.detrend(S[v].sel(year=yrs).values) for v in xs})
            corr_txt += ["", f"{name}: correlations of the detrended variables ({yrs[0]}-{yrs[-1]})",
                         det.corr().round(2).to_string()]
        except TooFewYears:
            pass
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "regression_box.csv", index=False, float_format="%.5g")
    write_text(df, corr_txt, checks)
    return df


def write_text(df, corr_txt, checks):
    L = ["October regressions, Southern Africa (10-40E, 35-10S) land means",
         "Y = a + sum beta_i X_i + beta_time t;  std: per SD of the detrended predictor;",
         "contribution: beta_i x trend(X_i) per decade; time: the trend not explained;",
         f"* p < {P_SIG} (residual lag-1 n_eff); VIF > 5-10: the predictor's own beta is poorly "
         "determined"]
    for name, notes in NOTES.items():
        L.append(f"NOTE {name}: " + "; ".join(notes))
    d0 = df[df.model == "full"]
    for target in TARGETS:
        u = PLAIN_UNIT[target]
        for name in NAMES:
            d = d0[(d0.target == target) & (d0.dataset == name)]
            if d.empty:
                continue
            r = d.iloc[0]
            L += ["", f"{TITLE[target]} ({u}), {name}, FULL ({r.years}, n = {r.n}, n_eff = "
                  f"{r.n_eff:.0f}): R2 = {r.r2:.2f}, adj. R2 = {r.r2_adj:.2f}, LOO R2 = "
                  f"{r.r2_loo:.2f}; observed trend {r.observed_trend_per_decade:+.3f} {u} per decade",
                  f"  {'term':<22}{'beta':>10}{'std':>8}{'p':>8}{'VIF':>6}{'trend(X)':>10}"
                  f"{'contrib':>9}"]
            for q in d.itertuples():
                std = f"{q.beta_std_per_sd:+8.3f}" if np.isfinite(q.beta_std_per_sd) else " " * 8
                vif = f"{q.vif:6.1f}" if np.isfinite(q.vif) else " " * 6
                tx = (f"{q.predictor_trend_per_decade:+10.3g}"
                      if np.isfinite(q.predictor_trend_per_decade) else " " * 10)
                L.append(f"  {LABEL[q.term]:<22}{q.beta:+10.3g}{std}{q.p:8.3f}"
                         f"{'*' if q.p < P_SIG else ' '}{vif[1:]}{tx}"
                         f"{q.contribution_per_decade:+9.3f}")
    L += ["", "MODEL COMPARISON (trend left unexplained = beta_time; per decade)",
          f"  {'target':<7}{'dataset':<9}{'observed':>10}{'circ.: time':>13}{'R2/LOO':>11}"
          f"{'full: time':>12}{'R2/LOO':>11}"]
    for target in TARGETS:
        for name in NAMES:
            g = df[(df.target == target) & (df.dataset == name) & (df.term == "time")]
            if g.empty:
                continue
            obs = g.observed_trend_per_decade.iloc[0]
            cells = []
            for model in ("circulation", "full"):
                h = g[g.model == model]
                cells.append(f"{h.beta.iloc[0]:+13.3f}{'*' if h.p.iloc[0] < P_SIG else ' '}"
                             f"{h.r2.iloc[0]:5.2f}/{h.r2_loo.iloc[0]:4.2f}" if not h.empty else " " * 24)
            L.append(f"  {target:<7}{name:<9}{obs:+10.3f}" + "".join(cells))
    L += corr_txt + ["", "Check (should be ~0):"] + ["  " + c for c in checks]
    txt = "\n".join(L)
    (OUT / "regression_box.txt").write_text(txt + "\n")
    print("\n" + txt + "\n", flush=True)


# ---------------------------------------------------------------- maps
def map_regression(name, target, F):
    """FULL model cell by cell on the target's grid (land, inside the box)."""
    preds = FULL[target]
    y = rd.cut(F[target], BOX)
    y = y.where(masks.land_mask(y))
    xs = {}
    for v in preds:
        if v == "chi200" and not CHI_LOCAL:
            xs[v] = box_series(F[v], land=False).broadcast_like(y)
        else:
            xs[v] = F[v].interp(lat=y.lat, lon=y.lon)
    yrs = common_years(name, {target: box_series(F[target]),
                              **{v: box_series(F[v], land=(v != "chi200")) for v in preds}})
    Y = y.sel(year=yrs).transpose("lat", "lon", "year")
    XX = np.stack([xs[v].sel(year=yrs).transpose("lat", "lon", "year").values for v in preds], -1)
    nlat, nlon = Y.shape[:2]
    yy = Y.values.reshape(-1, len(yrs))
    xx = XX.reshape(-1, len(yrs), len(preds))
    ok = np.isfinite(yy).all(1) & np.isfinite(xx).all((1, 2))
    f = fit(yy[ok], xx[ok], yrs.astype(float))
    ty = stats.ols_stats(Y.transpose("year", "lat", "lon"))

    def grid_of(a):
        out = np.full((nlat * nlon,) + a.shape[1:], np.nan)
        out[ok] = a
        return out.reshape((nlat, nlon) + a.shape[1:])
    terms = preds + ["time"]
    pad1 = np.full((nlat, nlon, 1), np.nan)
    ds = xr.Dataset({
        "beta": (("lat", "lon", "term"), grid_of(f["beta"])),
        "p": (("lat", "lon", "term"), grid_of(f["p"])),
        "beta_std": (("lat", "lon", "term"), np.concatenate([grid_of(f["beta_std"]), pad1], 2)),
        "contrib": (("lat", "lon", "term"),
                    np.concatenate([grid_of(f["contrib"]), grid_of(f["beta"][:, -1:])], 2)),
        "r2": (("lat", "lon"), grid_of(f["r2"])),
        "r2_loo": (("lat", "lon"), grid_of(f["r2_loo"])),
        "trend": ty.trend, "trend_p": ty.p},
        coords={"lat": y.lat, "lon": y.lon, "term": terms})
    sig = np.zeros(ds.p.shape, bool)
    for j in range(len(terms)):
        sig[..., j] = stats.fdr(ds.p.isel(term=j)).values
    ds["sig"] = (("lat", "lon", "term"), sig)
    ds["trend_sig"] = stats.fdr(ds.trend_p)
    ds.attrs = {"dataset": name, "target": target, "years": f"{yrs[0]}-{yrs[-1]}",
                "chi200": "local" if CHI_LOCAL else "box index",
                "note": "; ".join(NOTES.get(name, []))}
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(OUT_DATA / f"maps_{target}_{name.replace('-', '')}.nc")
    rd.log(f"  {name} {target}: median R2 {float(np.nanmedian(f['r2'])):.2f}, LOO "
           f"{float(np.nanmedian(f['r2_loo'])):.2f}")


def compute_maps(data):
    for name, F in data.items():
        for target in TARGETS:
            if target not in F or any(v not in F for v in FULL[target]):
                continue
            try:
                map_regression(name, target, F)
            except TooFewYears as e:
                rd.log(f"  [SKIP] maps: {e}")


def read_maps(target):
    out = {}
    for n in NAMES:
        f = OUT_DATA / f"maps_{target}_{n.replace('-', '')}.nc"
        if f.exists():
            out[n] = xr.load_dataset(f)
    return out


# ---------------------------------------------------------------- plots
def seq_norm(lo, hi, n=10, cmap="viridis"):
    from matplotlib.colors import BoundaryNorm
    import matplotlib.pyplot as plt
    return BoundaryNorm(np.linspace(lo, hi, n + 1), plt.get_cmap(cmap).N, extend="both")


def map_grid(res, target, kind):
    """kind 'sensitivity': standardised betas, beta_time, R2; 'attribution': observed trend,
    contributions, time term (FULL model)."""
    import cartopy.crs as ccrs
    fs, W = config.FS, config.WIDTH["full"]
    r = config.REGIONS[BOX]
    preds = list(next(iter(res.values())).term.values[:-1])
    cols = (preds + ["time", "r2"]) if kind == "sensitivity" else (["obs"] + preds + ["time"])
    nc = len(cols)
    left, right, gap, vgap = 0.85, 0.05, 0.05, 0.1
    pw = (W - left - right - (nc - 1) * gap) / nc
    ph = pw * (r["lat"][1] - r["lat"][0]) / (r["lon"][1] - r["lon"][0])
    top = 0.85
    H = top + 3 * (ph + vgap) + 0.85
    fig, at = ps.figure("full", H)
    u, ud = UNIT[target], per_decade(target)
    if kind == "sensitivity":
        nstd = ps.sym_norm([d.beta_std.sel(term=preds).values for d in res.values()])
        ntime = ps.sym_norm([d.beta.sel(term="time").values for d in res.values()])
        nr2 = seq_norm(0, 1)
    else:
        nall = ps.sym_norm([d.contrib.values for d in res.values()] +
                           [d.trend.values for d in res.values()])
    names = [n for n in NAMES if n in res]
    for i, name in enumerate(names):
        d = res[name]
        for c, col in enumerate(cols):
            ax = at(left + c * (pw + gap), top + i * (ph + vgap), pw, ph, projection=ccrs.PlateCarree())
            kw = dict(left=(c == 0), bottom=(i == len(names) - 1), **TICKS)
            if kind == "sensitivity":
                if col == "r2":
                    ps.map_panel(ax, d.r2, nr2, "viridis", None, BOX, **kw)
                elif col == "time":
                    ps.map_panel(ax, d.beta.sel(term="time"), ntime, "RdBu_r",
                                 d.sig.sel(term="time").values, BOX, **kw)
                else:
                    ps.map_panel(ax, d.beta_std.sel(term=col), nstd, "RdBu_r",
                                 d.sig.sel(term=col).values, BOX, **kw)
            else:
                if col == "obs":
                    ps.map_panel(ax, d.trend, nall, "RdBu_r", d.trend_sig.values, BOX, **kw)
                elif col == "time":
                    ps.map_panel(ax, d.contrib.sel(term="time"), nall, "RdBu_r",
                                 d.sig.sel(term="time").values, BOX, **kw)
                else:
                    ps.map_panel(ax, d.contrib.sel(term=col), nall, "RdBu_r", None, BOX, **kw)
            ax.tick_params(labelsize=fs["tick"] - 1)
            ps.letter(ax, i * nc + c)
            if i == 0:
                head = {"r2": "R$^2$", "obs": "Observed trend",
                        "time": "Time (residual)"}.get(col, LABEL.get(col, col))
                ax.set_title(head.replace(" (", "\n("), fontsize=fs["small"], fontweight="bold", pad=3)
            if c == 0:
                lab = f"{ps.label(name)}\n{d.attrs['years']}" + ("*" if d.attrs.get("note") else "")
                ax.text(-0.62, 0.5, lab, transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=fs["small"], fontweight="bold", color=ps.colour(name))
    cb = top + 3 * (ph + vgap) + 0.12
    span = lambda c0, c1: (left + c0 * (pw + gap), (c1 - c0) * (pw + gap) + pw)
    if kind == "sensitivity":
        x, w = span(0, len(preds) - 1)
        ps.colourbar(fig, at(x + 0.1 * w, cb, 0.8 * w, 0.08), nstd, "RdBu_r",
                     f"Standardised β ({u} per SD); dots: FDR", nticks=5)
        x, w = span(len(preds), len(preds))
        c_ = ps.colourbar(fig, at(x + 0.08 * w, cb, 0.84 * w, 0.08), ntime, "RdBu_r",
                          "Time: " + ud, nticks=3)
        lim = float(ntime.boundaries[-1])                    # ends and 0 only: narrow bar
        c_.set_ticks([-lim, 0, lim])
        c_.set_ticklabels([f"{-lim:g}", "0", f"{lim:g}"])
        x, w = span(len(preds) + 1, len(preds) + 1)
        ps.colourbar(fig, at(x + 0.15 * w, cb, 0.7 * w, 0.08), nr2, "viridis", "R$^2$", nticks=3)
        title = f"October {TITLE[target].lower() if target != 'sw' else 'surface SW↓'}: regression sensitivities, land"
    else:
        x, w = span(0, nc - 1)
        ps.colourbar(fig, at(x + 0.2 * w, cb, 0.6 * w, 0.08), nall, "RdBu_r",
                     f"Trend and β × trend(X) ({ud}); dots: FDR (observed trend, time)", nticks=5)
        title = f"October {TITLE[target].lower() if target != 'sw' else 'surface SW↓'}: trend attribution, land"
    notes = sorted({res[n].attrs.get("note", "") for n in names} - {""})
    if notes:
        ps.text(fig, W / 2, H - 0.12, "* " + "; ".join(notes), ha="center", fontsize=fs["small"] - 1,
                color="0.3")
    ps.text(fig, W / 2, top - 0.7, title, ha="center", fontsize=fs["title"], fontweight="bold")
    ps.save(fig, OUT / f"regression_{kind}_{target}.png")


def plot_box(df, targets, stem):
    """Rows: targets; left: standardised betas (95% CI); right: trend attribution (FULL)."""
    from matplotlib.lines import Line2D
    fs, W = config.FS, config.WIDTH["full"]
    df = df[df.model == "full"]
    targets = [t for t in targets if t in df.target.unique()]
    if not targets:
        return
    left, mid, right = 1.3, 0.2, 1.3          # row labels: left of the betas, right of the bars
    pw = (W - left - mid - right) / 2
    h, vgap, top = 1.55, 0.6, 0.55
    H = top + len(targets) * (h + vgap) + 0.3
    fig, at = ps.figure("full", H)
    names = [n for n in NAMES if n in df.dataset.unique()]
    off = np.linspace(-0.25, 0.25, len(names))
    for r, target in enumerate(targets):
        d = df[df.target == target]
        preds = FULL[target]
        u, ud = UNIT[target], per_decade(target)
        y0 = top + r * (h + vgap)
        ax = at(left, y0, pw, h)
        for k, name in enumerate(names):
            q = d[d.dataset == name].set_index("term")
            if q.empty:
                continue
            for j, v in enumerate(preds):
                row = q.loc[v]
                b = row.beta_std_per_sd
                ci = 1.96 * row.se * (b / row.beta if row.beta else np.nan)
                y = j + off[k]
                ax.errorbar(b, y, xerr=abs(ci), fmt="none", ecolor=ps.colour(name), elinewidth=0.9,
                            capsize=1.5, zorder=3)
                ax.scatter(b, y, s=16, zorder=4, color=ps.colour(name) if row.p < P_SIG else "white",
                           edgecolor=ps.colour(name), lw=0.9)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(range(len(preds)))
        ax.set_yticklabels([LABEL[v] for v in preds], fontsize=fs["tick"])
        ax.set_ylim(len(preds) - 0.5, -1.2)                   # top: room for the letter
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        ax.tick_params(labelsize=fs["tick"], length=2)
        ax.set_title(f"{TITLE[target]}: sensitivity", fontsize=fs["small"], fontweight="bold", pad=3)
        ax.set_xlabel(f"Standardised β ({u} per SD, 95% CI)", fontsize=fs["label"] - 1, labelpad=1)
        ps.letter(ax, 2 * r)
        terms_c = ["obs"] + preds + ["time"]
        ax = at(left + pw + mid, y0, pw, h)
        for k, name in enumerate(names):
            q = d[d.dataset == name].set_index("term")
            if q.empty:
                continue
            obs = q.observed_trend_per_decade.iloc[0]
            for j, v in enumerate(terms_c):
                y = j + off[k]
                if v == "obs":
                    ax.scatter(obs, y, marker="D", s=18, color=ps.colour(name), edgecolor="black",
                               lw=0.4, zorder=4)
                else:
                    ax.barh(y, q.loc[v].contribution_per_decade, height=0.22, color=ps.colour(name),
                            edgecolor="none", zorder=3, hatch="////" if v == "time" else None)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(range(len(terms_c)))
        ax.set_yticklabels(["Observed trend"] + [LABEL[v] for v in preds] + ["Time (residual)"],
                           fontsize=fs["tick"])
        ax.tick_params(labelleft=False, labelright=True, left=False, right=True,
                       labelsize=fs["tick"], length=2)
        ax.set_ylim(len(terms_c) - 0.5, -1.2)
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        ax.set_title(f"{TITLE[target]}: trend attribution", fontsize=fs["small"], fontweight="bold",
                     pad=3)
        ax.set_xlabel(f"β × trend(X) ({ud})", fontsize=fs["label"] - 1, labelpad=1)
        ps.letter(ax, 2 * r + 1)
    hd = [Line2D([], [], color=ps.colour(n), marker="o", ls="none", markersize=4,
                 label=ps.label(n)) for n in names]
    hd += [Line2D([], [], color="0.4", marker="o", markerfacecolor="white", ls="none",
                  markersize=4, label=f"p ≥ {P_SIG}"),
           Line2D([], [], color="0.4", marker="D", ls="none", markersize=4,
                  markeredgecolor="black", label="Observed trend")]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.08 / H), ncol=5,
               frameon=False, fontsize=fs["small"], handletextpad=0.3, columnspacing=1.0)
    ps.save(fig, OUT / f"regression_box_{stem}.png")


def plot_models(df):
    """Per target: observed trend and the trend unexplained (beta_time) by each model."""
    from matplotlib.patches import Patch
    fs, W = config.FS, config.WIDTH["full"]
    targets = [t for t in TARGETS if t in df.target.unique()]
    names = [n for n in NAMES if n in df.dataset.unique()]
    cols = 2
    rows = int(np.ceil(len(targets) / cols))
    left, gap, right, top, h, vgap = 0.6, 0.55, 0.1, 0.55, 1.5, 0.75
    pw = (W - left - right - (cols - 1) * gap) / cols
    H = top + rows * (h + vgap) + 0.15
    fig, at = ps.figure("full", H)
    kinds = [("obs", "Observed trend", 1.0, None), ("circulation", "Unexplained: circulation model", 0.55, "////"),
             ("full", "Unexplained: full model", 0.3, None)]
    w = 0.26
    for i, target in enumerate(targets):
        rr, cc = divmod(i, cols)
        ax = at(left + cc * (pw + gap), top + rr * (h + vgap), pw, h)
        g = df[(df.target == target) & (df.term == "time")]
        for k, name in enumerate(names):
            gg = g[g.dataset == name]
            if gg.empty:
                continue
            for j, (kind, _, alpha, hatch) in enumerate(kinds):
                if kind == "obs":
                    v, lab = gg.observed_trend_per_decade.iloc[0], ""
                else:
                    h_ = gg[gg.model == kind]
                    if h_.empty:
                        continue
                    v = h_.beta.iloc[0]
                    lab = f"{h_.r2.iloc[0]:.2f}\n({h_.r2_loo.iloc[0]:.2f})"
                x = k + (j - 1) * w
                ax.bar(x, v, width=w * 0.95, color=ps.colour(name), alpha=alpha, hatch=hatch,
                       edgecolor="0.2" if hatch else "none", lw=0, zorder=3)
                if lab:
                    ax.text(x, v, lab, ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=fs["small"] - 3, color="0.25", zorder=4)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([ps.label(n) for n in names], fontsize=fs["tick"])
        ax.set_ylabel(per_decade(target), fontsize=fs["label"] - 1)
        ax.tick_params(labelsize=fs["tick"], length=2)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
        ax.margins(y=0.25)
        ax.set_title(TITLE[target], fontsize=fs["small"], fontweight="bold", pad=3)
        ps.letter(ax, i)
    hd = [Patch(facecolor="0.35", alpha=a, hatch=hh, edgecolor="0.2" if hh else "none", label=l)
          for _, l, a, hh in kinds]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.05 / H), ncol=3,
               frameon=False, fontsize=fs["small"], columnspacing=1.0)
    ps.text(fig, W / 2, H - 0.12, "Numbers: R$^2$ (leave-one-out R$^2$) of each model", ha="center",
            fontsize=fs["small"] - 1, color="0.3")
    ps.save(fig, OUT / "regression_models_box.png")


def plot_maps():
    for target in TARGETS:
        res = read_maps(target)
        if res:
            map_grid(res, target, "sensitivity")
            map_grid(res, target, "attribution")


def plot_all_box(df):
    plot_box(df, ["t2m", "t850", "t300"], "temperature")
    plot_box(df, ["sw"], "sw")
    plot_models(df)


def main(what):
    ps.setup()
    if what in ("all", "box", "maps", "check"):
        data = {}
        for name in NAMES:                    # each dataset read once for box and maps
            rd.log(f"--- {name} ---")
            data[name] = load_all(name)
        if what == "check":
            for name, F in data.items():
                for k, v in F.items():
                    print(f"  {name:8s} {k:8s} box: {coverage(box_series(v, land=(k != 'chi200')))}"
                          f"; dims {dict(v.sizes)}", flush=True)
            return
        if what in ("all", "box"):
            plot_all_box(box_regression(data))
        if what in ("all", "maps"):
            compute_maps(data)
            plot_maps()
    if what == "plot":
        plot_all_box(pd.read_csv(OUT / "regression_box.csv"))
        plot_maps()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")