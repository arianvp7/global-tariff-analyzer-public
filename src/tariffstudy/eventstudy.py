"""Event study: abnormal and cumulative abnormal returns under three normal-return models.

For each event and industry (the default model, "market"):

1. Estimation window (default trading days -250 to -30 before day 0): fit the
   market model  R_it = alpha + beta * R_mt + e_t  by ordinary least squares.
2. Event window (default days 0 to +1): abnormal return
   AR_t = R_it - (alpha + beta * R_mt), and CAR = sum of AR_t.
3. Variance of CAR includes the estimation error of alpha and beta
   (Campbell, Lo and MacKinlay 1997, ch. 4):
       Var(CAR) = sigma^2 * (L + 1' X* (X'X)^-1 X*' 1)
   where X is the estimation-window design matrix [1, R_m], X* the same for
   the event window, L the event-window length and sigma^2 = SSR / (T - 2).

The `model` argument of `run` picks the normal return the AR is measured
against (MODELS):

* market           R = alpha + beta * Rm + e, as above (the headline model).
* market_adjusted  AR = R - Rm: alpha 0 and beta 1 are imposed, nothing is
                   estimated, so Var(CAR) = L * sigma^2 with
                   sigma^2 = sum(AR^2) / T over the estimation window (the
                   restricted model has no parameters to subtract from T).
* ff3              Fama-French three-factor model on excess returns,
                   R - RF = alpha + b * (Rm - RF) + s * SMB + h * HML + e,
                   so AR = R - RF - (alpha + b (Rm-RF) + s SMB + h HML) and
                   sigma^2 = SSR / (T - 4). Mkt-RF, SMB, HML and RF come from
                   the same French factor file as the market return.

All three use one formula, Var(CAR) = sigma^2 * (L + 1' X* (X'X)^-1 X*' 1),
with k = 2, 0 or 4 columns in X (no parameter-error term when k = 0).

Every CAR is an estimate, not reported data: it depends on the model and on
the windows chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z95 = 1.959963984540054  # two-sided 95% normal critical value


@dataclass(frozen=True)
class Windows:
    est_start: int = -250
    est_end: int = -30
    event_start: int = 0
    event_end: int = 1
    min_est_obs: int = 200

    def __post_init__(self):
        if not self.est_start < self.est_end < self.event_start <= self.event_end:
            raise ValueError("estimation window must end before the event window starts")

    @property
    def label(self) -> str:
        return f"[{self.event_start:+d},{self.event_end:+d}]"


MODELS = ("market", "market_adjusted", "ff3")
MODEL_LABELS = {"market": "market model", "market_adjusted": "market-adjusted",
                "ff3": "Fama-French three-factor"}
# panel columns the ff3 model needs, from the French factor file (add_factors)
FACTOR_COLUMNS = {"RF": "rf", "Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml"}


@dataclass(frozen=True)
class MarketModel:
    alpha: float
    beta: float
    sigma2: float
    n: int
    xtx_inv: np.ndarray


def fit_market_model(r: np.ndarray, m: np.ndarray) -> MarketModel:
    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    if r.shape != m.shape or r.ndim != 1:
        raise ValueError("returns and market must be 1-D arrays of equal length")
    n = len(r)
    if n < 3:
        raise ValueError("need at least 3 observations")
    x = np.column_stack([np.ones(n), m])
    xtx_inv = np.linalg.inv(x.T @ x)
    alpha, beta = xtx_inv @ x.T @ r
    resid = r - (alpha + beta * m)
    sigma2 = float(resid @ resid) / (n - 2)
    return MarketModel(float(alpha), float(beta), sigma2, n, xtx_inv)


def abnormal(model: MarketModel, r: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(AR per day, CAR, variance of CAR) for the event-window returns."""
    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    ar = r - (model.alpha + model.beta * m)
    xs = np.column_stack([np.ones(len(m)), m])
    ones = np.ones(len(m))
    var_car = model.sigma2 * (len(m) + ones @ xs @ model.xtx_inv @ xs.T @ ones)
    return ar, float(ar.sum()), float(var_car)


@dataclass(frozen=True)
class LinearModel:
    """OLS fit of y on the k columns of X (k may be 0: nothing estimated, AR = y)."""
    coef: np.ndarray      # k coefficients, intercept first when X has one
    sigma2: float         # SSR / (n - k)
    n: int
    xtx_inv: np.ndarray   # k x k


def fit_linear(y: np.ndarray, x: np.ndarray) -> LinearModel:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    n, k = x.shape
    if y.ndim != 1 or n - k < 1:
        raise ValueError(f"need a 1-D y and more observations than the {k} parameters")
    if k == 0:
        return LinearModel(np.zeros(0), float(y @ y) / n, n, np.zeros((0, 0)))
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ y
    resid = y - x @ coef
    return LinearModel(coef, float(resid @ resid) / (n - k), n, xtx_inv)


def abnormal_linear(model: LinearModel, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(AR per day, CAR, variance of CAR) for event-window y and X under a fitted LinearModel."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    ar = y - x @ model.coef
    ones = np.ones(len(y))
    extra = float(ones @ x @ model.xtx_inv @ x.T @ ones) if x.shape[1] else 0.0
    return ar, float(ar.sum()), float(model.sigma2 * (len(y) + extra))


def add_factors(panel: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """The panel with rf, mkt_rf, smb and hml joined on date from the French factor frame (needed by ff3)."""
    fac = factors[list(FACTOR_COLUMNS)].rename(columns=FACTOR_COLUMNS).rename_axis("date").reset_index()
    fac["date"] = pd.to_datetime(fac["date"])
    out = panel.drop(columns=[c for c in FACTOR_COLUMNS.values() if c in panel.columns])
    out = out.assign(date=pd.to_datetime(out["date"])).merge(fac, on="date", how="left")
    if out[list(FACTOR_COLUMNS.values())].isna().any().any():
        raise ValueError("the factor file is missing days of the panel")
    return out


def design(g: pd.DataFrame, model: str = "market") -> tuple[np.ndarray, np.ndarray]:
    """(y, X) of one industry's rows for `model`; AR = y - X @ coef."""
    if model == "market":
        return g.ret.to_numpy(), np.column_stack([np.ones(len(g)), g.mkt.to_numpy()])
    if model == "market_adjusted":
        return (g.ret - g.mkt).to_numpy(), np.zeros((len(g), 0))
    if model == "ff3":
        missing = [c for c in FACTOR_COLUMNS.values() if c not in g.columns]
        if missing:
            raise ValueError(f"the ff3 model needs panel columns {missing}: use eventstudy.add_factors")
        return ((g.ret - g.rf).to_numpy(),
                np.column_stack([np.ones(len(g)), g.mkt_rf.to_numpy(), g.smb.to_numpy(), g.hml.to_numpy()]))
    raise ValueError(f"unknown model {model!r}; choose one of {MODELS}")


def fitted_pairs(panel: pd.DataFrame, windows: Windows = Windows(), model: str = "market"):
    """Yield (event_id, industry, est rows, window rows, fitted LinearModel) for every usable pair.

    Pairs with fewer than windows.min_est_obs estimation days, or a missing
    event-window day, are skipped; every module that fits models uses this.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose one of {MODELS}")
    n_win = windows.event_end - windows.event_start + 1
    for (event_id, industry), g in panel.groupby(["event_id", "industry"], sort=True):
        est = g[(g.rel_day >= windows.est_start) & (g.rel_day <= windows.est_end)]
        win = g[(g.rel_day >= windows.event_start) & (g.rel_day <= windows.event_end)]
        if len(est) < windows.min_est_obs or len(win) != n_win:
            continue
        yield event_id, industry, est, win, fit_linear(*design(est, model))


def run(panel: pd.DataFrame, windows: Windows = Windows(), model: str = "market") -> pd.DataFrame:
    """One row per (event, industry) with alpha, beta, CAR, standard error and 95% CI.

    `panel` has columns event_id, industry, rel_day, ret, mkt (see
    warehouse.event_panel), and for model="ff3" also rf, mkt_rf, smb and hml
    (add_factors). Pairs with fewer than windows.min_est_obs estimation days,
    or a missing event-window day, are skipped. beta is the market loading
    (on Rm - RF for ff3; 1 imposed for market_adjusted, where alpha is 0);
    ff3 rows add beta_smb and beta_hml.
    """
    rows = []
    for event_id, industry, est, win, fit in fitted_pairs(panel, windows, model):
        ar, car, var = abnormal_linear(fit, *design(win, model))
        se = float(np.sqrt(var))
        alpha, beta = (0.0, 1.0) if model == "market_adjusted" else (float(fit.coef[0]), float(fit.coef[1]))
        row = {
            "event_id": event_id,
            "industry": industry,
            "window": windows.label,
            "alpha": alpha,
            "beta": beta,
        }
        if model == "ff3":
            row["beta_smb"] = float(fit.coef[2])
            row["beta_hml"] = float(fit.coef[3])
        row.update({
            "sigma": float(np.sqrt(fit.sigma2)),
            "n_est": fit.n,
            "car": car,
            "se": se,
            "t": car / se,
            "ci_low": car - Z95 * se,
            "ci_high": car + Z95 * se,
            "raw_return": float(np.prod(1 + win.ret.to_numpy()) - 1),
            "market_return": float(np.prod(1 + win.mkt.to_numpy()) - 1),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def abnormal_returns(panel: pd.DataFrame, windows: Windows = Windows(), model: str = "market") -> pd.DataFrame:
    """Daily abnormal returns over the estimation and the event window: event_id, industry, rel_day, ar, part.

    part is "est" (in-sample residuals of the fitted model) or "event"
    (out-of-sample ARs, the ones `run` sums into the CAR). Same pairs as `run`.
    Used by the rank and sign tests (nonparametric.py) and pooled.residuals.
    """
    ev, ind, day, ars, part = [], [], [], [], []
    for event_id, industry, est, win, fit in fitted_pairs(panel, windows, model):
        for name, rows in (("est", est), ("event", win)):
            y, x = design(rows, model)
            n = len(rows)
            ev.append([event_id] * n)
            ind.append([industry] * n)
            day.append(rows.rel_day.to_numpy())
            ars.append(y - x @ fit.coef)
            part.append([name] * n)
    if not ars:
        return pd.DataFrame(columns=["event_id", "industry", "rel_day", "ar", "part"])
    return pd.DataFrame({"event_id": np.concatenate(ev), "industry": np.concatenate(ind),
                         "rel_day": np.concatenate(day), "ar": np.concatenate(ars), "part": np.concatenate(part)})


PATH_DAYS = (-5, 5)


def car_paths(panel: pd.DataFrame, windows: Windows = Windows(),
              days: tuple[int, int] = PATH_DAYS) -> pd.DataFrame:
    """Daily abnormal returns and a CAR path per (event, industry) over `days`.

    The model is the same market model as `run`, fitted on the estimation
    window. The path is anchored at zero at the close of day -1:

        car_path(t) =  AR_0 + ... + AR_t          for t >= 0
        car_path(t) = -(AR_{t+1} + ... + AR_{-1})  for t < 0

    so car_path(+1) equals the [0,+1] CAR, and the days before 0 show the
    run-up into the announcement. `days` must lie after the estimation window.
    Pairs missing any day in `days` are skipped.
    """
    first, last = days
    if not windows.est_end < first <= 0 <= last:
        raise ValueError("path days must start after the estimation window and include day 0")
    span = np.arange(first, last + 1)
    parts = []
    for (event_id, industry), g in panel.groupby(["event_id", "industry"], sort=True):
        est = g[(g.rel_day >= windows.est_start) & (g.rel_day <= windows.est_end)]
        win = g[(g.rel_day >= first) & (g.rel_day <= last)].sort_values("rel_day")
        if len(est) < windows.min_est_obs or len(win) != len(span):
            continue
        model = fit_market_model(est.ret.to_numpy(), est.mkt.to_numpy())
        ar = win.ret.to_numpy() - (model.alpha + model.beta * win.mkt.to_numpy())
        pre = span < 0
        path = np.empty(len(span))
        path[~pre] = np.cumsum(ar[~pre])
        if pre.any():
            # tail[i] = AR_t + ... + AR_{-1} for the i-th pre-event day t
            tail = np.cumsum(ar[pre][::-1])[::-1]
            path[pre] = -np.append(tail[1:], 0.0)
        parts.append(pd.DataFrame({"event_id": event_id, "industry": industry,
                                   "rel_day": span, "ar": ar, "car_path": path}))
    return pd.concat(parts, ignore_index=True)
