"""SYNTHETIC data generator for tests and the benchmark only.

Nothing produced here is real or appears in the report. It simulates an event
panel from a known market model so we can check that the event study finds a
shock we inject and does not flag one where there is none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .eventstudy import Windows


def panel(n_industries: int = 10, shock: float = 0.0, shocked: tuple[str, ...] = ("I00",),
          windows: Windows = Windows(), sigma: float = 0.01, seed: int = 0,
          event_id: str = "SYN") -> pd.DataFrame:
    """Simulated panel: R = 0.0002 + beta*R_m + e, e ~ N(0, sigma^2).

    `shock` is added to the return of each industry in `shocked` on day 0.
    """
    rng = np.random.default_rng(seed)
    rel = np.arange(windows.est_start, windows.event_end + 1)
    mkt = rng.normal(0.0004, 0.01, len(rel))
    frames = []
    for k in range(n_industries):
        name = f"I{k:02d}"
        beta = 0.6 + 0.8 * k / max(n_industries - 1, 1)
        ret = 0.0002 + beta * mkt + rng.normal(0, sigma, len(rel))
        if name in shocked:
            ret = ret + np.where(rel == 0, shock, 0.0)
        frames.append(pd.DataFrame({"event_id": event_id, "industry": name, "rel_day": rel,
                                    "ret": ret, "mkt": mkt}))
    return pd.concat(frames, ignore_index=True)


def exposure_panel(n_industries: int = 30, slope: float = 0.0, seed: int = 0,
                   event_id: str = "SYN", last_day: int = 5, sigma: float = 0.01,
                   windows: Windows = Windows()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SYNTHETIC panel whose day-0 shock grows with a made-up exposure score.

    Industry k gets exposure k / (n_industries - 1), evenly spread over [0, 1],
    and a day-0 shock of slope * exposure. Returns (panel, scores) where
    scores has event_id, industry and `exposure`. The panel runs to `last_day`
    so CAR paths after day +1 can be computed.
    """
    rng = np.random.default_rng(seed)
    rel = np.arange(windows.est_start, last_day + 1)
    mkt = rng.normal(0.0004, 0.01, len(rel))
    frames, rows = [], []
    for k in range(n_industries):
        name = f"I{k:02d}"
        expo = k / (n_industries - 1)
        beta = 0.6 + 0.8 * rng.random()
        ret = 0.0002 + beta * mkt + rng.normal(0, sigma, len(rel))
        ret = ret + np.where(rel == 0, slope * expo, 0.0)
        frames.append(pd.DataFrame({"event_id": event_id, "industry": name, "rel_day": rel,
                                    "ret": ret, "mkt": mkt}))
        rows.append({"event_id": event_id, "industry": name, "exposure": expo})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(rows)


def correlated_panel(n_industries: int = 49, rho: float = 0.0, sigma: float = 0.01,
                     event_sd: float = 1.0, shock: float = 0.0, seed: int = 0,
                     event_id: str = "SYN", windows: Windows = Windows(),
                     df: float | None = None) -> pd.DataFrame:
    """SYNTHETIC panel whose industry residuals are correlated with each other.

    Each day's residual is e_it = sigma * (sqrt(rho) * f_t + sqrt(1 - rho) * u_it)
    with f_t and u_it independent standard normals, so every pair of
    industries has correlation rho and each has standard deviation sigma.
    f_t is a common shock the market factor does not capture (sector or
    macro news). On event-window days the residuals are multiplied by
    `event_sd` (event-induced volatility), and `shock` is added to every
    industry on day 0. Returns the same long format as `panel`.

    With `df` set, f_t and u_it are Student t draws with df degrees of
    freedom rescaled to variance 1 (multiplied by sqrt((df - 2) / df)), so
    the residual sd is still sigma but the tails are fat, like daily returns.
    """
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1)")
    if df is not None and df <= 2:
        raise ValueError("df must be above 2 for a finite variance")
    rng = np.random.default_rng(seed)
    rel = np.arange(windows.est_start, windows.event_end + 1)
    mkt = rng.normal(0.0004, 0.01, len(rel))
    if df is None:
        common = rng.normal(0, 1, len(rel))
        own = rng.normal(0, 1, (len(rel), n_industries))
    else:
        scale = np.sqrt((df - 2) / df)
        common = rng.standard_t(df, len(rel)) * scale
        own = rng.standard_t(df, (len(rel), n_industries)) * scale
    e = sigma * (np.sqrt(rho) * common[:, None] + np.sqrt(1 - rho) * own)
    e[rel >= windows.event_start] *= event_sd
    beta = 0.6 + 0.8 * np.arange(n_industries) / max(n_industries - 1, 1)
    ret = 0.0002 + mkt[:, None] * beta[None, :] + e + np.where(rel == 0, shock, 0.0)[:, None]
    names = [f"I{k:02d}" for k in range(n_industries)]
    return pd.DataFrame({"event_id": event_id,
                         "industry": np.repeat(names, len(rel)),
                         "rel_day": np.tile(rel, n_industries),
                         "ret": ret.T.ravel(),
                         "mkt": np.tile(mkt, n_industries)})


FF3_LOADINGS = (0.0001, 1.1, 0.4, -0.3)   # alpha, b (Mkt-RF), s (SMB), h (HML) of factor_panel


def factor_panel(n_industries: int = 5, shock: float = 0.0, sigma: float = 0.01, seed: int = 0,
                 event_id: str = "SYN", windows: Windows = Windows(),
                 loadings: tuple[float, float, float, float] = FF3_LOADINGS) -> pd.DataFrame:
    """SYNTHETIC panel from a known Fama-French three-factor model.

    R - RF = alpha + b * MktRF + s * SMB + h * HML + e, e ~ N(0, sigma^2),
    with made-up factor series (RF 0.0001 a day) and industry k's loadings
    equal to `loadings` plus 0.1 * k on b, s and h. `shock` is added to every
    industry on day 0. Columns: event_id, industry, date, rel_day, ret, mkt
    (= MktRF + RF) and rf, mkt_rf, smb, hml, as eventstudy.add_factors gives.
    """
    rng = np.random.default_rng(seed)
    rel = np.arange(windows.est_start, windows.event_end + 1)
    n = len(rel)
    rf = np.full(n, 0.0001)
    mkt_rf = rng.normal(0.0003, 0.01, n)
    smb = rng.normal(0.0, 0.005, n)
    hml = rng.normal(0.0, 0.005, n)
    dates = pd.bdate_range("2020-01-01", periods=n)
    a, b, s, h = loadings
    frames = []
    for k in range(n_industries):
        ex = (a + (b + 0.1 * k) * mkt_rf + (s + 0.1 * k) * smb + (h + 0.1 * k) * hml
              + rng.normal(0, sigma, n) + np.where(rel == 0, shock, 0.0))
        frames.append(pd.DataFrame({"event_id": event_id, "industry": f"I{k:02d}", "date": dates, "rel_day": rel,
                                    "ret": ex + rf, "mkt": mkt_rf + rf, "rf": rf, "mkt_rf": mkt_rf,
                                    "smb": smb, "hml": hml}))
    return pd.concat(frames, ignore_index=True)
