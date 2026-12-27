"""
Persistence-forecast demo: level-based R² vs return-based R²
============================================================
Reality Gap paper (JRFM revision) — Figure 1, Section 4.2.

The naive persistence forecast (P_hat_t = P_{t-1}) has zero predictive skill,
yet on price LEVELS it attains R² close to 1. Evaluated on RETURNS, the same
forecast (r_hat_t = 0) attains R² close to 0.

Usage
-----
    pip install yfinance matplotlib pandas numpy
    python persistence_demo.py                     # paper default: SPY, 2010-01-01 to 2026-08-31
    python persistence_demo.py --robust 2022-01-01:2024-12-31
    python persistence_demo.py --zoom-start 2025-03-01
    python persistence_demo.py --csv prices.csv    # CSV with Date + Close columns

Notes
-----
* yfinance treats --end as EXCLUSIVE: --end 2026-09-01 returns data up to 2026-08-31.
* Adjusted prices are revised retroactively after dividends; record the retrieval
  date (printed below) in the manuscript's Data Availability statement.

Outputs (in --outdir):
    persistence_demo.pdf    vector figure (use this in the manuscript)
    persistence_demo.png    600-dpi raster
    persistence_metrics.csv main window + any robustness windows
"""

import argparse
import datetime as dt
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_prices(args) -> pd.Series:
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=[args.date_col])
        s = df.set_index(args.date_col)[args.price_col]
    elif args.synthetic:  # pipeline test only — never use in the paper
        rng = np.random.default_rng(args.seed)
        idx = pd.bdate_range(args.start, args.end)
        r = rng.normal(0.0004, 0.011, len(idx))
        s = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    else:
        import yfinance as yf
        df = yf.download(args.ticker, start=args.start, end=args.end,
                         auto_adjust=True, progress=False)
        if df.empty:
            raise SystemExit(f"No data returned for {args.ticker}.")
        s = df["Close"]
        if isinstance(s, pd.DataFrame):  # newer yfinance returns MultiIndex columns
            s = s.iloc[:, 0]
    s = s.dropna().astype(float).sort_index()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.name = "price"
    return s


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def r2(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def build(prices: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"actual": prices})
    df["forecast"] = df["actual"].shift(1)                         # P_hat_t = P_{t-1}
    df["ret_actual"] = df["actual"].pct_change()
    df["ret_forecast"] = df["forecast"] / df["actual"].shift(1) - 1  # = 0 by construction
    return df.dropna()


def metrics(ev: pd.DataFrame, window: str) -> dict:
    return {
        "window": window,
        "start": ev.index[0].date(),
        "end": ev.index[-1].date(),
        "n_obs": len(ev),
        "R2_level": r2(ev["actual"], ev["forecast"]),
        "MAPE_level_pct": mape(ev["actual"], ev["forecast"]),
        "R2_return": r2(ev["ret_actual"], ev["ret_forecast"]),
    }


# ----------------------------------------------------------------------------
# Figure helpers
# ----------------------------------------------------------------------------
C_ACTUAL = "#1f3b73"    # navy
C_FORECAST = "#d1495b"  # muted red
C_GRID = "#d9d9d9"
C_FRAME = "#777777"


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def metric_box(ax, text):
    ax.text(0.02, 0.97, text, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, zorder=5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999", lw=0.6))


def date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def add_headroom(ax, top=0.22, bottom=0.04):
    """Extra space above the data so the metric box never covers a data point."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    ax.set_ylim(lo - bottom * span, hi + top * span)


def to_axes_frac(ax, x, y):
    """Map data coordinates to axes fractions (0-1)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)


def best_inset_box(ax, xs, ys, zoom_rect, forced=None, size=None):
    """Choose the inset position (axes fractions) that covers the fewest data points.

    Candidates avoid the metric box (top-left) and the zoom rectangle itself.
    Returns (x0, y0, w, h).
    """
    fx, fy = to_axes_frac(ax, xs, ys)
    pts = np.column_stack([fx, fy])
    reserved = [(0.0, 0.80, 0.36, 0.20), zoom_rect]     # metric box, zoom rectangle
    m = 0.02                                            # margin around the inset

    positions = {
        "lower right": lambda w, h: (1 - w - 0.02, 0.04),
        "upper right": lambda w, h: (1 - w - 0.02, 0.96 - h),
        "lower left": lambda w, h: (0.04, 0.04),
        "center right": lambda w, h: (1 - w - 0.02, 0.5 - h / 2),
        "lower center": lambda w, h: (0.5 - w / 2, 0.04),
        "upper center": lambda w, h: (0.5 - w / 2, 0.96 - h),
    }
    sizes = [size] if size else [0.40, 0.36, 0.32, 0.29]
    names = [forced] if forced else list(positions)

    def overlap(x0, y0, w, h):
        inside = ((pts[:, 0] > x0 - m) & (pts[:, 0] < x0 + w + m) &
                  (pts[:, 1] > y0 - m) & (pts[:, 1] < y0 + h + m)).mean()
        clash = any(not (x0 + w < rx or rx + rw < x0 or y0 + h < ry or ry + rh < y0)
                    for rx, ry, rw, rh in reserved)
        return inside + (1.0 if clash else 0.0)

    best, best_score = None, np.inf
    for w in sizes:                       # prefer the largest size that fits cleanly
        h = w * 0.85
        for name in names:
            x0, y0 = positions[name](w, h)
            score = overlap(x0, y0, w, h)
            if score < best_score - 1e-9:
                best, best_score = (x0, y0, w, h), score
        if best_score == 0:
            break
    return best, best_score


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def plot(ev, m, args, out: Path):
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                   gridspec_kw={"wspace": 0.28})

    # ---- (a) price levels ------------------------------------------------
    ax1.plot(ev.index, ev["actual"], color=C_ACTUAL, lw=1.0, label="Actual price")
    ax1.plot(ev.index, ev["forecast"], color=C_FORECAST, lw=0.9, ls="--",
             label=r"Persistence forecast ($\hat{P}_t = P_{t-1}$)")
    ax1.set_title("(a) Price levels", loc="left", fontweight="bold")
    ax1.set_ylabel("Adjusted close price")
    ax1.grid(True, color=C_GRID, lw=0.5)
    date_axis(ax1)
    add_headroom(ax1)
    metric_box(ax1, rf"$R^2_{{\mathrm{{level}}}} = {m['R2_level']:.3f}$")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)

    # zoom window
    if args.zoom_start:
        i0 = int(ev.index.searchsorted(pd.Timestamp(args.zoom_start)))
    else:
        i0 = len(ev) // 2
    i0 = min(max(i0, 0), len(ev) - args.zoom_days)
    z = ev.iloc[i0:i0 + args.zoom_days]

    # zoom rectangle in axes fractions (padded) -> reserved for placement
    zx, zy = to_axes_frac(ax1, mdates.date2num(z.index.to_pydatetime()),
                          np.r_[z["actual"].values, z["forecast"].values][:len(z)])
    zy_all = to_axes_frac(ax1, 0, np.r_[z["actual"].values, z["forecast"].values])[1]
    zoom_rect = (zx.min() - 0.01, zy_all.min() - 0.02,
                 zx.max() - zx.min() + 0.02, zy_all.max() - zy_all.min() + 0.04)

    xs = mdates.date2num(ev.index.to_pydatetime())
    ys = ev["actual"].values
    forced = None if args.inset_loc == "auto" else args.inset_loc
    (x0, y0, w, h), score = best_inset_box(ax1, xs, ys, zoom_rect, forced,
                                           args.inset_size)
    if score > 0:
        print(f"  note: inset still covers {score*100:.1f}% of points; "
              f"try --inset-size or --inset-loc")

    axin = ax1.inset_axes([x0, y0, w, h])
    ms = 1.8 if w >= 0.34 else 1.3
    axin.plot(z.index, z["actual"], color=C_ACTUAL, lw=0.9, marker="o", ms=ms)
    axin.plot(z.index, z["forecast"], color=C_FORECAST, lw=0.8, ls="--",
              marker="o", ms=ms)
    axin.xaxis.set_major_locator(plt.NullLocator())
    axin.yaxis.set_major_locator(plt.NullLocator())
    axin.set_facecolor("white")
    for sp in axin.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color(C_FRAME)

    # connector corners: link the sides that face each other
    zoom_cx = zoom_rect[0] + zoom_rect[2] / 2
    if x0 > zoom_cx:          # inset to the right of the zoom box
        loc1, loc2 = 2, 3
    else:                     # inset to the left
        loc1, loc2 = 1, 4
    mark_inset(ax1, axin, loc1=loc1, loc2=loc2, fc="none", ec=C_FRAME, lw=0.5)

    # ---- (b) returns -------------------------------------------------------
    ax2.plot(ev.index, ev["ret_actual"] * 100, color=C_ACTUAL, lw=0.4,
             alpha=0.85, label="Actual daily return")
    ax2.axhline(0, color=C_FORECAST, lw=1.2, ls="--",
                label=r"Implied return forecast ($\hat{r}_t = 0$)")
    ax2.set_title("(b) Daily returns", loc="left", fontweight="bold")
    ax2.set_ylabel("Return (%)")
    ax2.grid(True, color=C_GRID, lw=0.5)
    date_axis(ax2)
    add_headroom(ax2)
    metric_box(ax2, rf"$R^2_{{\mathrm{{return}}}} = {m['R2_return']:.3f}$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)

    # No suptitle: series, window and n belong in the manuscript caption.
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "persistence_demo.pdf")
    fig.savefig(out / "persistence_demo.png", dpi=600)
    plt.close(fig)


# ----------------------------------------------------------------------------
def num(x: float) -> str:
    """Typographic minus for manuscript text."""
    return f"{x:.3f}".replace("-", "\u2212")


def fmt_date(d) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2026-09-01",
                   help="EXCLUSIVE end date for yfinance (2026-09-01 -> data to 2026-08-31)")
    p.add_argument("--csv", help="CSV file instead of downloading")
    p.add_argument("--date-col", default="Date")
    p.add_argument("--price-col", default="Close")
    p.add_argument("--label", help="Series name used in the printed caption")
    p.add_argument("--test-frac", type=float, default=0.2,
                   help="Final fraction of the sample used for evaluation, mirroring the "
                        "chronological hold-out of most corpus studies (1.0 = full period)")
    p.add_argument("--robust", action="append", default=[], metavar="START:END",
                   help="Extra evaluation window(s) for the robustness sentence; repeatable")
    p.add_argument("--zoom-days", type=int, default=40)
    p.add_argument("--zoom-start", help="First date of the zoom window (default: mid-window)")
    p.add_argument("--inset-loc", default="auto",
                   choices=["auto", "lower right", "upper right", "lower left",
                            "center right", "lower center", "upper center"])
    p.add_argument("--inset-size", type=float, default=None,
                   help="Inset width as a fraction of the panel (default: auto)")
    p.add_argument("--outdir", default="figures")
    p.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()

    # Download far enough back to cover any robustness window too
    main_start = args.start
    if args.robust and not args.csv:
        earliest = min([args.start] + [w.split(":")[0] for w in args.robust])
        args.start = min(args.start, earliest)
    prices = load_prices(args)
    df = build(prices)

    main_df = df[df.index >= pd.Timestamp(main_start)]
    n_test = max(int(len(main_df) * args.test_frac), 30)
    ev = main_df.iloc[-n_test:]
    m = metrics(ev, "main")

    rows = [m]
    for w in args.robust:
        a, b = w.split(":")
        sub = df.loc[a:b]
        if len(sub) > 30:
            rows.append(metrics(sub, w))

    label = args.label or ("Synthetic random walk (TEST ONLY)" if args.synthetic
                           else args.ticker)
    out = Path(args.outdir)
    plot(ev, m, args, out)
    pd.DataFrame(rows).assign(series=label,
                              retrieved=dt.date.today()).to_csv(
        out / "persistence_metrics.csv", index=False)

    # ---- console report ---------------------------------------------------
    print(f"\nSeries: {label}")
    for r in rows:
        print(f"  [{r['window']}] {r['start']} to {r['end']} (n = {r['n_obs']}):  "
              f"R²_level = {r['R2_level']:.4f}   MAPE = {r['MAPE_level_pct']:.3f}%   "
              f"R²_return = {r['R2_return']:.4f}")

    today = dt.date.today()
    print("\nSuggested caption:")
    print(f"  Figure 1. Naive persistence forecast for {label}, {fmt_date(m['start'])} "
          f"to {fmt_date(m['end'])} (n = {m['n_obs']:,} trading days). (a) On price "
          f"levels, the zero-skill forecast attains R² = {num(m['R2_level'])}; the inset "
          f"shows that it is simply the price series lagged by one day. (b) The same "
          f"forecast evaluated on daily returns attains R² = {num(m['R2_return'])}. "
          f"Data: adjusted daily closing prices from Yahoo Finance, retrieved on "
          f"{fmt_date(today)}.")
    for r in rows[1:]:
        print("\nRobustness sentence:")
        print(f"  The result is not specific to this window: over "
              f"{r['start'].year}–{r['end'].year} the same forecast yields a level-based "
              f"R² of {num(r['R2_level'])} and a return-based R² of {num(r['R2_return'])}.")
    print(f"\nSaved to: {out.resolve()}")


if __name__ == "__main__":
    main()