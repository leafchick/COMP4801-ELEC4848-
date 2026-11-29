"""Reproduce every number behind the news (Model D) negative result.

The raw FNSPID dump is 5.7 GB and is not kept, but the aggregate it produced
(``fnspid_daily_v2.csv``: ticker-day counts with wire and aggregator splits)
is.  This module recomputes the whole argument from that aggregate, so the
claim "news adds nothing, and could not have added anything" can be checked
without re-downloading the corpus.

Run: python -m src.fnspid_audit
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .load_data import INTERIM, RAW, ROOT

PUBLISHED = ROOT / "data_published"


def news_csv() -> Path:
    """The aggregate ships in the repo when the raw dump is not available."""
    for p in (RAW / "fnspid_daily_v2.csv", PUBLISHED / "fnspid_daily_v2.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(
        "fnspid_daily_v2.csv not found: run `python -m src.fnspid_fetch` "
        "or copy it from data_published/.")


def corpus() -> dict:
    """Size, date coverage and duplication of the news corpus."""
    d = pd.read_csv(news_csv(), parse_dates=["date"])
    return {
        "ticker_days": len(d),
        "tickers": d["symbol"].nunique(),
        "articles": int(d["n_news"].sum()),
        "unique_articles": int(d["n_unique"].sum()),
        "duplicate_share": 1 - d["n_unique"].sum() / d["n_news"].sum(),
        "first_date": d["date"].min().date(),
        "last_date": d["date"].max().date(),
    }


def composition() -> dict:
    """Who publishes the corpus: wire services, aggregators, everyone else."""
    d = pd.read_csv(news_csv())
    total = d["n_news"].sum()
    return {
        "articles": int(total),
        "wire": int(d["n_wire"].sum()),
        "wire_share": d["n_wire"].sum() / total,
        "aggregator": int(d["n_aggregator"].sum()),
        "aggregator_share": d["n_aggregator"].sum() / total,
        "other_share": 1 - (d["n_wire"].sum() + d["n_aggregator"].sum()) / total,
        "firm_days_all_aggregator": float((d["n_aggregator"] == d["n_news"]).mean()),
    }


def coverage() -> dict:
    """How much of the episode sample the news can actually reach."""
    ep = pd.read_csv(INTERIM / "episodes.csv", parse_dates=["start"])
    ep = ep[ep["status"] == "complete"]
    pn = pd.read_parquet(INTERIM / "news_panel.parquet")
    names = pd.read_parquet(RAW / "crsp_names.parquet")

    matched = pn["permno"].nunique()
    inside = ep[ep["start"] <= "2020-06-11"]

    hits = 0
    for e in inside.itertuples():
        s = pn[(pn["permno"] == e.permno)
               & (pn["date"] >= e.start - pd.Timedelta(days=5))
               & (pn["date"] <= e.start + pd.Timedelta(days=5))]
        if len(s) and s["n_unique"].sum() > 0:
            hits += 1

    return {
        "episodes_total": len(ep),
        "permnos_in_panel": matched,
        "permnos_in_episodes": ep["permno"].nunique(),
        "episodes_before_news_end": len(inside),
        "episodes_with_news_5d": hits,
        "share_of_all_episodes": hits / len(ep),
    }


def model_d() -> pd.DataFrame:
    """C versus D on the overlap, plus news on its own."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .news import D_FEATURES, attach_news, build_news_panel
    from .returns import C_FEATURES, add_targets, build_panel, episode_outcomes

    panel = build_panel(save=False)
    df = add_targets(episode_outcomes(panel))
    ep = attach_news(df, build_news_panel())

    sub = ep[(ep["start"] <= "2020-06-11") & ep["news_5d"].notna()]
    train = sub[sub["start"] < "2018-01-01"]
    test = sub[sub["start"] >= "2018-01-01"]

    def auc(cols, y):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
        m.fit(train[cols], train[y])
        return roc_auc_score(test[y], m.predict_proba(test[cols])[:, 1])

    rows = []
    for y in ("y_up", "y_bigup"):
        rows.append({"outcome": y, "n_test": len(test),
                     "C_no_news": auc(C_FEATURES, y),
                     "D_with_news": auc(D_FEATURES, y),
                     "news_only": auc(["lnews"], y)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=== 1. corpus ===")
    for k, v in corpus().items():
        print(f"  {k:<20} {v}")

    print("\n=== 2. who publishes it ===")
    for k, v in composition().items():
        print(f"  {k:<24} {v:.1%}" if isinstance(v, float) and v < 1 else f"  {k:<24} {v:,}")

    print("\n=== 3. what it can reach ===")
    for k, v in coverage().items():
        print(f"  {k:<24} {v:,}" if isinstance(v, int) else f"  {k:<24} {v:.1%}")

    print("\n=== 4. does it help? (test 2018-01 to 2020-06) ===")
    print(model_d().round(3).to_string(index=False))
