"""Rules added after the BTC crash of 3-5 December 2026: fragile-market warning,
Bitcoin regime filter, sector breakout and contrarian buy after a long flush.

Synthetic frames, no network.
"""

import json
from datetime import date
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from tests.test_sentiment_report import END, START, qnt_frame
from tradingagents.dataflows.vendors import crypto_sentiment as cs
from tradingagents.sentiment_report import build_report, render, sectors
from tradingagents.sentiment_report.signals import Thresholds, add_features, detect_day

pytestmark = pytest.mark.unit


def crash_frame() -> pd.DataFrame:
    """BTC-like path: 220 days up to ~70k, a slide to ~58k, then a crash with the crowd still long."""
    days = pd.date_range("2026-04-27", "2026-12-06")
    n = len(days)
    close = np.concatenate([np.linspace(70_000, 90_000, n - 60), np.linspace(88_000, 58_000, 55),
                            [52_450, 45_500, 43_300, 46_500, 48_000]])
    frame = pd.DataFrame({"close": close, "volume": 30e9}, index=days)
    frame["oi_coins"] = 700_000.0
    frame.loc["2026-11-29":"2026-12-02", "oi_coins"] = [700_000, 715_000, 728_000, 735_000]
    frame["fng"] = 15.0
    frame["long_share"] = 0.78
    frame.loc["2026-11-30":"2026-12-02", "long_share"] = 0.81
    return frame


def test_fragile_market_warns_before_the_crash():
    frame = crash_frame().loc[:"2026-12-02"]
    r = build_report("BTC", date(2026, 11, 1), date(2026, 12, 2), frame=frame, llm_backend="none")
    warns = [s for s in r.signals if s.kind == "warn"]
    assert [(s.day.date().isoformat(), s.end_day.date().isoformat()) for s in warns] == [("2026-11-30", "2026-12-02")]
    assert any("Crowd kauft den Fall" in reason for reason in warns[0].reasons)
    assert r.stance[0] == "Vorsicht: fragiler Markt"
    # On the eve of the crash open interest in coins rose while the price fell.
    eve = [s for s in detect_day(r.features.loc["2026-12-01"], 0, Thresholds()) if s.kind == "warn"][0]
    assert any("Open Interest in Coins +4 %" in reason for reason in eve.reasons)


def test_fear_alone_is_no_warning():
    frame = crash_frame().drop(columns=["oi_coins", "long_share"])
    r = build_report("BTC", date(2026, 11, 1), date(2026, 12, 2), frame=frame, llm_backend="none")
    assert not [s for s in r.signals if s.kind == "warn"]


def _breakout_row(**values) -> pd.Series:
    row = add_features(qnt_frame()).loc["2026-09-22"].copy()
    for key, value in values.items():
        row[key] = value
    return row


def test_btc_bear_market_turns_altcoin_breakout_into_watch():
    signals = detect_day(_breakout_row(btc_bear=1.0, btc_trend=0.8), 0, Thresholds())
    assert [s.kind for s in signals] == ["watch"]
    assert signals[0].label == "Beobachten (Ausbruch, Crowd skeptisch, BTC-Bärenmarkt)"
    assert any("BTC-Bärenmarkt" in reason for reason in signals[0].reasons)


def test_btc_bull_market_keeps_the_buy():
    assert [s.kind for s in detect_day(_breakout_row(btc_bear=0.0, btc_trend=1.1), 0, Thresholds())] == ["buy"]


def test_regime_filter_can_be_switched_off():
    signals = detect_day(_breakout_row(btc_bear=1.0, btc_trend=0.8), 0, Thresholds(regime_filter=False))
    assert [s.kind for s in signals] == ["buy"]


def _sector_features() -> pd.DataFrame:
    frame = qnt_frame()
    # One peer breaks out on the same day as QNT, one a day earlier, one never.
    frame["peer:AAA"] = frame["close"]
    frame["peer:BBB"] = frame["close"].shift(-1)
    frame["peer:CCC"] = 50.0
    return add_features(frame)


def test_sector_breakout_buys_although_the_crowd_is_loud():
    row = _sector_features().loc["2026-09-22"].copy()
    row["social_ratio"] = 6.0  # news rally: social volume explodes, the normal breakout is blocked
    signals = detect_day(row, 0, Thresholds())
    assert [s.label for s in signals] == ["Kauf (Sektor-Ausbruch)"]
    assert any("Sektor zieht mit: 2 von 3" in reason and "AAA" in reason for reason in signals[0].reasons)


def test_sector_breakout_ignores_btc_regime_by_default():
    row = _sector_features().loc["2026-09-22"].copy()
    row["social_ratio"], row["btc_bear"], row["btc_trend"] = 6.0, 1.0, 0.8
    assert [s.kind for s in detect_day(row, 0, Thresholds())] == ["buy"]
    assert [s.kind for s in detect_day(row, 0, Thresholds(regime_blocks_sector=True))] == ["watch"]


def test_sector_breakout_blocked_by_overheated_funding():
    row = _sector_features().loc["2026-09-22"].copy()
    row["social_ratio"], row["funding"] = 6.0, 0.08
    assert not [s for s in detect_day(row, 0, Thresholds()) if s.kind == "buy"]


def test_lone_breakout_with_loud_crowd_stays_blocked():
    row = _breakout_row(social_ratio=6.0)
    assert not [s for s in detect_day(row, 0, Thresholds()) if s.kind == "buy"]


def _flush_row(**values) -> pd.Series:
    row = add_features(qnt_frame()).loc["2026-10-15"].copy()
    defaults = {"fng": 12.0, "long_share": 0.70, "long_shift": -0.07, "oi_from_peak": 0.80,
                "funding": -0.02, "ret_1d": 1.03}
    for key, value in (defaults | values).items():
        row[key] = value
    return row


def test_contrarian_buy_after_longs_are_flushed():
    signals = [s for s in detect_day(_flush_row(), 0, Thresholds()) if s.kind == "buy"]
    assert [s.label for s in signals] == ["Kauf (Kontra, Longs ausgespült)"]


@pytest.mark.parametrize("change", [
    {"fng": 30.0},             # no extreme fear
    {"oi_from_peak": 1.0},     # leverage still there (BTC 3-5 Dec 2026: OI in coins rose)
    {"long_shift": -0.01},     # crowd still long
    {"ret_1d": 0.97},          # still falling
    {"funding": 0.01},         # longs still pay
])
def test_no_contrarian_buy_while_longs_remain(change):
    assert not [s for s in detect_day(_flush_row(**change), 0, Thresholds()) if s.kind == "buy"]


def test_contrarian_buy_needs_positioning_data():
    row = _flush_row(long_share=float("nan"), long_shift=float("nan"), oi_from_peak=float("nan"))
    assert not [s for s in detect_day(row, 0, Thresholds()) if s.kind == "buy"]


def test_peers_come_from_every_sector_of_the_coin():
    names, peers = sectors.peers("strk", {"A": ["ALGO", "STRK"], "B": ["ARB", "STRK", "ALGO"], "C": ["SOL"]})
    assert names == ["A", "B"] and peers == ["ALGO", "ARB"]
    assert sectors.peers("XYZ", {"A": ["ALGO"]}) == ([], [])


def test_own_sector_file_replaces_the_defaults(tmp_path, monkeypatch):
    path = tmp_path / "sectors.json"
    path.write_text(json.dumps({"Mine": ["qnt", "hbar"]}), encoding="utf-8")
    monkeypatch.setenv("TRADINGAGENTS_SECTORS", str(path))
    assert sectors.peers("QNT") == (["Mine"], ["HBAR"])


def test_collect_loads_btc_and_sector_peers():
    price = qnt_frame(funding=False)
    fail = mock.Mock(side_effect=cs.SourceError("blocked"))

    def fetch_price(coin, start, end):
        if coin == "DOT":
            raise cs.SourceError("no data")
        return price, "Yahoo Finance"

    with mock.patch.object(cs, "fetch_price", side_effect=fetch_price) as fetched, \
         mock.patch.object(cs, "fetch_funding", fail), mock.patch.object(cs, "fetch_open_interest", fail), \
         mock.patch.object(cs, "fetch_perp_volume", fail), mock.patch.object(cs, "fetch_long_share", fail), \
         mock.patch.object(cs, "fetch_fear_greed", fail), mock.patch.object(cs, "fetch_santiment", fail), \
         mock.patch.object(sectors, "load_sectors", return_value={"Interop": ["QNT", "LINK", "DOT"]}):
        r = build_report("QNT", START, END, llm_backend="none")
    coins = [call.args[0] for call in fetched.call_args_list]
    assert coins == ["QNT", "BTC", "LINK", "DOT"]
    # The coin's own price reaches back for the 200-day trend.
    assert fetched.call_args_list[0].args[1] < fetched.call_args_list[2].args[1]
    assert r.coverage["BTC-Trend (Marktfilter)"] == "Yahoo Finance"
    assert r.coverage["Sektor Interop"] == "1 Partner-Coins (LINK), ohne Kurs: DOT"
    assert "btc_close" in r.features and "peer:LINK" in r.features


def test_page_lists_warnings_and_new_rules():
    r = build_report("BTC", date(2026, 11, 1), date(2026, 12, 2), frame=crash_frame(), llm_backend="none")
    page = render.render_html(r)
    assert "Warnung (fragiler Markt)" in page and "p-alert" in page
    assert "Kauf (Sektor-Ausbruch)" in page and "BTC-Marktfilter" in page and "Longs ausgespült" in page
