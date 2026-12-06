from dataclasses import dataclass, field
from typing import Any, Optional
import pandas as pd


@dataclass(frozen=True)
class RegimeParams:
    name: str
    ma_period: int = 200
    slope_lookback: int = 20
    band_pct: float = 0.02          # 코스피 ±2%, 코스닥 ±3%
    confirm_high_dd: float = -0.20  # 코스피 -20%, 코스닥 -25%
    confirm_low_rebound: float = 0.20
    lookback_52w: int = 250
    bull_score_threshold: int = 4
    bear_score_threshold: int = -4
    confirm_days: int = 3
    w_ma_pos: int = 2
    w_ma_align: int = 1
    w_ma_slope: int = 1
    w_adr: int = 1
    w_foreign: int = 1
    w_fx: int = 1


REGIME_PARAMS: dict[str, RegimeParams] = {
    "KOSPI": RegimeParams(
        name="KOSPI",
        band_pct=0.02,
        confirm_high_dd=-0.20,
        confirm_low_rebound=0.20,
        confirm_days=3,
    ),
    "KOSDAQ": RegimeParams(
        name="KOSDAQ",
        band_pct=0.03,
        confirm_high_dd=-0.25,
        confirm_low_rebound=0.20,
        confirm_days=3,
    ),
}

ALLOCATION_GUIDE: dict[str, dict[str, Any]] = {
    "BULL": {"label": "강세장", "stock_weight": 0.80, "cash_weight": 0.20},
    "NEUTRAL": {"label": "중립장", "stock_weight": 0.50, "cash_weight": 0.50},
    "BEAR": {"label": "약세장", "stock_weight": 0.20, "cash_weight": 0.80},
}


@dataclass
class RegimeState:
    current_regime: str = "NEUTRAL"
    candidate_regime: Optional[str] = None
    candidate_streak: int = 0
    bear_trough_close: Optional[float] = None
    history: list[dict[str, Any]] = field(default_factory=list)


def _score_trend(
    row: pd.Series,
    prev_slope_ref: Optional[float],
    p: RegimeParams,
) -> tuple[int, list[str]]:
    """① 추세 조건(핵심)"""
    score = 0
    reasons: list[str] = []

    close = float(row["close"])
    ma200 = row.get("ma200")
    ma20 = row.get("ma20")
    ma60 = row.get("ma60")
    ma120 = row.get("ma120")

    if pd.notna(ma200) and float(ma200) > 0:
        ma200_f = float(ma200)
        upper = ma200_f * (1.0 + p.band_pct)
        lower = ma200_f * (1.0 - p.band_pct)
        if close > upper:
            score += p.w_ma_pos
            reasons.append(f"200선+{p.band_pct*100:.0f}%상회(+{p.w_ma_pos})")
        elif close < lower:
            score -= p.w_ma_pos
            reasons.append(f"200선-{p.band_pct*100:.0f}%하회(-{p.w_ma_pos})")
        else:
            reasons.append("200선밴드내(0)")

    if pd.notna(ma20) and pd.notna(ma60) and pd.notna(ma120):
        c20, c60, c120 = float(ma20), float(ma60), float(ma120)
        if c20 > c60 > c120:
            score += p.w_ma_align
            reasons.append(f"이평정배열(+{p.w_ma_align})")
        elif c20 < c60 < c120:
            score -= p.w_ma_align
            reasons.append(f"이평역배열(-{p.w_ma_align})")

    if pd.notna(ma200) and prev_slope_ref is not None and prev_slope_ref > 0:
        cur_200 = float(ma200)
        if cur_200 > prev_slope_ref:
            score += p.w_ma_slope
            reasons.append(f"200선기울기↑(+{p.w_ma_slope})")
        elif cur_200 < prev_slope_ref:
            score -= p.w_ma_slope
            reasons.append(f"200선기울기↓(-{p.w_ma_slope})")

    return score, reasons


def _score_breadth(row: pd.Series, p: RegimeParams) -> tuple[int, list[str]]:
    """② 시장 폭 조건(보조)"""
    score = 0
    reasons: list[str] = []
    adr20 = row.get("adr20")
    if pd.notna(adr20):
        val = float(adr20)
        if val > 100.0:
            score += p.w_adr
            reasons.append(f"ADR20={val:.1f}>100(+{p.w_adr})")
        elif val < 100.0:
            score -= p.w_adr
            reasons.append(f"ADR20={val:.1f}<100(-{p.w_adr})")
    return score, reasons


def _score_supply_fx(
    row: pd.Series,
    prev_fx_20d: Optional[float],
    p: RegimeParams,
) -> tuple[int, list[str]]:
    """③ 수급·환율 조건(보조)"""
    score = 0
    reasons: list[str] = []

    foreign_20d = row.get("foreign_net_20d")
    if pd.notna(foreign_20d):
        f_val = float(foreign_20d)
        if f_val > 0:
            score += p.w_foreign
            reasons.append(f"외인20일순매수+(+{p.w_foreign})")
        elif f_val < 0:
            score -= p.w_foreign
            reasons.append(f"외인20일순매수-(-{p.w_foreign})")

    fx_now = row.get("usdkrw")
    if pd.notna(fx_now) and prev_fx_20d is not None and prev_fx_20d > 0:
        fx_f = float(fx_now)
        if fx_f < prev_fx_20d:
            score += p.w_fx
            reasons.append(f"환율20일↓(+{p.w_fx})")
        elif fx_f > prev_fx_20d:
            score -= p.w_fx
            reasons.append(f"환율20일↑(-{p.w_fx})")

    return score, reasons


def evaluate_regime_series(df: pd.DataFrame, market: str = "KOSPI") -> RegimeState:
    """날짜 오름차순 DataFrame을 순회하며 미래 참조 없이 국면을 판별한다."""
    key = market.strip().upper()
    if key not in REGIME_PARAMS:
        raise ValueError(f"지원하지 않는 지수 구분: {market}")
    p = REGIME_PARAMS[key]

    work = df.sort_values("date").reset_index(drop=True).copy()
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    work["high"] = pd.to_numeric(work.get("high", work["close"]), errors="coerce")

    for period in (20, 60, 120, p.ma_period):
        col = f"ma{period}"
        if col not in work.columns:
            work[col] = work["close"].rolling(period, min_periods=period).mean()

    work["high_52w"] = work["high"].rolling(p.lookback_52w, min_periods=20).max()

    state = RegimeState()

    for i in range(len(work)):
        row = work.iloc[i]
        dt = row["date"]
        close = float(row["close"])
        high_52w = float(row["high_52w"]) if pd.notna(row["high_52w"]) else close

        slope_ref = (
            float(work.iloc[i - p.slope_lookback]["ma200"])
            if i >= p.slope_lookback and pd.notna(work.iloc[i - p.slope_lookback]["ma200"])
            else None
        )
        fx_ref = (
            float(work.iloc[i - p.slope_lookback]["usdkrw"])
            if "usdkrw" in work.columns
            and i >= p.slope_lookback
            and pd.notna(work.iloc[i - p.slope_lookback]["usdkrw"])
            else None
        )

        s_trend, r_trend = _score_trend(row, slope_ref, p)
        s_breadth, r_breadth = _score_breadth(row, p)
        s_supply, r_supply = _score_supply_fx(row, fx_ref, p)
        total_score = s_trend + s_breadth + s_supply

        if total_score >= p.bull_score_threshold:
            raw_signal = "BULL"
        elif total_score <= p.bear_score_threshold:
            raw_signal = "BEAR"
        else:
            raw_signal = "NEUTRAL"

        drawdown_from_52w = ((close - high_52w) / high_52w) if high_52w > 0 else 0.0
        forced_regime: Optional[str] = None
        forced_reason: Optional[str] = None

        if drawdown_from_52w <= p.confirm_high_dd:
            forced_regime = "BEAR"
            forced_reason = f"52주 고점 대비 {drawdown_from_52w*100:.1f}% (<= {p.confirm_high_dd*100:.0f}%)"
            state.bear_trough_close = close
        elif state.current_regime == "BEAR":
            if state.bear_trough_close is None or close < state.bear_trough_close:
                state.bear_trough_close = close
            rebound = (
                ((close - state.bear_trough_close) / state.bear_trough_close)
                if state.bear_trough_close and state.bear_trough_close > 0
                else 0.0
            )
            if rebound >= p.confirm_low_rebound:
                forced_regime = "BULL"
                forced_reason = (
                    f"약세장 저점({state.bear_trough_close:,.1f}) 대비 "
                    f"+{rebound*100:.1f}% (>= +{p.confirm_low_rebound*100:.0f}%)"
                )
                state.bear_trough_close = None

        if forced_regime is not None:
            state.current_regime = forced_regime
            state.candidate_regime = None
            state.candidate_streak = 0
            trigger_type = f"확정규칙({forced_reason})"
        else:
            if raw_signal == "NEUTRAL":
                state.candidate_regime = None
                state.candidate_streak = 0
                trigger_type = "중립구간(직전상태유지)"
            else:
                if state.candidate_regime == raw_signal:
                    state.candidate_streak += 1
                else:
                    state.candidate_regime = raw_signal
                    state.candidate_streak = 1

                if state.candidate_streak >= p.confirm_days:
                    state.current_regime = raw_signal
                    trigger_type = f"점수연속확정({raw_signal} {state.candidate_streak}일)"
                else:
                    trigger_type = f"후보대기({raw_signal} {state.candidate_streak}/{p.confirm_days}일)"

        alloc = ALLOCATION_GUIDE[state.current_regime]
        state.history.append({
            "date": dt,
            "market": key,
            "close": close,
            "score": total_score,
            "raw_signal": raw_signal,
            "regime": state.current_regime,
            "stock_weight": alloc["stock_weight"],
            "trigger": trigger_type,
            "reasons": r_trend + r_breadth + r_supply,
        })

    return state


def detect_current_regime(
    candles: list[dict[str, Any]],
    market: str = "KOSPI",
    adr20: Optional[float] = None,
    foreign_net_20d: Optional[float] = None,
    usdkrw_series: Optional[list[float]] = None,
) -> dict[str, Any]:
    """
    각 봇에서 가장 편하게 부르는 진입점.
    KIS 지수 일봉 리스트를 받아 최신 국면과 비중·근거 딕셔너리를 반환한다.
    """
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(candles):
        dt = str(c.get("stck_bsop_date") or c.get("date") or idx)
        close = c.get("bstp_nmix_prpr")
        if close in (None, ""):
            close = c.get("stck_clpr") if c.get("stck_clpr") not in (None, "") else c.get("close")
        high = c.get("bstp_nmix_hgpr")
        if high in (None, ""):
            high = c.get("stck_hgpr") if c.get("stck_hgpr") not in (None, "") else c.get("high", close)
        if close not in (None, ""):
            rows.append({"date": dt, "close": float(close), "high": float(high)})

    df = pd.DataFrame(rows)
    if df.empty:
        alloc = ALLOCATION_GUIDE["NEUTRAL"]
        return {
            "market": market.upper(),
            "regime": "NEUTRAL",
            "label": alloc["label"],
            "stock_weight": alloc["stock_weight"],
            "cash_weight": alloc["cash_weight"],
            "score": 0,
            "trigger": "데이터부족(중립기본)",
            "reasons": [],
        }

    df = df.sort_values("date").reset_index(drop=True)
    if adr20 is not None:
        df["adr20"] = float(adr20)
    if foreign_net_20d is not None:
        df["foreign_net_20d"] = float(foreign_net_20d)
    if usdkrw_series and len(usdkrw_series) == len(df):
        df["usdkrw"] = usdkrw_series

    state = evaluate_regime_series(df, market=market)
    latest = state.history[-1]
    alloc = ALLOCATION_GUIDE[state.current_regime]
    return {
        "market": market.upper(),
        "regime": state.current_regime,
        "label": alloc["label"],
        "stock_weight": alloc["stock_weight"],
        "cash_weight": alloc["cash_weight"],
        "close": latest["close"],
        "score": latest["score"],
        "raw_signal": latest["raw_signal"],
        "trigger": latest["trigger"],
        "reasons": latest["reasons"],
    }
