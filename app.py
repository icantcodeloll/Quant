import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Set page configuration for mobile layout
st.set_page_config(page_title="4-Part Strategy Portal", page_icon="📊", layout="wide")

# ==========================================
# 🗓️ CORE LOGIC & REGIME RULES
# ==========================================
HALVING_DATES = [
    pd.Timestamp("2012-11-28"),
    pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"),
    pd.Timestamp("2024-04-20"),
    pd.Timestamp("2028-04-17")
]

def get_halving_regime(date):
    past_halvings = [h for h in HALVING_DATES if h <= date]
    if not past_halvings:
        return "UNKNOWN"
    last_halving = max(past_halvings)
    days_since = (date - last_halving).days
    
    if days_since <= 480:
        return "BULL_EXPANSION"
    elif 480 < days_since <= 860:
        return "CYCLICAL_BEAR"
    else:
        return "ACCUMULATION"

def calculate_alpha_beta(strategy_ret, market_ret, rf=0.04, annualization_factor=252):
    s_ret = pd.Series(strategy_ret).squeeze()
    m_ret = pd.Series(market_ret).squeeze()
    df = pd.DataFrame({'Strategy': s_ret, 'Market': m_ret}).dropna()
    if df.empty:
        return 0.0, 0.0
    cov_matrix = np.cov(df['Strategy'], df['Market'])
    cov_strat_market = cov_matrix[0, 1] if cov_matrix.ndim > 1 else 0
    var_market = cov_matrix[1, 1] if cov_matrix.ndim > 1 else 1
    beta = cov_strat_market / var_market if var_market != 0 else 0
    n_days = len(df)
    cum_strat = (1 + df['Strategy']).prod()
    cum_market = (1 + df['Market']).prod()
    ann_strat_ret = cum_strat ** (annualization_factor / n_days) - 1
    ann_market_ret = cum_market ** (annualization_factor / n_days) - 1
    alpha = ann_strat_ret - (rf + beta * (ann_market_ret - rf))
    return alpha, beta

# Global data fetch caching to speed up operations
@st.cache_data(ttl=3600)
def fetch_live_data():
    assets = ["SPY", "GLD", "BTC-USD"]
    raw_data = yf.download(assets, period="1y")
    data = raw_data["Adj Close"] if "Adj Close" in raw_data.columns.levels[0] else raw_data["Close"]
    return data.ffill().dropna()

# ==========================================
# STREAMLIT UI TABS SETUP
# ==========================================
st.title("🎛️ Strategy & Diagnostic Dashboard")
tab1, tab2, tab3 = st.tabs(["🎯 Live Signals", "🔮 Probability Simulator", "📈 Backtest Performance"])

data = fetch_live_data()
latest_date = data.index[-1]
regime = get_halving_regime(latest_date)

# ------------------------------------------
# TAB 1: LIVE SIGNALS & INTERACTIVE ORDERS
# ------------------------------------------
with tab1:
    st.header("Live Target Allocations")
    st.caption(f"Latest Data (UTC): {latest_date.strftime('%Y-%m-%d %H:%M')} | Cycle Regime: **{regime}**")
    
    # Process Strategy Signals
    spy_ma = data["SPY"].rolling(window=100).mean().iloc[-1]
    spy_price = data["SPY"].iloc[-1]
    spy_signal = 1 if spy_price > spy_ma else 0

    btc_perf = data["BTC-USD"].pct_change(60).iloc[-1]
    gld_perf = data["GLD"].pct_change(60).iloc[-1]
    
    if regime == "CYCLICAL_BEAR":
        rot_signal_btc, rot_signal_gld, donchian_signal = 0, 1, 0
    else:
        rot_signal_btc = 1 if btc_perf > gld_perf else 0
        rot_signal_gld = 1 if gld_perf >= btc_perf else 0
        donchian_high_prior = data["BTC-USD"].rolling(window=20).max().iloc[-3]
        btc_yesterday = data["BTC-USD"].iloc[-2]
        donchian_signal = 1 if btc_yesterday >= donchian_high_prior else 0

    gld_ma = data["GLD"].rolling(window=200).mean().iloc[-1]
    gld_price = data["GLD"].iloc[-1]
    gld_signal = 1 if gld_price > gld_ma else 0

    target_spy = 0.27 * spy_signal
    target_btc = (0.45 * rot_signal_btc) + (0.20 * donchian_signal)
    target_gld = (0.45 * rot_signal_gld) + (0.08 * gld_signal)
    target_cash = 1.0 - (target_spy + target_btc + target_gld)

    # Display Metrics Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🇺🇸 SPY Allocation", f"{target_spy:.1%}")
    c2.metric("🪙 GLD Allocation", f"{target_gld:.1%}")
    c3.metric("🧡 BTC Allocation", f"{target_btc:.1%}")
    c4.metric("💵 Cash Ballast", f"{target_cash:.1%}")
    
    st.divider()
    
    # Streamlit replacement for the interactive terminal inputs
    st.subheader("🛠️ On-the-Go Trade Generator")
    with st.expander("Calculate exact execution changes"):
        total_val = st.number_input("Portfolio Net Asset Value (NAV) in USD:", min_value=0.0, value=10000.0, step=1000.0)
        
        col_s, col_g, col_b = st.columns(3)
        curr_spy = col_s.number_input("Current SPY Value ($)", min_value=0.0, value=0.0)
        curr_gld = col_g.number_input("Current GLD Value ($)", min_value=0.0, value=0.0)
        curr_btc = col_b.number_input("Current BTC Value ($)", min_value=0.0, value=0.0)
        
        diff_spy = (total_val * target_spy) - curr_spy
        diff_gld = (total_val * target_gld) - curr_gld
        diff_btc = (total_val * target_btc) - curr_btc
        
        st.markdown("### 📝 Live Orders Required")
        for asset, diff in [("SPY", diff_spy), ("GLD", diff_gld), ("BTC", diff_btc)]:
            if abs(diff) < 10.0:
                st.write(f"• **{asset}**: ⚪ Balanced (No Action)")
            elif diff > 0:
                st.success(f"• **{asset}**: 🟢 BUY **${diff:,.2f}**")
            else:
                st.error(f"• **{asset}**: 🔴 SELL **${abs(diff):,.2f}**")

# ------------------------------------------
# TAB 2: MONTE CARLO SIMULATOR
# ------------------------------------------
with tab2:
    st.header("Probability of Signal Flips")
    st.caption("Monte Carlo Simulator based on trailing 60-day historical asset volatility.")
    
    recent_returns = data.pct_change().tail(60)
    volatilities = recent_returns.std()
    
    p_spy, p_gld, p_btc = data["SPY"].iloc[-1], data["GLD"].iloc[-1], data["BTC-USD"].iloc[-1]
    ma_spy = data["SPY"].rolling(window=100).mean().iloc[-1]
    ma_gld = data["GLD"].rolling(window=200).mean().iloc[-1]
    donchian_high = data["BTC-USD"].rolling(window=20).max().iloc[-2]
    
    simulations = 10000
    np.random.seed(42)
    
    sim_returns_spy = np.random.normal(0, volatilities["SPY"], simulations)
    sim_returns_gld = np.random.normal(0, volatilities["GLD"], simulations)
    sim_returns_btc = np.random.normal(0, volatilities["BTC-USD"], simulations)
    
    sim_p_spy, sim_p_gld, sim_p_btc = p_spy * (1 + sim_returns_spy), p_gld * (1 + sim_returns_gld), p_btc * (1 + sim_returns_btc)
    
    spy_flips = (sim_p_spy <= ma_spy).sum() if spy_signal == 1 else (sim_p_spy > ma_spy).sum()
    gld_flips = (sim_p_gld <= ma_gld).sum() if gld_signal == 1 else (sim_p_gld > ma_gld).sum()
    
    if regime == "CYCLICAL_BEAR":
        btc_flips = 0
    else:
        btc_yesterday = data["BTC-USD"].iloc[-2]
        sig_btc_donchian = 1 if btc_yesterday >= donchian_high else 0
        btc_flips = (sim_p_btc < donchian_high).sum() if sig_btc_donchian == 1 else (sim_p_btc >= donchian_high).sum()
        
    prob_spy_flip = spy_flips / simulations
    prob_gld_flip = gld_flips / simulations
    prob_btc_flip = btc_flips / simulations
    prob_any_trade = 1 - ((1 - prob_spy_flip) * (1 - prob_gld_flip) * (1 - prob_btc_flip))
    
    st.metric("🚨 Probability of needing to trade tomorrow", f"{prob_any_trade:.2%}")
    
    if prob_any_trade > 0.40:
        st.error("💡 HIGH PROBABILITY: Keep an eye on the market close. A trade is likely.")
    elif 0.15 <= prob_any_trade <= 0.40:
        st.warning("⚠️ MODERATE PROBABILITY: Standard market drift could trigger a trade.")
    else:
        st.success("☕ LOW PROBABILITY: Structurally safe. Sleeping in looks highly viable.")
        
    st.write(f"• **SPY** Flip Chance: `{prob_spy_flip:.2%}`")
    st.write(f"• **GLD** Flip Chance: `{prob_gld_flip:.2%}`")
    st.write(f"• **BTC** Breakout Flip Chance: `{0.0 if regime == 'CYCLICAL_BEAR' else prob_btc_flip:.2%}`")

# ------------------------------------------
# TAB 3: BACKTEST PERFORMANCE DIAGNOSTICS
# ------------------------------------------
with tab3:
    st.header("Advanced Historical Performance Diagnosis")
    
    # Dynamic Date configuration
    col_d1, col_d2 = st.columns(2)
    bt_start = col_d1.text_input("Start Date:", "2017-01-01")
    bt_end = col_d2.text_input("End Date:", "2026-07-01")
    
    if st.button("🚀 Run Analysis Backtest"):
        with st.spinner("Processing deep historical series data..."):
            warmup_start = (pd.Timestamp(bt_start) - pd.DateOffset(days=365)).strftime("%Y-%m-%d")
            assets = ["SPY", "GLD", "BTC-USD"]
            bt_raw = yf.download(assets, start=warmup_start, end=bt_end)
            bt_data = bt_raw["Adj Close"] if "Adj Close" in bt_raw.columns.levels[0] else bt_raw["Close"]
            bt_data = bt_data.ffill().dropna()
            
            regimes = pd.Series([get_halving_regime(dt) for dt in bt_data.index], index=bt_data.index)
            
            # Reconstruct Strategy Dataframes
            strategy_returns = pd.DataFrame(index=bt_data.index)
            strategy_signals = pd.DataFrame(index=bt_data.index)
            
            # S1 SPY Momentum
            spy_ma = bt_data["SPY"].rolling(window=100).mean()
            spy_sig = pd.Series(np.where(bt_data["SPY"] > spy_ma, 1, 0), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S1_SPY_Momentum"] = spy_sig
            strategy_returns["S1_SPY_Momentum"] = (bt_data["SPY"].pct_change().fillna(0) * spy_sig) - (spy_sig.diff().abs().fillna(0) * 0.0002)
            
            # S1 BTC/GLD Rotation
            btc_p = bt_data["BTC-USD"].pct_change(60)
            gld_p = bt_data["GLD"].pct_change(60)
            rot_btc = np.where(regimes == "CYCLICAL_BEAR", 0, np.where(btc_p > gld_p, 1, 0))
            rot_gld = np.where(regimes == "CYCLICAL_BEAR", 1, np.where(gld_p >= btc_p, 1, 0))
            rot_btc = pd.Series(rot_btc, index=bt_data.index).shift(1).fillna(0)
            rot_gld = pd.Series(rot_gld, index=bt_data.index).shift(1).fillna(0)
            strategy_signals["Rotation_BTC"] = rot_btc
            strategy_signals["Rotation_GLD"] = rot_gld
            strategy_returns["S1_BTC_GLD_Rotation"] = (bt_data["BTC-USD"].pct_change().fillna(0) * rot_btc) + (bt_data["GLD"].pct_change().fillna(0) * rot_gld) - ((rot_btc.diff().abs().fillna(0) + rot_gld.diff().abs().fillna(0)) * 0.0012)
            
            # S1 Gold Inflation
            gld_ma = bt_data["GLD"].rolling(window=200).mean()
            gld_sig = pd.Series(np.where(bt_data["GLD"] > gld_ma, 1, 0), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S1_Gold_Inflation"] = gld_sig
            strategy_returns["S1_Gold_Inflation"] = (bt_data["GLD"].pct_change().fillna(0) * gld_sig) - (gld_sig.diff().abs().fillna(0) * 0.0004)
            
            # S3 BTC Donchian
            donchian_h = bt_data["BTC-USD"].rolling(window=20).max()
            donch_sig = np.where(regimes == "CYCLICAL_BEAR", 0, np.where(bt_data["BTC-USD"] >= donchian_h.shift(1), 1, 0))
            donch_sig = pd.Series(donch_sig, index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S3_BTC_Donchian"] = donch_sig
            strategy_returns["S3_BTC_Donchian"] = (bt_data["BTC-USD"].pct_change().fillna(0) * donch_sig) - (donch_sig.diff().abs().fillna(0) * 0.0012)
            
            # Truncate sets
            strategy_returns = strategy_returns.loc[bt_start:]
            strategy_signals = strategy_signals.loc[bt_start:]
            bt_data_trunc = bt_data.loc[bt_start:]
            regimes_trunc = regimes.loc[bt_start:]
            
            weights = {"S1_SPY_Momentum": 0.27, "S1_BTC_GLD_Rotation": 0.45, "S1_Gold_Inflation": 0.08, "S3_BTC_Donchian": 0.20}
            portfolio_returns = np.zeros(len(strategy_returns))
            for strat, weight in weights.items():
                portfolio_returns += strategy_returns[strat].values * weight
            
            portfolio_df = pd.DataFrame(portfolio_returns, index=strategy_returns.index, columns=["Returns"])
            
            # Benchmark Comparison
            spy_data = yf.download("SPY", start=bt_start, end=bt_end)
            spy_close = (spy_data["Adj Close"] if "Adj Close" in spy_data.columns else spy_data["Close"]).squeeze().reindex(strategy_returns.index).ffill()
            spy_returns = spy_close.pct_change().fillna(0)
            
            # Metric Math
            cum_returns = (1 + portfolio_df["Returns"]).cumprod()
            spy_cum = (1 + spy_returns).cumprod()
            n_days = len(portfolio_df)
            ann_return = (cum_returns.iloc[-1]) ** (252 / n_days) - 1
            ann_vol = portfolio_df["Returns"].std() * np.sqrt(252)
            sharpe = (ann_return - 0.04) / ann_vol if ann_vol != 0 else 0
            
            drawdowns = (cum_returns - cum_returns.cummax()) / cum_returns.cummax()
            max_drawdown = drawdowns.min()
            spy_drawdowns = (spy_cum - spy_cum.cummax()) / spy_cum.cummax()
            
            sub_drawdowns = pd.DataFrame(index=strategy_returns.index)
            for strat in weights.keys():
                s_cum = (1 + strategy_returns[strat]).cumprod()
                sub_drawdowns[strat] = (s_cum - s_cum.cummax()) / s_cum.cummax()
                
            alpha, beta = calculate_alpha_beta(portfolio_df["Returns"], spy_returns)
            
            # Display Core Performance Grid
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Ann. Return", f"{ann_return:.2%}")
            m2.metric("Sharpe Ratio", f"{sharpe:.2f}")
            m3.metric("Max Drawdown", f"{max_drawdown:.2%}")
            m4.metric("Alpha / Beta", f"{alpha:.1%} / {beta:.2f}")
            
            # Build Layout Matplotlib Plot
            fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 12), sharex=True, 
                                                     gridspec_kw={'height_ratios': [2.5, 1.2, 1.5, 1.2]})

            ax1.plot(cum_returns.index, cum_returns, label=f"Total Strategy Portfolio", color="#1f77b4", linewidth=2.5)
            ax1.plot(spy_cum.index, spy_cum, label="S&P 500 Hold (SPY)", color="#d62728", linestyle="--", alpha=0.6)
            ax1.fill_between(bt_data_trunc.index, cum_returns.min(), cum_returns.max(), where=(regimes_trunc == "CYCLICAL_BEAR"), color="orange", alpha=0.06, label="Cycle Bear Zone")
            ax1.set_yscale("log")
            ax1.legend(loc="upper left")
            ax1.grid(True, which="both", linestyle=":", alpha=0.4)
            ax1.set_ylabel("Growth (Log)")

            ax2.fill_between(drawdowns.index, drawdowns, 0, color="#1f77b4", alpha=0.25)
            ax2.plot(spy_drawdowns.index, spy_drawdowns, color="#d62728", linestyle=":", alpha=0.5)
            ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax2.set_ylabel("Net DD")

            ax3.plot(sub_drawdowns.index, sub_drawdowns["S1_SPY_Momentum"], label="SPY Mom", alpha=0.7)
            ax3.plot(sub_drawdowns.index, sub_drawdowns["S1_BTC_GLD_Rotation"], label="BTC/GLD Rot", alpha=0.7)
            ax3.plot(sub_drawdowns.index, sub_drawdowns["S3_BTC_Donchian"], label="BTC Donchian", alpha=0.7)
            ax3.legend(loc="lower left", ncol=3)
            ax3.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax3.set_ylabel("Sub-Strat DD")

            wt_spy = weights["S1_SPY_Momentum"] * strategy_signals["S1_SPY_Momentum"]
            wt_gld = (weights["S1_BTC_GLD_Rotation"] * strategy_signals["Rotation_GLD"]) + (weights["S1_Gold_Inflation"] * strategy_signals["S1_Gold_Inflation"])
            wt_btc = (weights["S1_BTC_GLD_Rotation"] * strategy_signals["Rotation_BTC"]) + (weights["S3_BTC_Donchian"] * strategy_signals["S3_BTC_Donchian"])
            wt_cash = 1.0 - (wt_spy + wt_gld + wt_btc)

            ax4.stackplot(strategy_signals.index, wt_spy, wt_btc, wt_gld, wt_cash, labels=['SPY', 'BTC', 'GLD', 'Cash'], colors=['#2ca02c', '#ff7f0e', '#d62728', '#7f7f7f'], alpha=0.75)
            ax4.set_ylim(0, 1.0)
            ax4.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            ax4.set_ylabel("Exposure")

            plt.tight_layout()
            st.pyplot(fig)