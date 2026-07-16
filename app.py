import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import time
import requests
import json

# Set page configuration for mobile layout
st.set_page_config(page_title="4-Part Strategy Portal", page_icon="📊", layout="wide")

# ==========================================
# ⚙️ EXTERNAL PUSH NOTIFICATION SYSTEM
# ==========================================
# To receive alerts on your phone, get a free Access Token from Pushbullet.com
# Paste it here, or save it securely as a Streamlit Secret.
PUSHBULLET_ACCESS_TOKEN = st.sidebar.text_input("Pushbullet Access Token", type="password", value="")
ALERT_THRESHOLD_PCT = st.sidebar.slider("Notification Target Threshold (%)", 0.5, 5.0, 2.0, 0.5)
COOLDOWN_SECONDS = st.sidebar.number_input("Alert Cooldown Period (Seconds)", min_value=10, value=300)

def send_mobile_push(title, body):
    """Sends a native push notification straight to your connected smartphone devices."""
    if not PUSHBULLET_ACCESS_TOKEN:
        return False
    
    # Check cooldown boundary to prevent notifications from spamming on refreshes
    current_time = time.time()
    last_alert_time = st.session_state.get('last_alert_time', 0)
    
    if (current_time - last_alert_time) < COOLDOWN_SECONDS:
        return False # Suppress due to active cooldown ballast
        
    try:
        msg = {"type": "note", "title": title, "body": body}
        headers = {"Authorization": "Bearer " + PUSHBULLET_ACCESS_TOKEN, "Content-Type": "application/json"}
        response = requests.post('https://api.pushbullet.com/v2/pushes', data=json.dumps(msg), headers=headers)
        if response.status_code == 200:
            st.session_state['last_alert_time'] = current_time
            return True
    except Exception:
        pass
    return False

# Initialize local dummy trade log if it doesn't exist in session state
if 'trade_log' not in st.session_state:
    st.session_state['trade_log'] = pd.DataFrame([
        {"Timestamp": "2026-03-12 14:30", "Asset": "BTC-USD", "Type": "BUY", "Execution Price": 91250.00, "Size/Value": "$4,500.00"},
        {"Timestamp": "2026-04-05 09:15", "Asset": "SPY", "Type": "SELL", "Execution Price": 512.40, "Size/Value": "$2,700.00"},
        {"Timestamp": "2026-05-20 16:00", "Asset": "GLD", "Type": "BUY", "Execution Price": 224.15, "Size/Value": "$800.00"},
    ])

# ==========================================
# 🗓️ CORE LOGIC & REGIME RULES
# ==========================================
HALVING_DATES = [
    pd.Timestamp("2012-11-28"), pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"), pd.Timestamp("2024-04-20"),
    pd.Timestamp("2028-04-17")
]

def get_halving_regime(date):
    past_halvings = [h for h in HALVING_DATES if h <= date]
    if not past_halvings: return "UNKNOWN"
    last_halving = max(past_halvings)
    days_since = (date - last_halving).days
    return "BULL_EXPANSION" if days_since <= 480 else "CYCLICAL_BEAR" if days_since <= 860 else "ACCUMULATION"

def calculate_alpha_beta(strategy_ret, market_ret, rf=0.04):
    s_ret, m_ret = pd.Series(strategy_ret).squeeze(), pd.Series(market_ret).squeeze()
    df = pd.DataFrame({'Strategy': s_ret, 'Market': m_ret}).dropna()
    if df.empty: return 0.0, 0.0
    cov_matrix = np.cov(df['Strategy'], df['Market'])
    beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix.ndim > 1 and cov_matrix[1, 1] != 0 else 0
    ann_strat_ret = (1 + df['Strategy']).prod() ** (252 / len(df)) - 1
    ann_market_ret = (1 + df['Market']).prod() ** (252 / len(df)) - 1
    return ann_strat_ret - (rf + beta * (ann_market_ret - rf)), beta

@st.cache_data(ttl=3600)
def fetch_live_data():
    assets = ["SPY", "GLD", "BTC-USD"]
    raw_data = yf.download(assets, period="1y")
    return (raw_data["Adj Close"] if "Adj Close" in raw_data.columns.levels[0] else raw_data["Close"]).ffill().dropna()

# ==========================================
# STREAMLIT UI LAYOUT
# ==========================================
st.title("🎛️ Advanced Strategy & Metrics Portal")
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Live Signals", "🔮 Probability Simulator", "📈 Backtest Performance", "📝 Past Trade Log"])

data = fetch_live_data()
latest_date = data.index[-1]
regime = get_halving_regime(latest_date)

# Extraction of structural levels for indicators
spy_price, spy_ma = data["SPY"].iloc[-1], data["SPY"].rolling(window=100).mean().iloc[-1]
gld_price, gld_ma = data["GLD"].iloc[-1], data["GLD"].rolling(window=200).mean().iloc[-1]
btc_price = data["BTC-USD"].iloc[-1]
donchian_high_prior = data["BTC-USD"].rolling(window=20).max().iloc[-3]
btc_yesterday = data["BTC-USD"].iloc[-2]

# ------------------------------------------
# TAB 1: LIVE SIGNALS & ORDERS MATRIX
# ------------------------------------------
with tab1:
    st.header("Live Target Allocations")
    st.caption(f"Latest Timestamp (UTC): {latest_date.strftime('%Y-%m-%d %H:%M')} | Cycle Regime: **{regime}**")
    
    spy_signal = 1 if spy_price > spy_ma else 0
    btc_perf, gld_perf = data["BTC-USD"].pct_change(60).iloc[-1], data["GLD"].pct_change(60).iloc[-1]
    
    if regime == "CYCLICAL_BEAR":
        rot_signal_btc, rot_signal_gld, donchian_signal = 0, 1, 0
    else:
        rot_signal_btc = 1 if btc_perf > gld_perf else 0
        rot_signal_gld = 1 if gld_perf >= btc_perf else 0
        donchian_signal = 1 if btc_yesterday >= donchian_high_prior else 0

    gld_signal = 1 if gld_price > gld_ma else 0

    target_spy = 0.27 * spy_signal
    target_btc = (0.45 * rot_signal_btc) + (0.20 * donchian_signal)
    target_gld = (0.45 * rot_signal_gld) + (0.08 * gld_signal)
    target_cash = 1.0 - (target_spy + target_btc + target_gld)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🇺🇸 SPY Weight", f"{target_spy:.1%}")
    c2.metric("🪙 GLD Weight", f"{target_gld:.1%}")
    c3.metric("🧡 BTC Weight", f"{target_btc:.1%}")
    c4.metric("💵 Cash Ballast", f"{target_cash:.1%}")
    
    st.subheader("🎯 Current Prices vs Target Boundaries")
    
    # Matrix showing exact distance to structural levels
    target_metrics = [
        {"Asset": "SPY (100-Day MA)", "Current Price": f"${spy_price:.2f}", "Target Setup Price": f"${spy_ma:.2f}", "Distance to Target": (spy_ma - spy_price) / spy_price},
        {"Asset": "GLD (200-Day MA)", "Current Price": f"${gld_price:.2f}", "Target Setup Price": f"${gld_ma:.2f}", "Distance to Target": (gld_ma - gld_price) / gld_price},
        {"Asset": "BTC-USD (Donchian High)", "Current Price": f"${btc_price:.2f}", "Target Setup Price": f"${donchian_high_prior:.2f}", "Distance to Target": (donchian_high_prior - btc_price) / btc_price if regime != "CYCLICAL_BEAR" else 0.0}
    ]
    
    df_targets = pd.DataFrame(target_metrics)
    df_targets["Distance to Target"] = df_targets["Distance to Target"].map(lambda x: f"{x:+.2%}")
    st.table(df_targets)

    # Automated check for background Push Alerts
    alert_triggered = False
    alert_details = []
    for item in target_metrics:
        # Check absolute difference percentage
        raw_dist = abs((float(item["Target Setup Price"].replace('$','')) - float(item["Current Price"].replace('$',''))) / float(item["Current Price"].replace('$',''))) * 100
        if raw_dist <= ALERT_THRESHOLD_PCT:
            alert_triggered = True
            alert_details.append(f"{item['Asset']} is {raw_dist:.2f}% away from target boundary.")

    if alert_triggered and PUSHBULLET_ACCESS_TOKEN:
        body_text = "\n".join(alert_details)
        dispatched = send_mobile_push("🚨 Strategy Proximity Alert", body_text)
        if dispatched:
            st.success("📱 Live notification pushed to your smartphone successfully.")

    st.divider()
    
    st.subheader("🛠️ On-the-Go Trade Generator")
    with st.expander("Calculate Execution Orders"):
        total_val = st.number_input("Portfolio Net Asset Value (NAV) in USD:", min_value=0.0, value=10000.0, step=1000.0)
        col_s, col_g, col_b = st.columns(3)
        curr_spy = col_s.number_input("Current SPY Value ($)", min_value=0.0, value=0.0)
        curr_gld = col_g.number_input("Current GLD Value ($)", min_value=0.0, value=0.0)
        curr_btc = col_b.number_input("Current BTC Value ($)", min_value=0.0, value=0.0)
        
        diff_spy = (total_val * target_spy) - curr_spy
        diff_gld = (total_val * target_gld) - curr_gld
        diff_btc = (total_val * target_btc) - curr_btc
        
        st.markdown("### 📝 Live Execution Orders")
        for asset, diff in [("SPY", diff_spy), ("GLD", diff_gld), ("BTC", diff_btc)]:
            if abs(diff) < 10.0: st.write(f"• **{asset}**: ⚪ Balanced (No Action)")
            elif diff > 0: st.success(f"• **{asset}**: 🟢 BUY **${diff:,.2f}**")
            else: st.error(f"• **{asset}**: 🔴 SELL **${abs(diff):,.2f}**")

# ------------------------------------------
# TAB 2: MONTE CARLO SIMULATOR
# ------------------------------------------
with tab2:
    st.header("Probability of Signal Flips")
    recent_returns = data.pct_change().tail(60)
    volatilities = recent_returns.std()
    
    simulations = 10000
    np.random.seed(42)
    sim_returns_spy = np.random.normal(0, volatilities["SPY"], simulations)
    sim_returns_gld = np.random.normal(0, volatilities["GLD"], simulations)
    sim_returns_btc = np.random.normal(0, volatilities["BTC-USD"], simulations)
    
    sim_p_spy, sim_p_gld, sim_p_btc = spy_price * (1 + sim_returns_spy), gld_price * (1 + sim_returns_gld), btc_price * (1 + sim_returns_btc)
    
    spy_flips = (sim_p_spy <= spy_ma).sum() if spy_signal == 1 else (sim_p_spy > spy_ma).sum()
    gld_flips = (sim_p_gld <= gld_ma).sum() if gld_signal == 1 else (sim_p_gld > gld_ma).sum()
    
    if regime == "CYCLICAL_BEAR": btc_flips = 0
    else:
        sig_btc_donchian = 1 if btc_yesterday >= donchian_high_prior else 0
        btc_flips = (sim_p_btc < donchian_high_prior).sum() if sig_btc_donchian == 1 else (sim_p_btc >= donchian_high_prior).sum()
        
    prob_spy_flip = spy_flips / simulations
    prob_gld_flip = gld_flips / simulations
    prob_btc_flip = btc_flips / simulations
    prob_any_trade = 1 - ((1 - prob_spy_flip) * (1 - prob_gld_flip) * (1 - prob_btc_flip))
    
    st.metric("🚨 Probability of needing to trade tomorrow", f"{prob_any_trade:.2%}")
    if prob_any_trade > 0.40: st.error("💡 HIGH PROBABILITY: Keep an eye on market close.")
    elif 0.15 <= prob_any_trade <= 0.40: st.warning("⚠️ MODERATE PROBABILITY: Drift could trigger a signal change.")
    else: st.success("☕ LOW PROBABILITY: Positions structurally safe.")

# ------------------------------------------
# TAB 3: BACKTEST PERFORMANCE DIAGNOSTICS
# ------------------------------------------
with tab3:
    st.header("Advanced Historical Backtest")
    col_d1, col_d2 = st.columns(2)
    bt_start = col_d1.text_input("Start Date:", "2017-01-01")
    bt_end = col_d2.text_input("End Date:", "2026-07-01")
    
    if st.button("🚀 Run Analysis Backtest"):
        with st.spinner("Processing deep backtest series..."):
            warmup = (pd.Timestamp(bt_start) - pd.DateOffset(days=365)).strftime("%Y-%m-%d")
            bt_raw = yf.download(["SPY", "GLD", "BTC-USD"], start=warmup, end=bt_end)
            bt_data = (bt_raw["Adj Close"] if "Adj Close" in bt_raw.columns.levels[0] else bt_raw["Close"]).ffill().dropna()
            
            regimes_bt = pd.Series([get_halving_regime(dt) for dt in bt_data.index], index=bt_data.index)
            strategy_returns = pd.DataFrame(index=bt_data.index)
            strategy_signals = pd.DataFrame(index=bt_data.index)
            
            # S1 SPY Mom
            s_ma = bt_data["SPY"].rolling(window=100).mean()
            spy_sig = pd.Series(np.where(bt_data["SPY"] > s_ma, 1, 0), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S1_SPY_Momentum"] = spy_sig
            strategy_returns["S1_SPY_Momentum"] = (bt_data["SPY"].pct_change().fillna(0) * spy_sig) - (spy_sig.diff().abs().fillna(0) * 0.0002)
            
            # S1 BTC/GLD Rot
            btc_p, gld_p = bt_data["BTC-USD"].pct_change(60), bt_data["GLD"].pct_change(60)
            rot_b = pd.Series(np.where(regimes_bt == "CYCLICAL_BEAR", 0, np.where(btc_p > gld_p, 1, 0)), index=bt_data.index).shift(1).fillna(0)
            rot_g = pd.Series(np.where(regimes_bt == "CYCLICAL_BEAR", 1, np.where(gld_p >= btc_p, 1, 0)), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["Rotation_BTC"] = rot_b
            strategy_signals["Rotation_GLD"] = rot_g
            strategy_returns["S1_BTC_GLD_Rotation"] = (bt_data["BTC-USD"].pct_change().fillna(0) * rot_b) + (bt_data["GLD"].pct_change().fillna(0) * rot_g) - ((rot_b.diff().abs().fillna(0) + rot_g.diff().abs().fillna(0)) * 0.0012)
            
            # S1 Gold Inflation
            g_ma = bt_data["GLD"].rolling(window=200).mean()
            gld_sig = pd.Series(np.where(bt_data["GLD"] > g_ma, 1, 0), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S1_Gold_Inflation"] = gld_sig
            strategy_returns["S1_Gold_Inflation"] = (bt_data["GLD"].pct_change().fillna(0) * gld_sig) - (gld_sig.diff().abs().fillna(0) * 0.0004)
            
            # S3 BTC Donchian
            d_h = bt_data["BTC-USD"].rolling(window=20).max()
            donch_sig = pd.Series(np.where(regimes_bt == "CYCLICAL_BEAR", 0, np.where(bt_data["BTC-USD"] >= d_h.shift(1), 1, 0)), index=bt_data.index).shift(1).fillna(0)
            strategy_signals["S3_BTC_Donchian"] = donch_sig
            strategy_returns["S3_BTC_Donchian"] = (bt_data["BTC-USD"].pct_change().fillna(0) * donch_sig) - (donch_sig.diff().abs().fillna(0) * 0.0012)
            
            strategy_returns = strategy_returns.loc[bt_start:]
            strategy_signals = strategy_signals.loc[bt_start:]
            
            weights = {"S1_SPY_Momentum": 0.27, "S1_BTC_GLD_Rotation": 0.45, "S1_Gold_Inflation": 0.08, "S3_BTC_Donchian": 0.20}
            portfolio_returns = np.zeros(len(strategy_returns))
            for strat, w in weights.items(): portfolio_returns += strategy_returns[strat].values * w
            
            portfolio_df = pd.DataFrame(portfolio_returns, index=strategy_returns.index, columns=["Returns"])
            spy_data = yf.download("SPY", start=bt_start, end=bt_end)
            spy_close = (spy_data["Adj Close"] if "Adj Close" in spy_data.columns else spy_data["Close"]).squeeze().reindex(strategy_returns.index).ffill()
            spy_rets = spy_close.pct_change().fillna(0)
            
            cum_returns = (1 + portfolio_df["Returns"]).cumprod()
            spy_cum = (1 + spy_rets).cumprod()
            ann_return = cum_returns.iloc[-1] ** (252 / len(portfolio_df)) - 1
            ann_vol = portfolio_df["Returns"].std() * np.sqrt(252)
            sharpe = (ann_return - 0.04) / ann_vol if ann_vol != 0 else 0
            drawdowns = (cum_returns - cum_returns.cummax()) / cum_returns.cummax()
            max_drawdown = drawdowns.min()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Ann. Return", f"{ann_return:.2%}")
            m2.metric("Sharpe Ratio", f"{sharpe:.2f}")
            m3.metric("Max Drawdown", f"{max_drawdown:.2%}")
            
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(cum_returns.index, cum_returns, label="Strategy Portfolio")
            ax.plot(spy_cum.index, spy_cum, label="S&P 500 Hold", linestyle="--", alpha=0.5)
            ax.set_yscale("log")
            ax.legend()
            st.pyplot(fig)

# ------------------------------------------
# TAB 4: HISTORICAL PAST TRADE LOG
# ------------------------------------------
with tab4:
    st.header("Executed Trade Records")
    st.caption("Historical engine changes and manual executions tracked over runtime.")
    
    # Input container to manually log additions on the go via smartphone
    with st.expander("➕ Log New Trade Executed manually"):
        col1, col2, col3 = st.columns(3)
        t_asset = col1.selectbox("Asset Tracked", ["BTC-USD", "SPY", "GLD"])
        t_type = col2.selectbox("Order Type", ["BUY", "SELL"])
        t_price = col3.number_input("Execution Price ($)", min_value=0.0, step=0.01)
        t_size = st.text_input("Total Value Allocation ($ Amount or Size traded)", "$1,000.00")
        
        if st.button("Commit Trade Record"):
            new_trade = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Asset": t_asset,
                "Type": t_type,
                "Execution Price": t_price,
                "Size/Value": t_size
            }
            st.session_state['trade_log'] = pd.concat([pd.DataFrame([new_trade]), st.session_state['trade_log']], ignore_index=True)
            st.success("Trade entry committed directly to local log.")
            
    # Display log matrix
    st.dataframe(st.session_state['trade_log'], use_container_width=True)