import streamlit as st

import pandas as pd
import numpy as np
from io import BytesIO
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════
st.set_page_config(
    page_title="FusionCast - Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════════
st.markdown("""
<style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header ── */
    .main-header {
        background: linear-gradient(135deg, #6C63FF 0%, #4834d4 50%, #30336b 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(108, 99, 255, 0.25);
    }
    .main-header h1 {
        color: #fff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.8);
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* ── KPI Cards ── */
    .kpi-card {
        background: linear-gradient(135deg, #1A1C23 0%, #22252D 100%);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(108, 99, 255, 0.2);
    }
    .kpi-label {
        color: #9DA3B4;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        color: #FAFAFA;
        font-size: 1.7rem;
        font-weight: 700;
    }

    /* ── Risk Badges ── */
    .risk-high {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
        color: #fff;
        padding: 0.5rem 1.2rem;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
        animation: pulse-red 2s infinite;
    }
    .risk-medium {
        background: linear-gradient(135deg, #f39c12, #e67e22);
        color: #fff;
        padding: 0.5rem 1.2rem;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
    .risk-low {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: #fff;
        padding: 0.5rem 1.2rem;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }

    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 0 0 rgba(231, 76, 60, 0.5); }
        50% { box-shadow: 0 0 20px 5px rgba(231, 76, 60, 0.3); }
    }

    /* ── Section Headers ── */
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #FAFAFA;
        border-left: 4px solid #6C63FF;
        padding-left: 12px;
        margin: 1.5rem 0 1rem 0;
    }

    /* ── Recommendation Box ── */
    .recommendation-box {
        background: linear-gradient(135deg, #1a1c23 0%, #22252D 100%);
        border: 1px solid rgba(108, 99, 255, 0.3);
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        margin: 1rem 0;
    }
    .recommendation-box h4 {
        color: #6C63FF;
        margin: 0 0 0.5rem 0;
    }
    .recommendation-box p {
        color: #C8CCD8;
        margin: 0;
        line-height: 1.6;
    }

    /* ── Stock Gauge ── */
    .stock-bar-container {
        background: #1A1C23;
        border-radius: 10px;
        height: 14px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .stock-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.8s ease;
    }

    /* ── Info Cards ── */
    .info-card {
        background: #1A1C23;
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }

    /* ── Hide Streamlit defaults ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12141A 0%, #0E1117 100%);
    }

    /* ── Divider ── */
    .fancy-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #6C63FF, transparent);
        border: none;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1>📦 FusionCast</h1>
    <p>AI-Powered Multi-Product Demand Forecasting &amp; Inventory Intelligence</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    forecast_days = st.selectbox(
        "📅 Forecast Horizon",
        [7, 14, 30],
        index=1,
        help="Number of days to forecast into the future"
    )

    safety_percent = st.slider(
        "🛡️ Safety Stock %",
        min_value=5, max_value=30, value=15,
        help="Extra buffer stock to maintain above forecast demand"
    )

    st.markdown("---")
    st.markdown("### 📂 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Drag and drop file here",
        type=["csv"],
        help="Upload a CSV with columns: date, product, sales, current_stock"
    )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#555; font-size:0.75rem;'>"
        "FusionCast v2.0 · Built with LSTM<br/>College Project © 2024"
        "</div>",
        unsafe_allow_html=True
    )


# ═══════════════════════════════════════════
# CACHED MODEL TRAINING
# ═══════════════════════════════════════════
@st.cache_resource(show_spinner="🧠 Training LSTM model...")
def train_model(sales_values, window=14, _version="v10"):
    """Train LSTM model with caching."""

    # Smooth daily sales with 7-day rolling average to remove noise
    kernel = np.ones(7) / 7
    sales_smooth = np.convolve(sales_values, kernel, mode='valid')

    scaler = MinMaxScaler()
    sales_scaled = scaler.fit_transform(sales_smooth.reshape(-1, 1))

    X, y = [], []
    for i in range(len(sales_scaled) - window):
        X.append(sales_scaled[i:i + window])
        y.append(sales_scaled[i + window])

    X, y = np.array(X), np.array(y)

    # ── LSTM Architecture ──
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        LSTM(64, input_shape=(window, 1)),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

    model.fit(
        X, y,
        epochs=200,
        batch_size=16,
        verbose=0
    )

    # Evaluate on last 50 samples
    X_eval = X[-50:]
    y_eval = y[-50:]

    return model, scaler, X_eval, y_eval


def generate_forecast(model, scaler, sales_scaled, window, days):
    """Generate multi-step forecast."""
    last_window = sales_scaled[-window:]
    preds = []
    current_input = last_window.copy()

    for _ in range(days):
        pred = model.predict(current_input.reshape(1, window, 1), verbose=0)
        preds.append(pred[0][0])
        current_input = np.append(current_input[1:], pred)

    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1))
    return preds


# ═══════════════════════════════════════════
# MAIN APP LOGIC
# ═══════════════════════════════════════════
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df["date"] = pd.to_datetime(df["date"])

    products = df["product"].unique()

    # ── Product selector ──
    selected_product = st.selectbox(
        "🏷️ Select Product",
        products,
        help="Choose which product to analyze"
    )

    product_df = df[df["product"] == selected_product].sort_values("date")

    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Train Model (cached) ──
    WINDOW = 14
    sales = product_df["sales"].values.astype(float)

    model, scaler, X_test, y_test = train_model(sales, WINDOW)

    # ── Forecast ──
    kernel = np.ones(7) / 7
    sales_smooth = np.convolve(sales, kernel, mode='valid')
    sales_scaled = scaler.transform(sales_smooth.reshape(-1, 1))
    preds = generate_forecast(model, scaler, sales_scaled, WINDOW, forecast_days)
    total_forecast = int(np.sum(preds))

    # ── Business Logic ──
    latest_stock = int(product_df["current_stock"].iloc[-1])
    safety = int(total_forecast * (safety_percent / 100))
    reorder = total_forecast + safety

    if reorder > 0:
        stock_ratio = latest_stock / reorder
    else:
        stock_ratio = 1.0

    if stock_ratio < 0.5:
        risk = "HIGH"
        risk_class = "risk-high"
        risk_icon = "🔴"
    elif stock_ratio < 1:
        risk = "MEDIUM"
        risk_class = "risk-medium"
        risk_icon = "🟡"
    else:
        risk = "LOW"
        risk_class = "risk-low"
        risk_icon = "🟢"

    # ── Metrics ──
    test_preds = model.predict(X_test, verbose=0)
    y_test_inv = scaler.inverse_transform(y_test)
    test_preds_inv = scaler.inverse_transform(test_preds)

    rmse = float(np.sqrt(np.mean((y_test_inv - test_preds_inv) ** 2)))
    mae = float(mean_absolute_error(y_test_inv, test_preds_inv))
    r2 = max(0.0, float(r2_score(y_test_inv, test_preds_inv)))
    mape = float(np.mean(np.abs((y_test_inv - test_preds_inv) / (y_test_inv + 1e-8))) * 100)

    # Average daily demand (including safety buffer)
    avg_daily_demand = reorder / forecast_days if forecast_days > 0 else 1
    days_until_stockout = int(latest_stock / avg_daily_demand) if avg_daily_demand > 0 else 999

    # ═══════════════════════════════════════════
    # KPI CARDS ROW
    # ═══════════════════════════════════════════
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">📈 Forecast Demand</div>
            <div class="kpi-value">{total_forecast:,}</div>
            <div style="color:#6C63FF; font-size:0.8rem;">{forecast_days}-day total</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">📦 Reorder Level</div>
            <div class="kpi-value">{reorder:,}</div>
            <div style="color:#6C63FF; font-size:0.8rem;">incl. {safety_percent}% safety</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">🏬 Current Stock</div>
            <div class="kpi-value">{latest_stock:,}</div>
            <div style="color:#6C63FF; font-size:0.8rem;">last recorded</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">⚠️ Risk Level</div>
            <div style="margin-top:0.3rem;">
                <span class="{risk_class}">{risk_icon} {risk} RISK</span>
            </div>
            <div style="color:#9DA3B4; font-size:0.75rem; margin-top:0.4rem;">
                stock covers {stock_ratio:.0%} of demand
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Second row: Extra KPIs ──
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">📊 RMSE</div>
            <div class="kpi-value">{rmse:.1f}</div>
            <div style="color:#9DA3B4; font-size:0.75rem;">prediction error</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">📉 MAE</div>
            <div class="kpi-value">{mae:.1f}</div>
            <div style="color:#9DA3B4; font-size:0.75rem;">avg absolute error</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        r2_color = "#2ecc71" if r2 > 0.7 else ("#f39c12" if r2 > 0.4 else "#e74c3c")
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">🎯 R² Score</div>
            <div class="kpi-value" style="color:{r2_color};">{r2:.3f}</div>
            <div style="color:#9DA3B4; font-size:0.75rem;">model fit quality</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        stockout_color = "#e74c3c" if days_until_stockout < 3 else ("#f39c12" if days_until_stockout < 7 else "#2ecc71")
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">⏳ Stockout In</div>
            <div class="kpi-value" style="color:{stockout_color};">~{days_until_stockout} days</div>
            <div style="color:#9DA3B4; font-size:0.75rem;">estimated depletion</div>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════
    # STOCK HEALTH BAR
    # ═══════════════════════════════════════════
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    stock_pct = min(stock_ratio * 100, 100)
    bar_color = "#e74c3c" if stock_ratio < 0.5 else ("#f39c12" if stock_ratio < 1 else "#2ecc71")

    st.markdown(f"""
    <div class="section-header">🩺 Stock Health</div>
    <div style="display:flex; justify-content:space-between; font-size:0.85rem; color:#9DA3B4;">
        <span>Current: {latest_stock:,} units</span>
        <span>Needed: {total_forecast:,} units</span>
    </div>
    <div class="stock-bar-container">
        <div class="stock-bar-fill" style="width:{stock_pct:.1f}%; background: {bar_color};"></div>
    </div>
    <div style="font-size:0.8rem; color:#9DA3B4; text-align:center;">
        Stock covers <strong style="color:{bar_color};">{stock_pct:.1f}%</strong> of forecasted demand
    </div>
    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════
    # INVENTORY RECOMMENDATION
    # ═══════════════════════════════════════════
    shortfall = max(0, reorder - latest_stock)

    if risk == "HIGH":
        rec_emoji = "🚨"
        rec_title = "URGENT: Immediate Restock Required"
        rec_text = (
            f"Product <strong>{selected_product}</strong> has critically low stock. "
            f"Current stock ({latest_stock:,} units) covers only <strong>{stock_pct:.1f}%</strong> of the "
            f"forecasted demand ({total_forecast:,} units over {forecast_days} days). "
            f"<br/><br/>📋 <strong>Action:</strong> Order at least <strong>{shortfall:,} units</strong> immediately "
            f"to meet demand with {safety_percent}% safety buffer. "
            f"Stock will deplete in approximately <strong>{days_until_stockout} days</strong>."
        )
    elif risk == "MEDIUM":
        rec_emoji = "⚡"
        rec_title = "Attention: Restock Recommended Soon"
        rec_text = (
            f"Product <strong>{selected_product}</strong> has moderate stock levels. "
            f"Current stock covers {stock_pct:.1f}% of expected demand. "
            f"<br/><br/>📋 <strong>Action:</strong> Plan to order <strong>{shortfall:,} units</strong> "
            f"within the next few days to avoid stockout risk."
        )
    else:
        rec_emoji = "✅"
        rec_title = "Stock Levels Healthy"
        rec_text = (
            f"Product <strong>{selected_product}</strong> has sufficient stock to meet the "
            f"forecasted demand for the next {forecast_days} days. No immediate action required."
        )

    st.markdown(f"""
    <div class="recommendation-box">
        <h4>{rec_emoji} {rec_title}</h4>
        <p>{rec_text}</p>
    </div>
    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════
    # FORECAST CHART (Plotly)
    # ═══════════════════════════════════════════
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">📈 Forecast Visualization</div>', unsafe_allow_html=True)

    future_dates = pd.date_range(
        start=product_df["date"].iloc[-1] + pd.Timedelta(days=1),
        periods=forecast_days
    )

    fig = go.Figure()

    # Historical sales
    fig.add_trace(go.Scatter(
        x=product_df["date"],
        y=product_df["sales"],
        mode="lines",
        name="Historical Sales",
        line=dict(color="#6C63FF", width=2),
        hovertemplate="Date: %{x}<br>Sales: %{y}<extra></extra>"
    ))

    # Forecast line
    preds_flat = preds.flatten()
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=preds_flat,
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#FF6B6B", width=2.5, dash="dash"),
        marker=dict(size=5, color="#FF6B6B"),
        hovertemplate="Date: %{x}<br>Forecast: %{y:.0f}<extra></extra>"
    ))

    # Confidence band (±10%)
    fig.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(preds_flat * 1.1) + list((preds_flat * 0.9)[::-1]),
        fill="toself",
        fillcolor="rgba(255, 107, 107, 0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Confidence Band (±10%)",
        hoverinfo="skip"
    ))

    # Vertical split line (using shape to avoid Plotly type issues)
    split_date = str(product_df["date"].iloc[-1])
    fig.add_shape(
        type="line",
        x0=split_date, x1=split_date,
        y0=0, y1=1,
        yref="paper",
        line=dict(color="#555", dash="dot", width=1)
    )
    fig.add_annotation(
        x=split_date,
        y=1.05,
        yref="paper",
        text="Forecast Starts",
        showarrow=False,
        font=dict(color="#888", size=11)
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=450,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12)
        ),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            title=None
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            title="Sales (units)"
        ),
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ═══════════════════════════════════════════
    # DAY-BY-DAY FORECAST TABLE
    # ═══════════════════════════════════════════
    st.markdown('<div class="section-header">📋 Day-by-Day Forecast</div>', unsafe_allow_html=True)

    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Day": [f"Day {i+1}" for i in range(forecast_days)],
        "Predicted Sales": [int(p) for p in preds_flat],
        "Cumulative Demand": [int(np.sum(preds_flat[:i+1])) for i in range(forecast_days)]
    })

    # Add running stock column
    running_stock = []
    current = latest_stock
    for p in preds_flat:
        current = max(0, current - int(p))
        running_stock.append(current)
    forecast_df["Remaining Stock"] = running_stock

    st.dataframe(
        forecast_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Date": st.column_config.TextColumn("📅 Date"),
            "Day": st.column_config.TextColumn("📆 Day"),
            "Predicted Sales": st.column_config.NumberColumn("📈 Predicted Sales", format="%d units"),
            "Cumulative Demand": st.column_config.NumberColumn("📊 Cumulative Demand", format="%d units"),
            "Remaining Stock": st.column_config.ProgressColumn(
                "🏬 Remaining Stock",
                min_value=0,
                max_value=max(latest_stock, 1),
                format="%d units"
            )
        }
    )

    # ── Portfolio Forecast Report (All Products) ──
    report_rows = []
    for prod in products:
        prod_data = df[df["product"] == prod].sort_values("date")
        prod_sales = prod_data["sales"].values.astype(float)

        p_model, p_scaler, _, _ = train_model(prod_sales, WINDOW)

        p_kernel = np.ones(7) / 7
        p_smooth = np.convolve(prod_sales, p_kernel, mode='valid')
        p_sales_scaled = p_scaler.transform(p_smooth.reshape(-1, 1))
        p_preds = generate_forecast(p_model, p_scaler, p_sales_scaled, WINDOW, forecast_days)
        p_total = int(np.sum(p_preds))

        p_stock = int(prod_data["current_stock"].iloc[-1])
        p_safety = int(p_total * (safety_percent / 100))
        p_reorder = p_total + p_safety

        if p_reorder > 0:
            p_ratio = p_stock / p_reorder
        else:
            p_ratio = 1.0

        if p_ratio < 0.5:
            p_risk = "HIGH"
        elif p_ratio < 1:
            p_risk = "MEDIUM"
        else:
            p_risk = "LOW"

        report_rows.append({
            "Product": prod,
            "Forecast Demand": p_total,
            "Current Stock": p_stock,
            "Reorder Level": p_reorder,
            "Risk Level": p_risk
        })

    report_df = pd.DataFrame(report_rows)

    if st.button("📥 Download Portfolio Forecast Report"):
        # Save Excel file to Downloads folder
        import os
        downloads_folder = os.path.join(os.path.expanduser("~"), "Downloads")
        save_path = os.path.join(downloads_folder, "fusioncast_forecast_report.xlsx")
        report_df.to_excel(save_path, index=False, sheet_name="Forecast Report", engine="openpyxl")
        st.success(f"✅ Report saved to: **{save_path}**")
        st.dataframe(report_df, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════
    # PRODUCT STATISTICS
    # ═══════════════════════════════════════════
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">📊 Product Statistics</div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)

    avg_sales = product_df["sales"].mean()
    min_sales = product_df["sales"].min()
    max_sales = product_df["sales"].max()
    std_sales = product_df["sales"].std()

    # Trend: compare last 30 days avg vs previous 30 days avg
    if len(product_df) >= 60:
        recent = product_df["sales"].iloc[-30:].mean()
        older  = product_df["sales"].iloc[-60:-30].mean()
        trend_pct = ((recent - older) / older) * 100
        trend_label = f"↑ {trend_pct:.1f}%" if trend_pct > 0 else f"↓ {abs(trend_pct):.1f}%"
        trend_color = "#2ecc71" if trend_pct > 0 else "#e74c3c"
    else:
        trend_label = "N/A"
        trend_color = "#9DA3B4"

    with s1:
        st.markdown(f"""
        <div class="info-card">
            <div style="color:#9DA3B4; font-size:0.75rem; text-transform:uppercase;">Avg Daily Sales</div>
            <div style="color:#fff; font-size:1.3rem; font-weight:700;">{avg_sales:.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with s2:
        st.markdown(f"""
        <div class="info-card">
            <div style="color:#9DA3B4; font-size:0.75rem; text-transform:uppercase;">Min / Max</div>
            <div style="color:#fff; font-size:1.3rem; font-weight:700;">{min_sales:.0f} – {max_sales:.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    with s3:
        st.markdown(f"""
        <div class="info-card">
            <div style="color:#9DA3B4; font-size:0.75rem; text-transform:uppercase;">Std Deviation</div>
            <div style="color:#fff; font-size:1.3rem; font-weight:700;">{std_sales:.1f}</div>
        </div>
        """, unsafe_allow_html=True)

    with s4:
        st.markdown(f"""
        <div class="info-card">
            <div style="color:#9DA3B4; font-size:0.75rem; text-transform:uppercase;">30-Day Trend</div>
            <div style="color:{trend_color}; font-size:1.3rem; font-weight:700;">{trend_label}</div>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════
    # MULTI-PRODUCT COMPARISON
    # ═══════════════════════════════════════════
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    with st.expander("📊 Multi-Product Sales Comparison", expanded=False):
        color_palette = ["#6C63FF", "#FF6B6B", "#2ecc71", "#f39c12", "#e74c3c"]

        fig_compare = go.Figure()
        for i, prod in enumerate(products):
            prod_data = df[df["product"] == prod].sort_values("date")
            fig_compare.add_trace(go.Scatter(
                x=prod_data["date"],
                y=prod_data["sales"],
                name=f"Product {prod}",
                line=dict(color=color_palette[i % len(color_palette)], width=2),
                hovertemplate=f"Product {prod}<br>Date: %{{x}}<br>Sales: %{{y}}<extra></extra>"
            ))

        fig_compare.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Sales"),
            hovermode="x unified"
        )
        st.plotly_chart(fig_compare, use_container_width=True)



else:
    # ── Empty State ──
    st.markdown("")
    st.markdown("")

    e1, e2, e3 = st.columns([1, 2, 1])
    with e2:
        st.markdown("""
        <div style="text-align:center; padding:3rem 2rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">📦</div>
            <h2 style="color:#FAFAFA; font-weight:600;">Welcome to FusionCast</h2>
            <p style="color:#9DA3B4; font-size:1rem; max-width:500px; margin:0 auto; line-height:1.7;">
                Upload your sales dataset (CSV) using the sidebar to start forecasting demand,
                analyzing inventory risk, and getting actionable restock recommendations.
            </p>
            <div style="margin-top:1.5rem; padding:1rem; background:#1A1C23; border-radius:12px; display:inline-block;">
                <code style="color:#6C63FF; font-size:0.85rem;">Required columns: date, product, sales, current_stock</code>
            </div>
        </div>
        """, unsafe_allow_html=True)