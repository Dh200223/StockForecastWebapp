import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime, timedelta
import warnings
import matplotlib.pyplot as plt

# --- Suppress Warnings for Cleaner Output ---
warnings.filterwarnings("ignore")

# --- Page Configuration (Must be the first Streamlit command) ---
st.set_page_config(
    page_title="Stock Analysis Dashboard",
    layout="wide"
)

# --- Data Loading and Caching ---
@st.cache_data
def load_and_process_data(filepath="C:/Users/Abdulah/Downloads/Historical_data.csv"):
    """
    Loads, cleans, and transforms the historical stock data.
    Uses Streamlit's caching to load data only once.
    """
    try:
        df_raw = pd.read_csv(filepath)
        df_raw = df_raw.rename(columns={'Unnamed: 0': 'Stock'}).set_index('Stock')
        
        today = datetime.now()
        date_columns = {}
        for col in df_raw.columns:
            if 'Minus_' in col:
                try:
                    days_ago = int(col.split('_')[1])
                    date = today - timedelta(days=days_ago)
                    date_columns[col] = date.strftime('%Y-%m-%d')
                except (ValueError, IndexError):
                    continue
        
        df_raw = df_raw.rename(columns=date_columns)
        df_long = df_raw.reset_index().melt(id_vars='Stock', var_name='Date', value_name='Price')
        df_long['Date'] = pd.to_datetime(df_long['Date'])
        df_long['Price'] = pd.to_numeric(df_long['Price'], errors='coerce')
        df_long.dropna(subset=['Price'], inplace=True)
        df_long = df_long.sort_values(by=['Stock', 'Date'])
        return df_long
    except FileNotFoundError:
        st.error(f"Error: The file '{filepath}' was not found. Please ensure it's in the same directory as the script.")
        return pd.DataFrame()

# Load the data
data = load_and_process_data()

# --- Sidebar for User Controls ---
st.sidebar.header("Control Panel")

if not data.empty:
    stock_list = sorted(data['Stock'].unique())
    
    selected_stocks = st.sidebar.multiselect(
        "Select Stocks to Compare (up to 4)",
        options=stock_list,
        default=stock_list[0] if stock_list else []
    )

    # Limit selection to 4 stocks
    if len(selected_stocks) > 4:
        st.sidebar.warning("Please select a maximum of 4 stocks.")
        selected_stocks = selected_stocks[:4]

    time_range = st.sidebar.slider(
        "Select Time Interval (days)",
        min_value=7,
        max_value=100,
        value=30,
        step=1
    )
else:
    st.sidebar.warning("No data loaded to display controls.")
    selected_stocks = []
    time_range = 30


# --- Main Page Layout ---
st.title("Stock Analysis & Forecasting Dashboard")
st.markdown("Compare stocks, test for stationarity and autocorrelation, and forecast future prices using an ARIMA model.")

# --- Stock Comparison Chart ---
st.header("Stock Price Comparison")

if not selected_stocks:
    st.info("Please select at least one stock from the sidebar to see the comparison chart.")
else:
    fig_comp = go.Figure()
    end_date = data['Date'].max()
    start_date = end_date - timedelta(days=time_range)
    
    for stock in selected_stocks:
        stock_data = data[(data['Stock'] == stock) & (data['Date'] >= start_date)]
        fig_comp.add_trace(go.Scatter(x=stock_data['Date'], y=stock_data['Price'], mode='lines', name=stock))
        
    fig_comp.update_layout(
        title=f'Stock Prices for the Last {time_range} Days',
        xaxis_title='Date',
        yaxis_title='Price',
        legend_title='Stocks',
        template='plotly_white'
    )
    st.plotly_chart(fig_comp, use_container_width=True)


# --- Analysis and Forecasting Section ---
st.header("Time Series Analysis")

if not selected_stocks:
    st.info("Select stocks from the sidebar to perform analysis.")
else:
    # Use columns for a cleaner layout
    col1, col2 = st.columns(2)

    # --- Stationarity and Autocorrelation Test Section ---
    with col1:
        with st.expander("Stationarity & Autocorrelation Tests", expanded=True):
            test_stock = st.selectbox("Select a stock to test", options=selected_stocks, key='test_select')
            
            if st.button("Run Tests"):
                if test_stock:
                    end_date = data['Date'].max()
                    start_date = end_date - timedelta(days=time_range)
                    stock_data_test = data[(data['Stock'] == test_stock) & (data['Date'] >= start_date)]['Price']
                    
                    if len(stock_data_test) < 20:
                        st.warning("Not enough data points in the selected time range for a reliable test.")
                    else:
                        st.markdown(f"**Results for:** `{test_stock}`")
                        
                        # ADF Test
                        st.subheader("Augmented Dickey-Fuller Test (Stationarity)")
                        result = adfuller(stock_data_test)
                        p_value = result[1]
                        st.write(f"**ADF Statistic:** `{result[0]:.4f}`")
                        st.write(f"**p-value:** `{p_value:.4f}`")
                        if p_value <= 0.05:
                            st.success("Conclusion: The data is likely stationary.")
                        else:
                            st.error("Conclusion: The data is likely non-stationary.")

                        # Durbin-Watson Test
                        st.subheader("Durbin-Watson Test (Autocorrelation)")
                        dw_stat = durbin_watson(stock_data_test)
                        st.write(f"**Durbin-Watson Statistic:** `{dw_stat:.4f}`")
                        if dw_stat < 1.5:
                            st.error("Conclusion: Indicates positive serial correlation.")
                        elif dw_stat > 2.5:
                            st.error("Conclusion: Indicates negative serial correlation.")
                        else:
                            st.success("Conclusion: No significant serial correlation detected.")

    # --- ACF/PACF and Forecasting Section ---
    with col2:
        with st.expander("ACF/PACF Plots & ARIMA Forecasting", expanded=True):
            analysis_stock = st.selectbox("Select a stock for analysis", options=selected_stocks, key='analysis_select')
            
            # ACF/PACF Plots
            st.subheader("ACF & PACF Plots")
            st.markdown("Used to determine the `p` and `q` parameters for the ARIMA model. Apply differencing to make the series stationary before plotting.")
            
            diff_order = st.slider(
                "Select Differencing Order for Plots",
                min_value=0,
                max_value=2,
                value=0,
                step=1,
                help="0: Original series, 1: First difference, 2: Second difference."
            )

            if st.button("Generate ACF/PACF Plots"):
                if analysis_stock:
                    end_date = data['Date'].max()
                    start_date = end_date - timedelta(days=time_range)
                    stock_data_plots = data[(data['Stock'] == analysis_stock) & (data['Date'] >= start_date)]['Price']
                    
                    # Apply differencing based on slider
                    plot_title_suffix = ""
                    if diff_order == 1:
                        stock_data_plots = stock_data_plots.diff().dropna()
                        plot_title_suffix = " (1st Difference)"
                    elif diff_order == 2:
                        stock_data_plots = stock_data_plots.diff().diff().dropna()
                        plot_title_suffix = " (2nd Difference)"

                    if len(stock_data_plots) > 20:
                        # Create a figure with two subplots
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                        plot_acf(stock_data_plots, ax=ax1, title=f'ACF for {analysis_stock}{plot_title_suffix}')
                        plot_pacf(stock_data_plots, ax=ax2, title=f'PACF for {analysis_stock}{plot_title_suffix}')
                        st.pyplot(fig)
                    else:
                        st.warning("Not enough data points remain after differencing to plot.")


            st.divider()

            # ARIMA Forecasting
            st.subheader("ARIMA Price Forecasting")
            st.markdown("**Model Parameters (p, d, q)**")
            c1, c2, c3 = st.columns(3)
            p = c1.number_input("p (AR order)", min_value=0, max_value=10, value=5, step=1)
            d = c2.number_input("d (Differencing)", min_value=0, max_value=5, value=1, step=1)
            q = c3.number_input("q (MA order)", min_value=0, max_value=10, value=0, step=1)

            if st.button("Generate 7-Day Forecast"):
                if analysis_stock:
                    end_date_fc = data['Date'].max()
                    start_date_fc = end_date_fc - timedelta(days=time_range)
                    stock_data_fc = data[(data['Stock'] == analysis_stock) & (data['Date'] >= start_date_fc)].set_index('Date')['Price']

                    if len(stock_data_fc) < 30:
                        st.warning("Not enough data for forecasting. Select a larger time range.")
                    else:
                        fig_fc = go.Figure()
                        fig_fc.add_trace(go.Scatter(x=stock_data_fc.index, y=stock_data_fc.values, mode='lines', name='Historical Price'))
                        
                        try:
                            with st.spinner(f"Fitting ARIMA({p},{d},{q}) model..."):
                                model = ARIMA(stock_data_fc, order=(p, d, q))
                                model_fit = model.fit()
                                forecast = model_fit.forecast(steps=7)
                                forecast_dates = [stock_data_fc.index.max() + timedelta(days=i) for i in range(1, 8)]
                                
                                fig_fc.add_trace(go.Scatter(x=forecast_dates, y=forecast, mode='lines', name='Forecast', line={'dash': 'dash', 'color': 'red'}))
                                title = f'7-Day Forecast for {analysis_stock}'
                        except Exception as e:
                            st.error(f"Error fitting ARIMA model: {e}. Try different parameters.")
                            title = f"ARIMA Forecast for {analysis_stock}"

                        fig_fc.update_layout(title=title, template='plotly_white')
                        st.plotly_chart(fig_fc, use_container_width=True)
