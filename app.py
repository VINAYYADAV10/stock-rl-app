import streamlit as st
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from stable_baselines3 import PPO
from trading_env import TradingEnv

st.title("Stock Trading Strategy Optimization using RL")
st.write("The agent was trained on Apple (AAPL) prices from 2020 to 2022 and tested on 2023 to 2024.")


@st.cache_data
def load_prices(ticker, start, end):
    data = yf.download(ticker, start=start, end=end)
    return data["Close"].squeeze().values


prices = load_prices("AAPL", "2023-01-01", "2024-12-31")
env = TradingEnv(prices)
model = PPO.load("ppo_trading")


def run_episode(choose_action):
    """Returns the portfolio value on each day, starting at 1.0 (= 100%)."""
    obs, _ = env.reset()
    values = [1.0]
    value = 1.0
    done = False
    while not done:
        action = choose_action(obs)
        ret = env.returns[env.t]
        value *= 1 + ret * action
        if action != env.position:
            value *= 1 - env.transaction_cost
        obs, _, done, _, _ = env.step(int(action))
        values.append(value)
    return np.array(values)


agent_curve = run_episode(lambda obs: model.predict(obs, deterministic=True)[0])
random_curve = run_episode(lambda obs: env.action_space.sample())
buy_hold_curve = prices[env.window:] / prices[env.window]

# Show the final results as numbers
col1, col2, col3 = st.columns(3)
col1.metric("RL agent", f"{(agent_curve[-1] - 1) * 100:.1f}%")
col2.metric("Random trader", f"{(random_curve[-1] - 1) * 100:.1f}%")
col3.metric("Buy-and-hold", f"{(buy_hold_curve[-1] - 1) * 100:.1f}%")

# Show how each strategy's value changed over time
fig = go.Figure()
fig.add_trace(go.Scatter(y=agent_curve, name="RL agent"))
fig.add_trace(go.Scatter(y=random_curve, name="Random trader"))
fig.add_trace(go.Scatter(y=buy_hold_curve, name="Buy-and-hold"))
fig.update_layout(
    title="Portfolio value over time (starting at 1.0)",
    xaxis_title="Trading day",
    yaxis_title="Portfolio value",
)
st.plotly_chart(fig, use_container_width=True)