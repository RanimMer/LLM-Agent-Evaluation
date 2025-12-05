# =========================================================
# FULL MULTI-AGENT STOCK ANALYZER + STREAMLIT UI
# =========================================================

import os
import uuid
import time
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

import google.generativeai as genai

# =========================================================
# 0. CONFIG
# =========================================================

# IMPORTANT: Set your Gemini API Key
# Example:
#   export GOOGLE_API_KEY="your_key_here"
#
# On Kaggle: Use Secrets panel
if "GOOGLE_API_KEY" not in os.environ:
    raise RuntimeError("You MUST set GOOGLE_API_KEY in your environment.")

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

plt.style.use("ggplot")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("stock_multi_agent")

METRICS: Dict[str, List[float]] = {}


def record_metric(name: str, value: float):
    METRICS.setdefault(name, []).append(value)


# =========================================================
# 1. SESSION MEMORY
# =========================================================
@dataclass
class A2AMessage:
    session_id: str
    task_id: str
    agent_id: str
    payload: Dict[str, Any]
    trace_id: str
    parent_id: Optional[str] = None


MEMORY_BANK = []


def memory_store(event: Dict[str, Any]):
    MEMORY_BANK.append(event)


class InMemorySessionService:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def create_session(self) -> str:
        sid = f"SES-{uuid.uuid4()}"
        self.sessions[sid] = {"history": [], "checkpoints": {}}
        return sid

    def append_history(self, session_id: str, event: Dict[str, Any]):
        self.sessions.setdefault(session_id, {}).setdefault("history", []).append(event)

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        return self.sessions.get(session_id, {}).get("history", [])

    def save_checkpoint(self, session_id: str, key: str, value: Any):
        self.sessions.setdefault(session_id, {}).setdefault("checkpoints", {})[key] = value

    def get_checkpoint(self, session_id: str, key: str, default=None):
        return self.sessions.get(session_id, {}).get("checkpoints", {}).get(key, default)


SESSION_SERVICE = InMemorySessionService()


def compact_context(history: List[Dict[str, Any]], max_events: int = 10) -> str:
    if not history:
        return "No previous context."
    recent = history[-max_events:]
    lines = []
    for h in recent:
        lines.append(f"[{h['agent_id']}] {h['event']}")
    return "\n".join(lines)


# =========================================================
# 2. TOOLS
# =========================================================
class MarketDataTool:
    def fetch_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        t0 = time.time()
        df = yf.download(
            symbol,
            start=start,
            end=end,
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        if df.empty:
            raise ValueError(f"No data for {symbol}")

        if "Close" in df.columns:
            df = df.rename(columns={"Close": "close"})
        else:
            df = df.rename(columns={"Adj Close": "close"})

        df = df[["close"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        df = df.sort_index()

        record_metric("tool_market_latency", time.time() - t0)
        return df


MARKET_TOOL = MarketDataTool()


# =========================================================
# 3. BASE AGENT
# =========================================================
class Agent:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def handle(self, msg: A2AMessage) -> Dict[str, Any]:
        raise NotImplementedError

    def _log_event(self, msg: A2AMessage, event: str, payload: Dict[str, Any]):
        logger.info(f"[{self.agent_id}] {event}")
        SESSION_SERVICE.append_history(msg.session_id, {
            "ts": datetime.utcnow().isoformat(),
            "agent_id": self.agent_id,
            "event": event,
        })
        memory_store({
            "session_id": msg.session_id,
            "task_id": msg.task_id,
            "agent_id": self.agent_id,
            "payload": payload,
            "ts": datetime.utcnow().isoformat(),
        })


# =========================================================
# 4. CONCRETE AGENTS
# =========================================================

# 4.1 Data Agent
class DataAgent(Agent):
    def __init__(self):
        super().__init__("data_agent")

    def handle(self, msg: A2AMessage) -> Dict[str, Any]:
        symbol = msg.payload["symbol"]
        start = msg.payload["start"]
        end = msg.payload["end"]

        df = MARKET_TOOL.fetch_daily(symbol, start, end)
        table = df.reset_index()
        table["date"] = table["date"].astype(str)

        self._log_event(msg, f"Fetched data for {symbol}", {"symbol": symbol})
        return {"symbol": symbol, "data": table.to_dict(orient="list")}


# 4.2 Indicator Agent
class IndicatorAgent(Agent):
    def __init__(self):
        super().__init__("indicator_agent")

    @staticmethod
    def sma(series: pd.Series, w: int) -> pd.Series:
        return series.rolling(w).mean()

    @staticmethod
    def rsi(series: pd.Series, w=14):
        delta = series.diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        ma_up = up.rolling(w).mean()
        ma_down = down.rolling(w).mean()
        rs = ma_up / (ma_down + 1e-9)
        return 100 - (100 / (1 + rs))

    def handle(self, msg: A2AMessage) -> Dict[str, Any]:
        df = pd.DataFrame(msg.payload["data"]).set_index("date")
        df.index = pd.to_datetime(df.index)

        df["sma20"] = self.sma(df["close"], 20)
        df["sma50"] = self.sma(df["close"], 50)
        df["sma200"] = self.sma(df["close"], 200)
        df["rsi14"] = self.rsi(df["close"])

        self._log_event(msg, "Computed indicators", {})
        return {"symbol": msg.payload["symbol"], "data_with_indicators": df.reset_index().to_dict(orient="list")}


# 4.3 Summary Agent (Gemini)
class SummaryAgent(Agent):
    def __init__(self, model_name="gemini-2.5-flash"):
        super().__init__("summary_llm_agent")
        self.model = genai.GenerativeModel(model_name)

    def handle(self, msg: A2AMessage) -> Dict[str, Any]:
        df = pd.DataFrame(msg.payload["data_with_indicators"]).set_index("date")
        df.index = pd.to_datetime(df.index)
        last = df.iloc[-1]

        close = float(last["close"])
        s20 = float(last["sma20"])
        s50 = float(last["sma50"])
        s200 = float(last["sma200"])
        rsi = float(last["rsi14"])

        history = SESSION_SERVICE.get_history(msg.session_id)
        context = compact_context(history)

        prompt = f"""
Stock: {msg.payload["symbol"]}
Close: {close:.2f}
SMA20: {s20:.2f}
SMA50: {s50:.2f}
SMA200: {s200:.2f}
RSI14: {rsi:.2f}

Context:
{context}

Explain the market condition briefly (max 4 sentences). No buy/sell advice.
"""

        try:
            out = self.model.generate_content(prompt)
            summary = out.text
        except Exception as e:
            summary = f"[ERROR] Gemini failed: {e}"

        self._log_event(msg, "Generated summary", {})
        return {"symbol": msg.payload["symbol"], "summary": summary}


# 4.4 Evaluation Agent
class EvaluationAgent(Agent):
    def __init__(self):
        super().__init__("evaluation_agent")

    def handle(self, msg: A2AMessage) -> Dict[str, Any]:
        df = pd.DataFrame(msg.payload["data_with_indicators"])
        valid = df["sma200"].notna() & df["rsi14"].notna()
        score = float(valid.sum() / len(df))

        self._log_event(msg, "Evaluated quality", {"score": score})
        return {"symbol": msg.payload["symbol"], "analysis_quality": score}


# =========================================================
# 5. ORCHESTRATOR
# =========================================================
class StockAnalysisOrchestrator:
    def __init__(self):
        self.trace_id = str(uuid.uuid4())
        self.data_agent = DataAgent()
        self.indicator_agent = IndicatorAgent()
        self.summary_agent = SummaryAgent()
        self.eval_agent = EvaluationAgent()

    def run_once(self, symbol: str, days_back: int) -> Dict[str, Any]:
        session = SESSION_SERVICE.create_session()
        task = f"TASK-{uuid.uuid4().hex[:6]}"

        end_date = datetime.utcnow().date()
        start_date = end_date - timedelta(days=days_back)

        msg1 = A2AMessage(session, task, "client",
                          {"symbol": symbol, "start": start_date.isoformat(), "end": end_date.isoformat()},
                          self.trace_id)
        out1 = self.data_agent.handle(msg1)

        msg2 = A2AMessage(session, task, "data_agent", out1, self.trace_id)
        out2 = self.indicator_agent.handle(msg2)

        msg3 = A2AMessage(session, task, "indicator_agent", out2, self.trace_id)
        out3 = self.summary_agent.handle(msg3)

        msg4 = A2AMessage(session, task, "summary_llm_agent", out2, self.trace_id)
        out4 = self.eval_agent.handle(msg4)

        return {
            "symbol": symbol,
            "data_with_indicators": out2["data_with_indicators"],
            "summary": out3["summary"],
            "analysis_quality": out4["analysis_quality"],
        }


# =========================================================
# 6. SIMPLE FACADE
# =========================================================
class SimpleStockAnalysisAgent:
    def __init__(self):
        self.orch = StockAnalysisOrchestrator()

    def analyze(self, symbol: str, days_back=180, plot=True):
        out = self.orch.run_once(symbol, days_back)

        df = pd.DataFrame(out["data_with_indicators"]).set_index("date")
        df.index = pd.to_datetime(df.index)

        if plot:
            self._plot(df, symbol)

        return out

    def _plot(self, df, symbol):
        plt.figure(figsize=(14, 5))
        plt.plot(df.index, df["close"], label="Close")
        plt.plot(df.index, df["sma20"], label="SMA20")
        plt.plot(df.index, df["sma50"], label="SMA50")
        plt.plot(df.index, df["sma200"], label="SMA200")
        plt.title(symbol)
        plt.legend()
        plt.show()

        plt.figure(figsize=(14, 3))
        plt.plot(df.index, df["rsi14"], label="RSI14")
        plt.axhline(70, linestyle="--")
        plt.axhline(30, linestyle="--")
        plt.title("RSI14")
        plt.show()


# =========================================================
# 7. STREAMLIT UI
# =========================================================

import streamlit as st

agent = SimpleStockAnalysisAgent()

st.set_page_config(page_title="Multi-Agent Stock Analyzer", layout="wide")
st.title("📈 Multi-Agent Stock Analyzer ")

ticker = st.text_input("Ticker:", "AAPL")
days = st.slider("Days Back:", 30, 1000, 180)

if st.button("Run Analysis"):
    with st.spinner("Running multi-agent system..."):
        result = agent.analyze(ticker, days_back=days, plot=False)

    st.subheader("AI Summary")
    st.write(result["summary"])

    st.subheader("Quality Score")
    st.metric("Score", f"{result['analysis_quality']:.2f}")

    df = pd.DataFrame(result["data_with_indicators"])
    df = df.set_index("date")
    df.index = pd.to_datetime(df.index)

    st.subheader("Latest Indicators")
    st.dataframe(df.tail())

    st.subheader("Charts")
    fig1, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(df.index, df["close"], label="Close")
    ax1.plot(df.index, df["sma20"], label="SMA20")
    ax1.plot(df.index, df["sma50"], label="SMA50")
    ax1.plot(df.index, df["sma200"], label="SMA200")
    ax1.legend()
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots(figsize=(14, 3))
    ax2.plot(df.index, df["rsi14"], label="RSI14")
    ax2.axhline(70, linestyle="--")
    ax2.axhline(30, linestyle="--")
    st.pyplot(fig2)
