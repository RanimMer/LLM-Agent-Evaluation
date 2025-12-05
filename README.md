
# 📈 Multi-Agent Stock Analyzer — README

This project is a **multi-agent stock analysis system** powered by:

- **YFinance** (market data)
- **Technical Indicator Agents** (SMA20/50/200, RSI14)
- **Google Gemini** (AI summary agent)
- **Streamlit** (UI)

All agents — DataAgent, IndicatorAgent, SummaryAgent, EvaluationAgent, Orchestrator — are fully integrated into a single runnable app.

---

## 🚀 Features
- Real stock price retrieval  
- SMA20/SMA50/SMA200 calculations  
- RSI14 momentum indicator  
- AI-generated technical summary using Gemini  
- Quality scoring of the analysis  
- Interactive Streamlit dashboard (charts + tables)

---

## 📦 Installation

### 1. Clone the project

```bash
git clone https://github.com/Ghassen2001/finance_agentic.git
cd finance_agentic
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configure Your Gemini API Key

You must generate a Google Gemini API key.

### Get your key here:
https://aistudio.google.com/app/api-keys

### Then set it in your environment:

#### Mac / Linux
```bash
export GOOGLE_API_KEY="your_api_key_here"
```

#### Windows (PowerShell)
```powershell
setx GOOGLE_API_KEY "your_api_key_here"
```

#### Windows (cmd.exe)
```cmd
set GOOGLE_API_KEY="your_api_key_here"
```

Verify it:

```bash
echo $GOOGLE_API_KEY
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Your browser will open at:

```
http://localhost:8501
```

---

## 📂 Project Structure

```
app.py               # Full merged multi-agent + Streamlit app
requirements.txt     # Dependencies
README.md            # Documentation
```

---

## 🧠 Pipeline Overview

### 1. DataAgent
Fetches daily price data using YFinance.

### 2. IndicatorAgent
Computes:
- SMA20  
- SMA50  
- SMA200  
- RSI14  

### 3. SummaryAgent (Gemini)
Uses Google Gemini to:
- Read final indicators  
- Generate a short technical summary  
- Avoid financial advice  

### 4. EvaluationAgent
Scores data sufficiency and indicator quality.

### 5. Orchestrator
Coordinates all agents sequentially.

### 6. Streamlit UI
Displays:
- Summary  
- Quality score  
- SMA charts  
- RSI chart  
- Data table  

---

## 📝 Example Usage in the App

Enter:

```
AAPL
```

Choose:

```
Days Back: 180
```

Click **Run Analysis**.

Outputs:
- AI Summary (Gemini)
- Score
- Price Chart + SMAs
- RSI14 Chart
- Data Table Preview

---



