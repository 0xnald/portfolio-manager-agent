# Portfolio Manager Agent

A smart, adaptive crypto portfolio manager built with **LangGraph**, **OpenAI-compatible LLMs (OpenRouter supported)**, **CoinGecko**, and **DefiLlama public APIs**.

The agent understands **natural language instructions** and dynamically adjusts portfolios per user request — number of assets, exclusions, low-cap focus, budget changes, etc.

---

## Features

- Natural language portfolio requests
- OpenRouter / OpenAI / Groq compatible
- CoinGecko + DefiLlama market data
- Dynamic constraints per user:
- Always appends **data source links**
- LangGraph stateful reasoning (per-user memory)

---

## Local Installation & Run (Complete Guide)

### 1️⃣ Clone the repository

```bash
git clone https://github.com/0xnald/portfolio-manager-agent.git
cd portfolio-manager-agent
```

### 2️⃣ Create & activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```
### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```
### 4️⃣ Create .env

```bash
cat > .env << 'EOF'
# ---- LLM (OpenAI-compatible, OpenRouter recommended) ----
OPENAI_API_KEY=YOUR_OPENROUTER_KEY_HERE
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=meta-llama/llama-3.1-8b-instruct:free

# Optional but recommended by OpenRouter
OPENROUTER_APP_NAME=portfolio-manager-agent
OPENROUTER_HTTP_REFERER=http://localhost

# ---- Market data (optional) ----
COINGECKO_API_KEY=
DEFILLAMA_API_KEY=
EOF
```

### 5️⃣ Run the LangGraph dev server

```bash
langgraph dev
```
## Data Sources

  - CoinGecko API — https://www.coingecko.com

  - DefiLlama API — https://defillama.com

All portfolio recommendations automatically cite data sources.


