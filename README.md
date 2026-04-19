# CWT Product Marketing Agent

A multi-agent Python system that performs competitive intelligence and Reddit pain-point marketing for [CrowdWisdomTrading](https://www.crowdwisdomtrading.com/).

Built with a **Hermes-inspired ReAct agent** architecture (NousResearch Hermes-Agent pattern), **OpenRouter** free LLMs, and **Apify** for data scraping.

---

## Architecture

```
main.py
  ├── Agent 1 – CompetitorResearchAgent
  │     Tools: google_search, crawl_website (Apify)
  │     Output: output/research.md
  │
  ├── Agent 2 – CompetitionReportAgent
  │     Tools: google_search, crawl_website (Apify)
  │     Output: output/report.md
  │
  └── Agent 3 – RedditPainAgent
        Tools: reddit_search, generate_replies (Apify + LLM)
        Output: output/reddit_replies.json, output/reddit_replies.md
```

### Closed Learning Loop (Hermes Pattern)

Each agent runs inside a **closed learning loop**:

1. **Execute** – ReAct loop: Reason → `<tool_call>` → observe tool result → repeat
2. **Reflect** – LLM scores its own output (1-10) and identifies weaknesses
3. **Improve** – If score < 7, retry with the critique as additional context
4. **Skill Extraction** – After passing quality threshold, extract a reusable *skill* (procedure) and persist it to `skills/skills.json`
5. **Skill Retrieval** – On next run, relevant past skills are injected into the agent's system prompt

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API keys
```bash
cp .env.example .env
# Edit .env and add your keys
```

Required keys:
| Key | Where to get |
|---|---|
| `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| `APIFY_API_TOKEN` | https://console.apify.com/account/integrations |

Optional (for actually **posting** Reddit replies):
| Key | Where to get |
|---|---|
| `REDDIT_CLIENT_ID` | https://www.reddit.com/prefs/apps |
| `REDDIT_CLIENT_SECRET` | Same app page |
| `REDDIT_USERNAME` | Your Reddit username |
| `REDDIT_PASSWORD` | Your Reddit password |

### 3. Run
```bash
# Full pipeline
python main.py

# Skip competitor research (use cached output/research.md)
python main.py --skip-research

# Skip Reddit agent
python main.py --skip-reddit

# Report only (uses cached research)
python main.py --skip-research --skip-reddit
```

---

## Output Files

| File | Description |
|---|---|
| `output/research.md` | Product profile + competitor list |
| `output/report.md` | Full competitive analysis report |
| `output/reddit_replies.json` | Structured reply data |
| `output/reddit_replies.md` | Human-readable replies with post links |
| `skills/skills.json` | Accumulated agent skills (learning loop) |

---

## Project Structure

```
cwt_marketing_agent/
├── agents/
│   ├── base_agent.py          # HermesAgent: ReAct + closed learning loop
│   ├── competitor_agent.py    # Agent 1
│   ├── report_agent.py        # Agent 2
│   └── reddit_agent.py        # Agent 3
├── tools/
│   └── apify_tools.py         # Google Search, Reddit, Web Crawler via Apify
├── skills/
│   ├── skill_manager.py       # Skill persistence + retrieval
│   └── skills.json            # Accumulated skills (auto-generated)
├── output/                    # All generated outputs (auto-created)
├── config.py
├── main.py
├── requirements.txt
└── .env.example
```

---

## LLM Model

Default: `mistralai/mistral-small-3.2-24b-instruct:free` (free on OpenRouter, supports tool calling)

Fallbacks (automatic): Llama 3.3 70B, Gemma 3 27B, Llama 3.1 8B

Override via `.env`:
```
DEFAULT_MODEL=meta-llama/llama-3.3-70b-instruct:free
```

---

## Apify Actors Used

| Actor | Purpose |
|---|---|
| `nFJndFXA5zjCTuudP` (apify/google-search-scraper) | Competitor discovery |
| `trudax/reddit-scraper` | Reddit pain-point search |
| `apify/website-content-crawler` | Company site content extraction |

---

## Sample Output

### Reddit Reply Example

**Post:** *"I keep making emotional trading decisions and losing money, any tools to help?"*  
**Subreddit:** r/investing

> Totally been there. The hardest part is realising that individual bias is almost impossible to remove from your own decisions — your brain is literally wired to see patterns that aren't there.
>
> One thing that actually helped me was leaning into crowd-sourced signals rather than my own analysis. I've been using CrowdWisdomTrading (crowdwisdomtrading.com) for a few months — it aggregates collective intelligence across many traders to surface higher-confidence signals. It doesn't eliminate risk, but it removes a lot of the "gut feeling" noise.
>
> Pair that with strict position sizing rules and you'll notice a real difference in your P&L variance.
