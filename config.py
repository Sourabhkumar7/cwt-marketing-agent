"""
Central configuration for CWT Marketing Agent.
All settings read from environment variables via .env file.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN", "")
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USERNAME = os.getenv("REDDIT_USERNAME", "")
REDDIT_PASSWORD = os.getenv("REDDIT_PASSWORD", "")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "cwt_marketing_bot/1.0")

# ── LLM Settings ──────────────────────────────────────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Primary free model with strong tool-calling support
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "google/gemma-4-27b-it:free")
FALLBACK_MODELS = [
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "arcee-ai/trinity-large-preview:free",
    "openrouter/free",
]

# ── Apify Actor IDs ───────────────────────────────────────────────────────────
APIFY_GOOGLE_SEARCH_ACTOR = "nFJndFXA5zjCTuudP"   # apify/google-search-scraper
APIFY_REDDIT_ACTOR = "trudax/reddit-scraper"
APIFY_WEB_CRAWLER_ACTOR = "apify/website-content-crawler"

# ── Target Company ────────────────────────────────────────────────────────────
TARGET_COMPANY_URL = "https://www.crowdwisdomtrading.com/"
TARGET_COMPANY_NAME = "CrowdWisdomTrading"
TARGET_COMPANY_DESCRIPTION = (
    "A prediction markets platform that uses crowd wisdom and collective intelligence "
    "to generate trading signals and market forecasts."
)

# ── Reddit Subreddits to Search ───────────────────────────────────────────────
REDDIT_PAIN_SUBREDDITS = [
    "investing",
    "stocks",
    "algotrading",
    "wallstreetbets",
    "Daytrading",
    "options",
    "financialindependence",
    "PredictionMarkets",
    "Manifold",
]

# ── Agent Settings ────────────────────────────────────────────────────────────
MAX_AGENT_ITERATIONS = 12          # Max ReAct loop steps
MAX_REFLECTION_ITERATIONS = 3      # Max learning-loop retries
REFLECTION_QUALITY_THRESHOLD = 7   # Score (1-10) to accept output
REDDIT_REPLIES_COUNT = 5           # Number of Reddit replies to generate

# ── Paths ─────────────────────────────────────────────────────────────────────
SKILLS_FILE = os.path.join(os.path.dirname(__file__), "skills", "skills.json")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
