"""
Agent 1 – CompetitorResearchAgent

Identifies CrowdWisdomTrading's product features and discovers its main
competitors in the prediction-markets space using Google Search + web crawling.
"""

from __future__ import annotations

import logging

from tools.apify_tools import ApifyTools
from agents.base_agent import HermesAgent
import config

logger = logging.getLogger(__name__)

# ── Tool definitions (JSON schema for LLM) ────────────────────────────────────

TOOLS = [
    {
        "name": "google_search",
        "description": (
            "Search Google and return a list of organic results "
            "(title, url, description). Use to discover competitors, "
            "news articles, reviews, and market data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query string"},
                "max_results": {"type": "integer", "default": 10, "description": "Max results to return"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "crawl_website",
        "description": (
            "Crawl a website URL and return its text content. "
            "Use to extract detailed product/feature information from a company site."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL to crawl"},
                "max_pages": {"type": "integer", "default": 5},
            },
            "required": ["url"],
        },
    },
]

SYSTEM_SUFFIX = f"""\
## Your Mission
You are a competitive intelligence analyst. Your goal is to:
1. Thoroughly research {config.TARGET_COMPANY_NAME} ({config.TARGET_COMPANY_URL}) – \
understand what the product does, its key features, target audience, value proposition, \
and pricing.
2. Identify 5-8 direct competitors in the prediction-markets / crowd-wisdom / \
collective-intelligence trading space.
3. For each competitor: name, URL, key features, pricing (if public), strengths, weaknesses.

Be systematic – start with the target site, then search broadly for competitors.
Structure your final answer as:

## {config.TARGET_COMPANY_NAME} – Product Profile
[detailed description]

## Competitors
### 1. <Competitor Name>
- URL: …
- What they do: …
- Key features: …
- Strengths: …
- Weaknesses: …
[repeat for each]
"""


class CompetitorResearchAgent:
    def __init__(self):
        self._apify = ApifyTools()
        self._agent = HermesAgent(
            name="CompetitorResearchAgent",
            tools=TOOLS,
            system_suffix=SYSTEM_SUFFIX,
        )
        # Register tool implementations
        self._agent.register_tool("google_search", self._apify.google_search)
        self._agent.register_tool("crawl_website", self._apify.crawl_website)

    def run(self) -> str:
        task = (
            f"Research {config.TARGET_COMPANY_NAME} at {config.TARGET_COMPANY_URL} "
            f"and identify its main competitors in the prediction markets space. "
            f"Crawl the target site first, then search for competitors."
        )
        logger.info("[CompetitorResearchAgent] Starting research")
        result = self._agent.run(task)
        logger.info("[CompetitorResearchAgent] Research complete (%d chars)", len(result))
        return result
