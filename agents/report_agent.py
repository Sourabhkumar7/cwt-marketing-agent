"""
Agent 2 – CompetitionReportAgent

Takes the raw competitor research and produces a polished, structured
competitive analysis report with strategic recommendations.
"""

from __future__ import annotations

import logging

from tools.apify_tools import ApifyTools
from agents.base_agent import HermesAgent
import config

logger = logging.getLogger(__name__)

TOOLS = [
    {
        "name": "google_search",
        "description": "Search Google to fill in any gaps or verify facts in the competitor data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "crawl_website",
        "description": "Crawl a competitor's website to get more detail on pricing or features.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_pages": {"type": "integer", "default": 3},
            },
            "required": ["url"],
        },
    },
]

SYSTEM_SUFFIX = f"""\
## Your Mission
You are a senior strategy consultant writing an executive-grade competitive analysis report.

Turn the provided competitor research data into a professional markdown report that includes:

1. **Executive Summary** – One-paragraph overview of the competitive landscape.
2. **{config.TARGET_COMPANY_NAME} Product Profile** – Features, differentiators, pricing.
3. **Competitive Landscape** – Table comparing all identified competitors across:
   - Product focus | Target audience | Key differentiator | Pricing | Strengths | Weaknesses
4. **SWOT Analysis for {config.TARGET_COMPANY_NAME}**
5. **Market Positioning** – Where CWT sits relative to competitors (narrative).
6. **Strategic Recommendations** – 3-5 actionable suggestions for CWT's product marketing.
7. **Conclusion**

Use markdown headers, tables, and bullet points. Be concise but thorough.
You may use the tools to verify or supplement the provided data.
"""


class CompetitionReportAgent:
    def __init__(self):
        self._apify = ApifyTools()
        self._agent = HermesAgent(
            name="CompetitionReportAgent",
            tools=TOOLS,
            system_suffix=SYSTEM_SUFFIX,
        )
        self._agent.register_tool("google_search", self._apify.google_search)
        self._agent.register_tool("crawl_website", self._apify.crawl_website)

    def run(self, research_data: str) -> str:
        task = (
            f"Using the following competitor research data, produce a comprehensive "
            f"competitive analysis report for {config.TARGET_COMPANY_NAME}. "
            f"Use the tools if you need to verify or expand on any information.\n\n"
            f"--- RESEARCH DATA ---\n{research_data}\n--- END RESEARCH DATA ---"
        )
        logger.info("[CompetitionReportAgent] Generating report")
        result = self._agent.run(task)
        logger.info("[CompetitionReportAgent] Report complete (%d chars)", len(result))
        return result
