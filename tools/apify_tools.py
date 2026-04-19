"""
Apify integration: Google Search, Reddit Scraper, Website Content Crawler.
All functions return plain Python dicts/lists so the agent can reason over them.
"""

import logging
import time
from typing import Optional

from apify_client import ApifyClient

import config

logger = logging.getLogger(__name__)


class ApifyTools:
    def __init__(self):
        if not config.APIFY_API_TOKEN:
            raise ValueError("APIFY_API_TOKEN is not set in environment.")
        self.client = ApifyClient(config.APIFY_API_TOKEN)

    # ── Google Search ─────────────────────────────────────────────────────────

    def google_search(self, query: str, max_results: int = 10) -> list[dict]:
        """
        Run a Google search and return organic results.
        Each result: {title, url, description}
        """
        logger.info("[Apify] Google search: %s", query)
        try:
            run = self.client.actor(config.APIFY_GOOGLE_SEARCH_ACTOR).call(
                run_input={
                    "queries": query,
                    "maxPagesPerQuery": 1,
                    "countryCode": "us",
                    "languageCode": "en",
                    "mobileResults": False,
                },
                timeout_secs=120,
            )
            results: list[dict] = []
            for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
                for r in item.get("organicResults", []):
                    results.append(
                        {
                            "title": r.get("title", ""),
                            "url": r.get("url", ""),
                            "description": r.get("description", ""),
                        }
                    )
                    if len(results) >= max_results:
                        return results
            logger.info("[Apify] Google search returned %d results", len(results))
            return results
        except Exception as exc:
            logger.error("[Apify] Google search failed: %s", exc)
            return [{"error": str(exc)}]

    # ── Reddit Scraper ────────────────────────────────────────────────────────

    def reddit_search(
        self,
        query: str,
        subreddits: Optional[list[str]] = None,
        max_items: int = 20,
        sort: str = "relevance",
    ) -> list[dict]:
        """
        Search Reddit posts matching a query.
        Returns list of {title, url, subreddit, score, numComments, body, id}
        """
        logger.info("[Apify] Reddit search: %s (subreddits=%s)", query, subreddits)
        run_input: dict = {
            "searches": [{"query": query, "sort": sort}],
            "type": "posts",
            "maxItems": max_items,
        }
        if subreddits:
            run_input["communities"] = [f"r/{s}" for s in subreddits]

        try:
            run = self.client.actor(config.APIFY_REDDIT_ACTOR).call(
                run_input=run_input,
                timeout_secs=180,
            )
            posts: list[dict] = []
            for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
                posts.append(
                    {
                        "id": item.get("id", ""),
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "permalink": "https://reddit.com" + item.get("permalink", ""),
                        "subreddit": item.get("subreddit", ""),
                        "score": item.get("score", 0),
                        "numComments": item.get("numComments", 0),
                        "body": (item.get("body", "") or "")[:1000],
                        "author": item.get("author", ""),
                        "createdAt": item.get("createdAt", ""),
                    }
                )
            logger.info("[Apify] Reddit search returned %d posts", len(posts))
            return posts
        except Exception as exc:
            logger.error("[Apify] Reddit search failed: %s", exc)
            return [{"error": str(exc)}]

    # ── Website Content Crawler ───────────────────────────────────────────────

    def crawl_website(self, url: str, max_pages: int = 5) -> str:
        """
        Crawl a website and return combined text content (max ~15k chars).
        """
        logger.info("[Apify] Crawling website: %s", url)
        try:
            run = self.client.actor(config.APIFY_WEB_CRAWLER_ACTOR).call(
                run_input={
                    "startUrls": [{"url": url}],
                    "maxCrawlDepth": 1,
                    "maxCrawlPages": max_pages,
                    "removeElementsCssSelector": "nav, footer, header, .cookie-banner",
                },
                timeout_secs=180,
            )
            chunks: list[str] = []
            for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
                text = item.get("text", "") or item.get("markdown", "") or ""
                if text:
                    chunks.append(text.strip())
            combined = "\n\n---\n\n".join(chunks)
            logger.info(
                "[Apify] Crawled %d pages, %d chars", len(chunks), len(combined)
            )
            return combined[:15000]
        except Exception as exc:
            logger.error("[Apify] Website crawl failed: %s", exc)
            return f"[Error crawling {url}: {exc}]"
