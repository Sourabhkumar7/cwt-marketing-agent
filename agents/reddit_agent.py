"""
Agent 3 – RedditPainAgent

1. Finds Reddit posts where users express the exact pain points that
   CrowdWisdomTrading solves (poor trading decisions, lack of reliable signals,
   information overload, etc.).
2. Generates 3-5 context-aware, genuinely helpful replies that *naturally*
   reference CWT without looking like spam.
3. Optionally posts the replies via PRAW (Reddit API) if credentials are set.

Anti-spam principles embedded in the prompt:
  • Each reply addresses the user's specific situation first
  • CWT is mentioned as "one option I've found helpful" – never a hard sell
  • Replies vary in tone, length, and framing
  • No identical boilerplate across replies
"""

from __future__ import annotations

import logging
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from tools.apify_tools import ApifyTools
from agents.base_agent import HermesAgent
import config

logger = logging.getLogger(__name__)


@dataclass
class RedditReply:
    post_id: str
    post_title: str
    post_url: str
    subreddit: str
    reply_text: str
    posted: bool = False
    posted_url: Optional[str] = None


# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "reddit_search",
        "description": (
            "Search Reddit posts. Returns list of {id, title, url, permalink, "
            "subreddit, score, numComments, body, author}."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "subreddits": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of subreddit names to restrict search",
                },
                "max_items": {"type": "integer", "default": 20},
                "sort": {"type": "string", "enum": ["relevance", "hot", "new", "top"], "default": "relevance"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "generate_replies",
        "description": (
            "Given a list of Reddit posts, generate context-aware, "
            "non-spammy replies that naturally mention CrowdWisdomTrading "
            "as a solution to the user's pain. Returns structured reply list."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "posts": {
                    "type": "array",
                    "description": "List of post dicts from reddit_search",
                    "items": {"type": "object"},
                },
                "num_replies": {
                    "type": "integer",
                    "default": 5,
                    "description": "Number of replies to generate",
                },
            },
            "required": ["posts"],
        },
    },
]

SYSTEM_SUFFIX = f"""\
## Your Mission
You are a community manager for {config.TARGET_COMPANY_NAME}.

Step 1 – Search Reddit for posts where people express frustrations or ask for help
with problems that {config.TARGET_COMPANY_NAME} solves:
  • Bad stock/crypto trading decisions without reliable signals
  • Information overload – too many conflicting opinions
  • Wanting crowd-sourced / collective-intelligence market insights
  • Losing money from biased individual analysis
  • Looking for prediction markets or better market forecasting tools

Good subreddits to search: {config.REDDIT_PAIN_SUBREDDITS}

Step 2 – Select the {config.REDDIT_REPLIES_COUNT} most relevant posts (high engagement, clear pain).

Step 3 – Call generate_replies with those posts.

Step 4 – Present the final replies with the post URL for each.

Anti-spam rules:
  • Start with empathy or a direct answer to the user's question
  • Mention CWT only once, framed as "I've been using…" or "one tool I found…"
  • Each reply must be unique in tone and angle
  • Never copy-paste boilerplate
  • Keep replies between 80-200 words
"""


class RedditPainAgent:
    def __init__(self):
        self._apify = ApifyTools()
        self._agent = HermesAgent(
            name="RedditPainAgent",
            tools=TOOLS,
            system_suffix=SYSTEM_SUFFIX,
        )
        self._agent.register_tool("reddit_search", self._apify.reddit_search)
        self._agent.register_tool("generate_replies", self._generate_replies)

        # PRAW client – only initialised if Reddit credentials exist
        self._reddit = self._init_praw()

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self) -> list[RedditReply]:
        task = (
            f"Find {config.REDDIT_REPLIES_COUNT} Reddit posts about trading pain points "
            f"that {config.TARGET_COMPANY_NAME} solves, then generate helpful, "
            f"non-spammy replies for each post."
        )
        logger.info("[RedditPainAgent] Starting pain-point search")
        output = self._agent.run(task)
        logger.info("[RedditPainAgent] Agent finished")

        replies = self._parse_replies(output)

        if self._reddit and replies:
            replies = self._post_replies(replies)

        return replies

    # ── Reply Generation Tool ─────────────────────────────────────────────────

    def _generate_replies(self, posts: list[dict], num_replies: int = 5) -> list[dict]:
        """
        Use the LLM directly to craft contextual replies for the given posts.
        Returns a list of {post_id, post_title, post_url, subreddit, reply_text}.
        """
        from openai import OpenAI
        client = OpenAI(
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        )

        # Trim posts to top N by score + comments
        scored = sorted(
            [p for p in posts if not p.get("error")],
            key=lambda p: (p.get("score", 0) + p.get("numComments", 0) * 2),
            reverse=True,
        )[:num_replies]

        if not scored:
            return [{"error": "No valid posts found"}]

        posts_text = json.dumps(
            [
                {
                    "id": p["id"],
                    "title": p["title"],
                    "body": p.get("body", "")[:500],
                    "subreddit": p["subreddit"],
                    "permalink": p.get("permalink", ""),
                }
                for p in scored
            ],
            indent=2,
        )

        prompt = f"""
You are a community manager for CrowdWisdomTrading (https://www.crowdwisdomtrading.com),
a prediction markets platform that uses crowd wisdom for trading signals.

For each Reddit post below, write a helpful, genuine reply that:
1. Opens with empathy or directly answers the pain point
2. Naturally mentions CrowdWisdomTrading as something you personally found useful
3. Adds value beyond just promoting the product
4. Is 80-200 words, conversational Reddit tone
5. Is UNIQUE — different angle/tone for each reply

Posts:
{posts_text}

Respond with a JSON array only:
[
  {{
    "post_id": "...",
    "post_title": "...",
    "post_url": "https://reddit.com/...",
    "subreddit": "...",
    "reply_text": "..."
  }},
  ...
]
"""
        try:
            resp = client.chat.completions.create(
                model=config.DEFAULT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.85,
                max_tokens=3000,
            )
            raw = resp.choices[0].message.content or "[]"
            raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
            replies = json.loads(raw)
            # Backfill permalink from original posts
            id_map = {p["id"]: p for p in scored}
            for r in replies:
                pid = r.get("post_id", "")
                if pid in id_map and not r.get("post_url"):
                    r["post_url"] = id_map[pid].get("permalink", "")
            return replies
        except Exception as exc:
            logger.error("[generate_replies] Failed: %s", exc)
            return [{"error": str(exc)}]

    # ── PRAW Posting ──────────────────────────────────────────────────────────

    def _init_praw(self):
        if not all([
            config.REDDIT_CLIENT_ID,
            config.REDDIT_CLIENT_SECRET,
            config.REDDIT_USERNAME,
            config.REDDIT_PASSWORD,
        ]):
            logger.info("[RedditPainAgent] Reddit credentials not set – dry-run mode")
            return None
        try:
            import praw
            reddit = praw.Reddit(
                client_id=config.REDDIT_CLIENT_ID,
                client_secret=config.REDDIT_CLIENT_SECRET,
                username=config.REDDIT_USERNAME,
                password=config.REDDIT_PASSWORD,
                user_agent=config.REDDIT_USER_AGENT,
            )
            logger.info("[RedditPainAgent] PRAW initialised as u/%s", config.REDDIT_USERNAME)
            return reddit
        except Exception as exc:
            logger.warning("[RedditPainAgent] PRAW init failed: %s", exc)
            return None

    def _post_replies(self, replies: list[RedditReply]) -> list[RedditReply]:
        """Post replies to Reddit with a delay between posts to avoid spam filters."""
        for i, reply in enumerate(replies):
            try:
                submission = self._reddit.submission(id=reply.post_id)
                comment = submission.reply(reply.reply_text)
                reply.posted = True
                reply.posted_url = f"https://reddit.com{comment.permalink}"
                logger.info("[RedditPainAgent] Posted reply %d: %s", i + 1, reply.posted_url)
            except Exception as exc:
                logger.error("[RedditPainAgent] Failed to post reply %d: %s", i + 1, exc)
            # Space out posts to avoid spam detection (60s between each)
            if i < len(replies) - 1:
                time.sleep(60)
        return replies

    # ── Parse agent output into RedditReply objects ───────────────────────────

    def _parse_replies(self, agent_output: str) -> list[RedditReply]:
        """Extract structured replies from the agent's final text output."""
        # Try JSON extraction first
        json_match = re.search(r"\[[\s\S]*\]", agent_output)
        if json_match:
            try:
                items = json.loads(json_match.group())
                return [
                    RedditReply(
                        post_id=item.get("post_id", ""),
                        post_title=item.get("post_title", ""),
                        post_url=item.get("post_url", ""),
                        subreddit=item.get("subreddit", ""),
                        reply_text=item.get("reply_text", ""),
                    )
                    for item in items
                    if item.get("reply_text")
                ]
            except json.JSONDecodeError:
                pass

        # Fallback: treat whole output as one unstructured reply
        logger.warning("[RedditPainAgent] Could not parse structured replies – returning raw")
        return [
            RedditReply(
                post_id="unknown",
                post_title="See agent output",
                post_url="",
                subreddit="",
                reply_text=agent_output,
            )
        ]
