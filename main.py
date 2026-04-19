"""
CWT Marketing Agent – Main Orchestrator

Flow:
  1. CompetitorResearchAgent  → research.md
  2. CompetitionReportAgent   → report.md
  3. RedditPainAgent          → reddit_replies.json + reddit_replies.md
  4. All outputs saved to ./output/

Run:
  python main.py [--skip-reddit] [--skip-research]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import print as rprint

import sys
import io

# Fix Windows terminal Unicode encoding
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import config
from agents.competitor_agent import CompetitorResearchAgent
from agents.report_agent import CompetitionReportAgent
from agents.reddit_agent import RedditPainAgent

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
logger = logging.getLogger(__name__)
console = Console(force_terminal=True, legacy_windows=False)


# ── Output helpers ────────────────────────────────────────────────────────────

def ensure_output_dir() -> Path:
    out = Path(config.OUTPUT_DIR)
    out.mkdir(exist_ok=True)
    return out


def save_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    logger.info("Saved → %s (%d chars)", path, len(content))


def save_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Saved → %s", path)


# ── Validation ────────────────────────────────────────────────────────────────

def validate_env() -> list[str]:
    issues: list[str] = []
    if not config.OPENROUTER_API_KEY:
        issues.append("OPENROUTER_API_KEY is not set")
    if not config.APIFY_API_TOKEN:
        issues.append("APIFY_API_TOKEN is not set")
    return issues


# ── Pipeline steps ─────────────────────────────────────────────────────────────

def run_competitor_research(out_dir: Path) -> str:
    console.rule("[bold cyan]Agent 1 – Competitor Research")
    agent = CompetitorResearchAgent()

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as prog:
        task = prog.add_task("Researching CWT and competitors…", total=None)
        research = agent.run()
        prog.update(task, completed=True)

    save_text(out_dir / "research.md", research)
    console.print(Panel(research[:800] + "…", title="Research Preview", border_style="cyan"))
    return research


def run_competition_report(research: str, out_dir: Path) -> str:
    console.rule("[bold green]Agent 2 – Competition Report")
    agent = CompetitionReportAgent()

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as prog:
        task = prog.add_task("Generating competition report…", total=None)
        report = agent.run(research)
        prog.update(task, completed=True)

    save_text(out_dir / "report.md", report)
    console.print(Panel(report[:800] + "…", title="Report Preview", border_style="green"))
    return report


def run_reddit_pain(out_dir: Path):
    console.rule("[bold magenta]Agent 3 – Reddit Pain Finder")
    agent = RedditPainAgent()

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as prog:
        task = prog.add_task("Searching Reddit for pain points & crafting replies…", total=None)
        replies = agent.run()
        prog.update(task, completed=True)

    # Save JSON
    replies_data = [
        {
            "post_id": r.post_id,
            "post_title": r.post_title,
            "post_url": r.post_url,
            "subreddit": r.subreddit,
            "reply_text": r.reply_text,
            "posted": r.posted,
            "posted_url": r.posted_url,
        }
        for r in replies
    ]
    save_json(out_dir / "reddit_replies.json", replies_data)

    # Save human-readable markdown
    md_lines = [
        "# Reddit Replies – CrowdWisdomTrading Pain-Point Marketing\n",
        f"Generated: {datetime.utcnow().isoformat()}Z\n",
    ]
    for i, r in enumerate(replies, 1):
        md_lines.append(f"## Reply {i}")
        md_lines.append(f"**Subreddit:** r/{r.subreddit}")
        md_lines.append(f"**Post:** [{r.post_title}]({r.post_url})")
        if r.posted and r.posted_url:
            md_lines.append(f"**Posted URL:** {r.posted_url}")
        else:
            md_lines.append("**Status:** Not yet posted (dry-run)")
        md_lines.append(f"\n{r.reply_text}\n")
        md_lines.append("---\n")
    save_text(out_dir / "reddit_replies.md", "\n".join(md_lines))

    # Print rich table
    table = Table(title="Reddit Replies", show_lines=True)
    table.add_column("#", style="bold", width=3)
    table.add_column("Subreddit", style="magenta", width=20)
    table.add_column("Post Title", width=35)
    table.add_column("Posted?", width=8)
    table.add_column("Reply Preview", width=60)
    for i, r in enumerate(replies, 1):
        table.add_row(
            str(i),
            f"r/{r.subreddit}",
            r.post_title[:35],
            "✓" if r.posted else "dry",
            r.reply_text[:120] + "…",
        )
    console.print(table)
    return replies


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CWT Marketing Agent Pipeline")
    parser.add_argument("--skip-research", action="store_true", help="Load cached research.md instead")
    parser.add_argument("--skip-reddit", action="store_true", help="Skip Reddit agent")
    parser.add_argument("--skip-report", action="store_true", help="Skip report agent")
    args = parser.parse_args()

    console.print(Panel.fit(
        "[bold]CrowdWisdomTrading - Product Marketing Agent[/bold]\n"
        "Powered by Hermes-style agents + OpenRouter + Apify",
        border_style="yellow",
    ))

    # Validate environment
    issues = validate_env()
    if issues:
        for issue in issues:
            console.print(f"[bold red]✗ {issue}[/bold red]")
        console.print("\n[yellow]Copy .env.example → .env and fill in your API keys.[/yellow]")
        sys.exit(1)

    out_dir = ensure_output_dir()
    start = time.time()

    # ── Step 1: Competitor Research ───────────────────────────────────────────
    cached_research = out_dir / "research.md"
    if args.skip_research and cached_research.exists():
        research = cached_research.read_text(encoding="utf-8")
        console.print(f"[yellow]Using cached research ({len(research)} chars)[/yellow]")
    else:
        research = run_competitor_research(out_dir)

    # ── Step 2: Competition Report ────────────────────────────────────────────
    if not args.skip_report:
        run_competition_report(research, out_dir)

    # ── Step 3: Reddit Pain + Replies ─────────────────────────────────────────
    if not args.skip_reddit:
        run_reddit_pain(out_dir)

    elapsed = time.time() - start
    console.print(Panel.fit(
        f"[bold green]All done in {elapsed:.1f}s[/bold green]\n"
        f"Outputs saved to: [cyan]{str(out_dir.resolve())}[/cyan]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
