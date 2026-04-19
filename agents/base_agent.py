"""
HermesAgent – a NousResearch-Hermes-inspired agent with:

  • ReAct loop  : Reason → Act (tool call) → Observe → repeat until done
  • Hermes tool format: <tool_call>{"name":…,"arguments":{…}}</tool_call>
  • Closed learning loop: after each run the agent self-critiques its output
    (scored 1-10). If quality < threshold the agent retries with the critique
    as additional context. Successful strategies are persisted as *skills* so
    future runs start wiser.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from openai import OpenAI

import config
from skills.skill_manager import SkillManager

logger = logging.getLogger(__name__)


# ── Hermes system-prompt template ─────────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are a helpful, accurate AI assistant operating in a ReAct loop.

## Available Tools
{tools_json}

## How to Use Tools
When you need to call a tool, output EXACTLY this format (one call at a time):
<tool_call>
{{"name": "<tool_name>", "arguments": {{"key": "value"}}}}
</tool_call>

Wait for the <tool_response> before calling another tool.
When you have gathered enough information to fully answer, output your final \
answer WITHOUT any <tool_call> tags.

## Relevant Past Skills
{skills_context}

## Current Date
{current_date}
"""

_CRITIC_PROMPT = """\
You are a strict quality reviewer. Evaluate the following agent output for the \
given task.

Task: {task}

Agent Output:
{output}

Respond with JSON only – no markdown fences:
{{
  "score": <integer 1-10>,
  "strengths": ["..."],
  "weaknesses": ["..."],
  "improvement_suggestions": ["..."]
}}
"""

_SKILL_EXTRACT_PROMPT = """\
Extract a reusable skill (a concise, generalizable procedure) from the \
following successful task execution.

Task: {task}
Output Summary: {output_summary}

Respond with JSON only:
{{
  "skill_name": "<short_snake_case_name>",
  "description": "<one sentence>",
  "steps": ["step1", "step2", "..."],
  "tags": ["tag1", "tag2"]
}}
"""


class HermesAgent:
    """Hermes-style ReAct agent with a closed learning loop."""

    def __init__(
        self,
        name: str,
        tools: list[dict],
        system_suffix: str = "",
        model: str | None = None,
        max_iterations: int = config.MAX_AGENT_ITERATIONS,
        max_reflection_iters: int = config.MAX_REFLECTION_ITERATIONS,
        quality_threshold: int = config.REFLECTION_QUALITY_THRESHOLD,
    ):
        self.name = name
        self.tools = tools
        self.system_suffix = system_suffix
        self.model = model or config.DEFAULT_MODEL
        self.max_iterations = max_iterations
        self.max_reflection_iters = max_reflection_iters
        self.quality_threshold = quality_threshold

        self._tool_functions: dict[str, Callable] = {}
        self._skill_manager = SkillManager()
        self._client = OpenAI(
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def register_tool(self, name: str, func: Callable) -> None:
        self._tool_functions[name] = func

    def run(self, task: str) -> str:
        """Run the task through the closed learning loop, return final output."""
        logger.info("[%s] Starting task: %s", self.name, task[:120])

        best_output = ""
        critique_context = ""

        for iteration in range(1, self.max_reflection_iters + 1):
            logger.info("[%s] Learning-loop iteration %d/%d", self.name, iteration, self.max_reflection_iters)

            prompt = task
            if critique_context:
                prompt = (
                    f"{task}\n\n"
                    f"[Previous attempt feedback – please address these issues]\n"
                    f"{critique_context}"
                )

            output = self._react_loop(prompt)
            best_output = output

            score, critique = self._reflect(task, output)
            logger.info("[%s] Quality score: %d/10", self.name, score)

            if score >= self.quality_threshold:
                logger.info("[%s] Quality threshold met – extracting skill", self.name)
                self._extract_and_save_skill(task, output)
                break

            critique_context = (
                f"Score: {score}/10\n"
                f"Weaknesses: {critique.get('weaknesses', [])}\n"
                f"Suggestions: {critique.get('improvement_suggestions', [])}"
            )
            logger.info("[%s] Below threshold – retrying with feedback", self.name)

        return best_output

    # ── ReAct Loop ─────────────────────────────────────────────────────────────

    def _react_loop(self, task: str) -> str:
        import datetime

        skills_context = self._skill_manager.get_relevant_skills(task, top_k=3)
        skills_text = (
            "\n".join(
                f"- {s['skill_name']}: {s['description']} | Steps: {s['steps']}"
                for s in skills_context
            )
            if skills_context
            else "None yet."
        )

        system_prompt = _SYSTEM_TEMPLATE.format(
            tools_json=json.dumps(self.tools, indent=2),
            skills_context=skills_text,
            current_date=datetime.date.today().isoformat(),
        )
        if self.system_suffix:
            system_prompt += f"\n\n{self.system_suffix}"

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]

        for step in range(1, self.max_iterations + 1):
            response = self._call_llm(messages)
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            logger.debug("[%s] Step %d assistant: %s", self.name, step, content[:200])

            calls = self._parse_tool_calls(content)
            if not calls:
                # No tool calls → final answer
                return content

            # Execute all tool calls in the response
            tool_results: list[str] = []
            for call in calls:
                result = self._execute_tool(call)
                tool_results.append(
                    f'<tool_response>\n{{"name": "{call["name"]}", "result": {json.dumps(result)}}}\n</tool_response>'
                )
                logger.info("[%s] Tool %s → %d chars", self.name, call["name"], len(str(result)))

            messages.append({"role": "user", "content": "\n".join(tool_results)})

        logger.warning("[%s] Max iterations (%d) reached", self.name, self.max_iterations)
        return messages[-2]["content"]  # last assistant message

    # ── Reflection (closed learning loop) ─────────────────────────────────────

    def _reflect(self, task: str, output: str) -> tuple[int, dict]:
        """Ask the LLM to critique its own output. Returns (score, critique_dict)."""
        prompt = _CRITIC_PROMPT.format(task=task, output=output[:3000])
        try:
            resp = self._call_llm(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw = resp.choices[0].message.content or "{}"
            # Strip markdown fences if present
            raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
            critique = json.loads(raw)
            return int(critique.get("score", 5)), critique
        except Exception as exc:
            logger.warning("[%s] Reflection parsing failed: %s", self.name, exc)
            return 7, {}  # assume acceptable on parse failure

    def _extract_and_save_skill(self, task: str, output: str) -> None:
        """Extract a reusable skill from a successful run and persist it."""
        prompt = _SKILL_EXTRACT_PROMPT.format(
            task=task, output_summary=output[:1500]
        )
        try:
            resp = self._call_llm(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw = resp.choices[0].message.content or "{}"
            raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")
            skill = json.loads(raw)
            self._skill_manager.save_skill(skill)
            logger.info("[%s] Skill saved: %s", self.name, skill.get("skill_name"))
        except Exception as exc:
            logger.warning("[%s] Skill extraction failed: %s", self.name, exc)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _call_llm(self, messages: list[dict], temperature: float = 0.7):
        """Call the LLM with automatic fallback to backup models on error."""
        models = [self.model] + config.FALLBACK_MODELS
        last_exc: Exception | None = None
        for model in models:
            try:
                return self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=4096,
                )
            except Exception as exc:
                logger.warning("[%s] Model %s failed: %s – trying next", self.name, model, exc)
                last_exc = exc
        raise RuntimeError(f"All models failed. Last error: {last_exc}")

    @staticmethod
    def _parse_tool_calls(text: str) -> list[dict]:
        """Extract all <tool_call>…</tool_call> blocks from assistant text."""
        pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
        matches = re.findall(pattern, text, re.DOTALL)
        calls: list[dict] = []
        for raw in matches:
            try:
                calls.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                logger.warning("Failed to parse tool_call JSON: %s | %s", raw[:100], exc)
        return calls

    def _execute_tool(self, call: dict) -> Any:
        name = call.get("name", "")
        args = call.get("arguments", {})
        if name not in self._tool_functions:
            return {"error": f"Unknown tool '{name}'"}
        try:
            return self._tool_functions[name](**args)
        except TypeError as exc:
            return {"error": f"Bad arguments for '{name}': {exc}"}
        except Exception as exc:
            logger.error("[tool:%s] Error: %s", name, exc)
            return {"error": str(exc)}
