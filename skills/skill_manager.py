"""
SkillManager – Hermes closed learning loop persistence layer.

Skills are procedural memories extracted after each successful agent run.
They are stored in skills.json and retrieved by semantic keyword matching
to guide future agent runs.

Lifecycle:
  save_skill()            ← called after quality threshold is met
  get_relevant_skills()   ← called at start of each ReAct loop
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any

import config

logger = logging.getLogger(__name__)


class SkillManager:
    def __init__(self, skills_file: str = config.SKILLS_FILE):
        self._path = skills_file
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        self._skills: list[dict] = self._load()

    # ── Public API ─────────────────────────────────────────────────────────────

    def save_skill(self, skill: dict) -> None:
        """
        Persist a new skill or update an existing one with the same name.
        Expected keys: skill_name, description, steps, tags
        """
        skill = self._normalise(skill)
        if not skill.get("skill_name"):
            logger.warning("[SkillManager] Skill has no name – skipping")
            return

        # Upsert by skill_name
        for i, existing in enumerate(self._skills):
            if existing.get("skill_name") == skill["skill_name"]:
                skill["updated_at"] = datetime.utcnow().isoformat()
                skill["use_count"] = existing.get("use_count", 0) + 1
                self._skills[i] = skill
                self._persist()
                logger.info("[SkillManager] Updated skill: %s", skill["skill_name"])
                return

        skill["created_at"] = datetime.utcnow().isoformat()
        skill["use_count"] = 1
        self._skills.append(skill)
        self._persist()
        logger.info("[SkillManager] Saved new skill: %s", skill["skill_name"])

    def get_relevant_skills(self, task: str, top_k: int = 3) -> list[dict]:
        """Return the top_k skills most relevant to the task (keyword matching)."""
        if not self._skills:
            return []

        task_tokens = set(re.findall(r"\w+", task.lower()))

        def score(skill: dict) -> int:
            tokens = set()
            tokens.update(re.findall(r"\w+", skill.get("description", "").lower()))
            for tag in skill.get("tags", []):
                tokens.update(re.findall(r"\w+", tag.lower()))
            tokens.update(re.findall(r"\w+", skill.get("skill_name", "").lower()))
            return len(task_tokens & tokens)

        ranked = sorted(self._skills, key=score, reverse=True)
        relevant = [s for s in ranked if score(s) > 0][:top_k]
        return relevant

    def list_skills(self) -> list[dict]:
        return list(self._skills)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _load(self) -> list[dict]:
        if not os.path.exists(self._path):
            return []
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("[SkillManager] Could not load skills: %s", exc)
            return []

    def _persist(self) -> None:
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._skills, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            logger.error("[SkillManager] Could not write skills: %s", exc)

    @staticmethod
    def _normalise(skill: dict) -> dict:
        return {
            "skill_name": str(skill.get("skill_name", "")).strip(),
            "description": str(skill.get("description", "")).strip(),
            "steps": [str(s) for s in skill.get("steps", [])],
            "tags": [str(t) for t in skill.get("tags", [])],
        }
