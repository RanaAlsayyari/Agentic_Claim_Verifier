# ======================================================
# CLAIM CHECK — the shared state every agent reads and writes
# ======================================================

import json
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List

import config


@dataclass
class ClaimCheck:
    user_input: str
    image_path: str = ""
    received: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))  # day the user got it

    # intake
    post_text: str = ""
    message_text: str = ""
    image_text: str = ""
    author: str = ""
    post_date: str = ""
    post_link: str = ""
    image_url: str = ""            # public link, for reverse search
    image_for_reading: str = ""    # link or file data, for GPT to read

    # source check
    source_tier: int = 4
    verified_type: str = ""

    # claim agent
    claims: List[str] = field(default_factory=list)
    claim: str = ""
    claim_when: str = ""
    claim_where: str = ""
    checkable: bool = True
    where_to_look: List[dict] = field(default_factory=list)
    x_task: str = ""
    web_task: str = ""

    # search budget (enforced in tools.py)
    x_searches: int = 0
    web_searches: int = 0
    image_searches: int = 0
    pages: int = 0
    image_questions: int = 0
    account_lookups: int = 0
    accounts: dict = field(default_factory=dict)        # X badge per account, asked once
    account_tiers: dict = field(default_factory=dict)   # X account tier (badge + its website)
    rounds: int = 0

    # tracers and critique
    evidence: List[dict] = field(default_factory=list)   # {id, agent, link, tier, date, stance, note}
    seen_links: List[str] = field(default_factory=list)  # every link a tool returned (grounding check)
    earliest_x: str = ""
    earliest_image: str = ""
    critiques: List[str] = field(default_factory=list)

    # judge and card
    verdict: str = ""
    label: str = ""
    answer: str = ""
    why: str = ""
    clarification: str = ""
    advice: str = ""
    card_sources: List[dict] = field(default_factory=list)
    status: str = "NEW"

    # monitoring
    logs: List[str] = field(default_factory=list)
    tool_calls: List[dict] = field(default_factory=list)   # {tool, args, seconds, ok, result}
    errors: List[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    seconds: float = 0.0

    def __post_init__(self):
        self.lock = threading.Lock()

    def log(self, message):
        entry = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        with self.lock:
            self.logs.append(entry)
        print(entry, flush=True)

    def error(self, where, err):
        text = f"{where}: {type(err).__name__}: {str(err)[:200]}"
        with self.lock:
            self.errors.append(text)
        self.log("ERROR " + text)

    def has_text(self):
        return bool(self.post_text or self.message_text or self.image_text)

    def has_image(self):
        return bool(self.image_for_reading)

    def all_text(self):
        parts = []
        if self.post_text:
            parts.append(f"[X post text]\n{self.post_text}")
        if self.message_text:
            parts.append(f"[Message text]\n{self.message_text}")
        if self.image_text:
            parts.append(f"[Text inside the image]\n{self.image_text}")
        return "\n\n".join(parts)

    def save(self):
        # one JSON file per run: logs, tool calls, errors, time
        data = asdict(self)
        data["image_for_reading"] = data["image_for_reading"][:100]
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + str(abs(hash(self.user_input)))[:6] + ".json"
        path = os.path.join(config.LOG_DIR, name)
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return path
