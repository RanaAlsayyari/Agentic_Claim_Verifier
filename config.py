# ======================================================
# SETTINGS
# ======================================================

import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Keys come from .env (never printed, never logged)
for line in open(os.path.join(HERE, ".env"), encoding="utf-8") if os.path.exists(os.path.join(HERE, ".env")) else []:
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        name, value = line.split("=", 1)
        if value.strip() and not os.environ.get(name.strip()):
            os.environ[name.strip()] = value.strip()

GPT_MODEL = "gpt-6.2-astra"

# Search budget, enforced in code (a poisoned post cannot make us run many paid searches)
MAX_X_SEARCHES = 6       # whole check
MAX_WEB_SEARCHES = 5
MAX_PAGES = 3            # pages opened (open_page)
MAX_IMAGE_SEARCHES = 1
MAX_IMAGE_QUESTIONS = 2
MAX_ACCOUNT_LOOKUPS = 6
FIRST_ROUND_SHARE = 0.6  # the first round may use 60% of each budget; the rest is kept for the critique round
MAX_AGENT_STEPS = 4      # tool calls per agent per round
MAX_ROUNDS = 1           # critique rounds

MAX_INPUT_CHARS = 3000   # longer messages are cut

# True = fact-checker sites are blocked (evaluation on AraFacts, so the tool cannot read the answer)
TEST_MODE = False

LOG_DIR = os.path.join(HERE, "runs")
os.makedirs(LOG_DIR, exist_ok=True)
