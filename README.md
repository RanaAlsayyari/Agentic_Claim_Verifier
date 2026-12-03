# Arabic Claim Checker

Checks a claim shared on X or WhatsApp (text and images) and returns a short Arabic verdict card with one or two sources.

| Verdict | Meaning |
|---|---|
| 🟢 صحيح | True (sometimes with a short clarification) |
| 🟠 مضلل | The core is real, but the meaning is changed: exaggerated, old, or out of context |
| 🔴 غير صحيح | False |
| ⚪ لم نتمكن من التأكد | Not enough reliable evidence |

## Problem

False news spreads fastest in family WhatsApp groups. Older readers have no quick way to check it. Checking means tracing a post to its first appearance, finding the official source, and comparing the details. This is a chain of searches and judgements, not one lookup, so it suits agents that use tools.

**Users:** anyone who receives a claim, written first for older readers who are not technical.

## Project structure

```
app.py          web page (Flask)
index.html      the page
workflow.py     the order of steps, the fast path, the verdict card
agents.py       the six agents and their instructions
tools.py        the tools the agents call, with input checks and search limits
guardrails.py   input checks, injection flag, grounded verdict, output filter
tiers.py        source reliability tiers, built from AraFacts
tiers.json      the built tier list
state.py        the shared state of one check, and its log
config.py       model, search limits, test mode
evaluate.py     tests, demo cases, AraFacts evaluation
diagram.svg     workflow diagram
.env.example    the keys to fill in
runs/           one JSON log per check
```

## Architecture

![Workflow](diagram.svg)

## Workflow

1. **Guardrails in:** reject empty or invalid input, and flag hidden instructions.
2. **Intake and source check:** read the X post and the text in the image, and find the account's badge. These run in parallel.
3. **Claim agent:** state the main claim and plan where it would be published first.
4. **Decision point:**
   - If an official account, or the responsible body's own verified account, posted its own news, take the **fast path** to the Judge. This also applies when the sender adds only a short question.
   - Otherwise, run the three tracers in parallel.
5. **Critique:** if evidence is missing or conflicting, send the tracers back once.
6. **Judge:** gives the verdict from the evidence only.
7. **Guardrails out:** code checks the sources before the card is shown.

## Agents

| Agent | Pattern | Role | Tools |
|---|---|---|---|
| Claim agent | Plan-and-Execute (planner) | Finds the main claim, when and where, and who would publish it first | none |
| X tracer | ReAct | Finds the first post, official posts, denials | `search_x`, `get_account`, `open_page` |
| Web agent | ReAct | Finds official pages and reliable reports | `web_search`, `open_page` |
| Image tracer | ReAct | Finds earlier copies of the image | `reverse_image_search`, `look_at_image` |
| Critique | Reflection | Finds gaps and conflicts, and sends the tracers back | none |
| Judge | Grounded, read only | Gives the verdict from the evidence | none |

**Why several agents:** each step needs different tools and a different way of judging. Separate agents can run in parallel. The judge also never sees raw search results, only checked evidence.

## Source tiers

| Tier | Sources |
|---|---|
| 1 | Official: government and international domains in any country (`.gov`, `.gov.sa`, `.int`), the X government badge |
| 2 | The 45 news outlets that fact-checkers cited most as proof in AraFacts |
| 3 | Fact-checkers and fact-check pages; the X business badge (a business account whose website is a Tier 2 outlet counts as Tier 2) |
| 4 | Everything else |

## Guardrails

- **Input validation:**
  - Empty input is rejected.
  - X links must be links to a post.
  - Images are checked for type and size.
  - A long message from the sender is cut.
- **Prompt injection:**
  - Our rules go in the instructions.
  - Shared content goes inside `<content>` markers as data.
  - Hidden instructions are flagged and logged.
- **Limits per check, in code:**
  - X: 6 searches.
  - Web: 5 searches.
  - Pages: 3.
  - Account lookups by the agents: 6.
  - Image: 1 search and 2 questions.
  - The first round keeps part of each limit for the critique round.
- **Tool input checks:**
  - X date operators are moved to the date fields, and wrong dates are dropped.
  - The agent is told what was fixed.
  - A tool error goes back to the agent as a message.
- **Grounded verdict:**
  - An evidence link counts only if a tool returned it, or a page really opened.
  - Code sets the tier, not the model.
  - The cited sources must match the verdict and not contradict each other.
  - Green needs an official or known-outlet source. The subject's own site or account counts as official only when it belongs to the body the Claim agent named first as responsible.
  - One weak source cannot decide.
- **Output filtering:**
  - No links or IDs inside the Arabic text.
  - The label must match the colour.
  - A card link that does not open gets an archived copy under it.

## Logging

Each check writes `runs/<time>.json` with:
- every step;
- every tool call, with its time and result;
- errors;
- the search counts;
- the total time.

## Technologies

- Python
- Flask
- OpenAI Responses API (`gpt-6-luna`, function calling, web search, image input)
- X API v2 (full-archive search)
- FxTwitter
- SerpApi Google Lens
- AraFacts 2 (Sheikh Ali et al., 2021)

## Setup

```
pip install -r requirements.txt
copy .env.example .env
```

Fill in `.env`: `X_BEARER_TOKEN`, `OPENAI_TEST_KEY`, `SERPAPI_KEY`.

To rebuild the tiers (optional):

```
git clone https://gitlab.com/bigirqu/AraFacts.git data/AraFacts
python tiers.py
```

## Run

```
python app.py
```

Open http://127.0.0.1:5000.

From the command line:

```
python workflow.py "رابط منشور إكس أو نص الخبر"
```


## Future improvements

- Video Support.
- Support platforms other than X (e.g. Instagram, Tiktok)
- A larger evaluation per label.
- Publishing it in a WhatsApp bot.
- Reverse search for images uploaded from WhatsApp, which need a public link.

## Acknowledgment

Built as the final project of the **Advanced Agentic AI Systems Engineering** bootcamp by [SDAIA Academy](https://github.com/SDAIAAcademy).
