# ======================================================
# TOOLS — what the agents can call
# ======================================================
# Part 1: plain functions that call the outside services.
# Part 2: the same functions as agent tools. Each one checks its input,
#         enforces the search budget, logs the call, and answers the agent
#         in plain words (also when something goes wrong), so the agent can fix its next call.

import base64
import html
import os
import re
import time
from datetime import datetime, timedelta, timezone

import requests
from openai import OpenAI

import config
from tiers import tier_of_link, tier_of_account, FACT_CHECKERS

gpt = OpenAI(api_key=os.environ.get("OPENAI_TEST_KEY"))
TIMEOUT = 30


# ======================================================
# PART 1 — plain functions
# ======================================================

def get_post(link):
    # X post through FxTwitter (free, no key)
    post_id = link.split("/status/")[1].split("/")[0].split("?")[0]
    tweet = requests.get(f"https://api.fxtwitter.com/status/{post_id}", timeout=TIMEOUT).json()["tweet"]
    photos = [p["url"] for p in (tweet.get("media") or {}).get("photos", [])]
    return {"text": tweet["text"], "date": tweet["created_at"], "author": tweet["author"]["screen_name"],
            "photos": photos, "link": f"https://x.com/{tweet['author']['screen_name']}/status/{post_id}"}


def search_x(query, start_time=None, end_time=None, max_results=10):
    # X API full-archive search, newest first. Dates go in start_time / end_time, never in the query.
    params = {"query": query, "max_results": max_results,
              "tweet.fields": "created_at,author_id", "expansions": "author_id", "user.fields": "username"}
    if start_time:
        params["start_time"] = start_time
    if end_time:
        params["end_time"] = end_time
    for attempt in range(3):
        r = requests.get("https://api.x.com/2/tweets/search/all", params=params, timeout=TIMEOUT,
                         headers={"Authorization": f"Bearer {os.environ.get('X_BEARER_TOKEN')}"})
        if r.status_code != 429:      # 429 = too many requests at once: wait and retry
            break
        time.sleep(2 + attempt * 2)
    data = r.json()
    if "errors" in data and "data" not in data:
        raise ValueError(str(data["errors"])[:300])
    if "title" in data and "data" not in data:
        raise ValueError(f"{data.get('title')}: {data.get('detail')}")
    users = {u["id"]: u["username"] for u in data.get("includes", {}).get("users", [])}
    return [{"date": p["created_at"], "author": users.get(p["author_id"], ""), "text": p["text"],
             "link": f"https://x.com/{users.get(p['author_id'], 'i')}/status/{p['id']}"}
            for p in data.get("data", [])]


def get_account(username):
    data = requests.get(f"https://api.x.com/2/users/by/username/{username}", timeout=TIMEOUT,
                        params={"user.fields": "name,verified_type,description,url,entities"},
                        headers={"Authorization": f"Bearer {os.environ.get('X_BEARER_TOKEN')}"}).json()
    user = data.get("data", {})
    urls = user.get("entities", {}).get("url", {}).get("urls", [])
    website = urls[0].get("expanded_url", "") if urls else ""
    return {"username": username, "name": user.get("name", ""), "website": website,
            "verified_type": user.get("verified_type") or "none", "description": user.get("description", "")}


def tier_of_x_account(account):
    # A business-badge account whose own website is a known outlet counts as that outlet:
    # @Reuters -> reuters.com -> tier 2. Otherwise the badge decides.
    tier = tier_of_account(account["verified_type"])
    if account["verified_type"] == "business" and account.get("website") and tier_of_link(account["website"]) == 2:
        tier = 2      # only known outlets; official (tier 1) needs X's government badge
    return tier


def web_search(question):
    # GPT web search. Returns the answer and the links it cited.
    tool = {"type": "web_search"}
    if config.TEST_MODE:
        tool["filters"] = {"blocked_domains": sorted(FACT_CHECKERS)}
    response = gpt.responses.create(model=config.GPT_MODEL, tools=[tool], input=question)
    links = []
    for item in response.output:
        if item.type == "message":
            for part in item.content:
                for note in getattr(part, "annotations", None) or []:
                    if note.type == "url_citation" and note.url not in links:
                        links.append(note.url)
    return response.output_text, links


def image_file_to_url(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")


def read_image(image_url, question):
    # We download the image ourselves: OpenAI's own download of X photos sometimes times out
    if image_url.startswith("http"):
        r = requests.get(image_url, timeout=TIMEOUT)
        r.raise_for_status()
        kind = r.headers.get("Content-Type", "image/jpeg").split(";")[0]
        image_url = f"data:{kind};base64," + base64.b64encode(r.content).decode("utf-8")
    response = gpt.responses.create(model=config.GPT_MODEL, input=[{"role": "user", "content": [
        {"type": "input_text", "text": question},
        {"type": "input_image", "image_url": image_url}]}])
    return response.output_text


def reverse_image_search(image_url, max_results=10):
    # Google Lens through SerpApi. Needs a public image link.
    data = requests.get("https://serpapi.com/search.json", timeout=TIMEOUT, params={
        "engine": "google_lens", "url": image_url, "type": "exact_matches",
        "api_key": os.environ.get("SERPAPI_KEY")}).json()
    if "error" in data and "exact_matches" not in data:
        raise ValueError(data["error"])
    return [{"title": m.get("title", ""), "source": m.get("source", ""), "link": m.get("link", ""),
             "date": m.get("date", "")} for m in data.get("exact_matches", [])[:max_results]]


# ======================================================
# PART 2 — agent tools
# ======================================================

def clean_x_query(query):
    # Fixes the mistakes models make with X search, before X sees them.
    # Returns (query, start_time, end_time, notes for the agent)
    notes = []
    start_time = end_time = None
    for op, name in [("since", "start_time"), ("until", "end_time")]:
        found = re.search(rf"\b{op}:(\d{{4}}-\d{{2}}-\d{{2}})", query)
        if found:
            if name == "start_time":
                start_time = found.group(1) + "T00:00:00Z"
            else:
                end_time = found.group(1) + "T00:00:00Z"
            query = query.replace(found.group(0), "")
            notes.append(f"'{op}:' is not allowed in X API queries; it was moved to {name}.")
    query = query.replace("#", " ")
    query = " ".join(query.split())
    if "is:retweet" not in query:
        query += " -is:retweet"
    return query[:500], start_time, end_time, notes


def check_time(value, name, notes):
    # X wants YYYY-MM-DDTHH:MM:SSZ, after 2006-03-21, and end_time in the past
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        value += "T00:00:00Z"
    value = re.sub(r"\.\d+Z$", "Z", value)       # X's own dates end in .000Z
    try:
        moment = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        notes.append(f"{name} '{value}' was ignored: use YYYY-MM-DDTHH:MM:SSZ.")
        return None
    if moment < datetime(2006, 3, 22, tzinfo=timezone.utc):
        notes.append(f"{name} was before X existed; ignored.")
        return None
    if moment > datetime.now(timezone.utc) - timedelta(seconds=30):
        notes.append(f"{name} was in the future; ignored.")
        return None
    return value


def seen(check, links):
    with check.lock:
        for link in links:
            if link and link not in check.seen_links:
                check.seen_links.append(link)


def timed(check, tool, args, fn):
    # Runs one tool call, records time, success and the start of the result,
    # and turns errors into a message for the agent
    start = time.time()
    try:
        result = fn()
        ok = True
    except Exception as err:
        check.error(tool, err)
        result = f"Tool error: {type(err).__name__}: {str(err)[:300]}. Change the input and try again, or stop."
        ok = False
    with check.lock:
        check.tool_calls.append({"tool": tool, "args": args, "seconds": round(time.time() - start, 1),
                                 "ok": ok, "result": str(result)[:300]})
    return result


def use_budget(check, counter, limit):
    # Returns the call number, or 0 when the limit is reached.
    # The first round keeps part of the budget for the critique round.
    with check.lock:
        if check.rounds == 0:
            limit = max(1, round(limit * config.FIRST_ROUND_SHARE))
        if getattr(check, counter) >= limit:
            return 0
        setattr(check, counter, getattr(check, counter) + 1)
        return getattr(check, counter)


FACT_CHECK_HANDLES = ["misbar", "fatabyyano", "afpfact", "factuel", "verify", "maharat", "factcheck"]


def account_badge(check, username):
    # X account badge, asked once per account per check
    username = username.lstrip("@").lower()
    with check.lock:
        if username in check.accounts:
            return check.accounts[username]
    account = get_account(username)
    with check.lock:
        check.accounts[username] = account["verified_type"]
        check.account_tiers[username] = tier_of_x_account(account)
    return account["verified_type"]


def account_tier(check, username):
    username = username.lstrip("@").lower()
    account_badge(check, username)
    return check.account_tiers.get(username, 4)


def tool_search_x(check, query, start_time="", end_time=""):
    n = use_budget(check, "x_searches", config.MAX_X_SEARCHES)
    if not n:
        return "Search limit reached for now. Do not search X again; give your final answer."
    query, since, until, notes = clean_x_query(query)
    start_time = check_time(start_time, "start_time", notes) or since
    end_time = check_time(end_time, "end_time", notes) or until
    check.log(f"X search {n}/{config.MAX_X_SEARCHES}: {query} | from {start_time} to {end_time}")

    def run():
        posts = search_x(query, start_time, end_time)
        if config.TEST_MODE:      # fact-checkers' own accounts would give the answer away
            posts = [p for p in posts if not any(h in p["author"].lower() for h in FACT_CHECK_HANDLES)
                     and not any(fc in p["text"] for fc in FACT_CHECKERS)]
        seen(check, [p["link"] for p in posts])
        text = "\n".join(notes)
        if not posts:
            return text + "\nNo posts. Use 2 to 4 key words without quotes, or another wording. Use from:<handle> only for a handle you are sure of."
        lines = [f"{p['date']} | @{p['author']} | {p['link']} | {p['text'][:280]}" for p in posts]
        return text + f"\n{len(posts)} posts, newest first:\n" + "\n".join(lines)

    return timed(check, "search_x", {"query": query, "start_time": start_time, "end_time": end_time}, run)


def tool_get_account(check, username):
    username = username.lstrip("@").strip()
    if not re.fullmatch(r"\w{1,15}", username):
        return "Not a valid X username."
    if not use_budget(check, "account_lookups", config.MAX_ACCOUNT_LOOKUPS):
        return "Account lookup limit reached. Give your final answer."

    def run():
        account = get_account(username)
        tier = tier_of_x_account(account)
        with check.lock:
            check.accounts[username.lower()] = account["verified_type"]
            check.account_tiers[username.lower()] = tier
        return (f"@{username}: {account['name']} | badge: {account['verified_type']} | website: {account['website']} "
                f"| tier {tier} | bio: {account['description'][:200]}")

    return timed(check, "get_account", {"username": username}, run)


def tool_web_search(check, question):
    n = use_budget(check, "web_searches", config.MAX_WEB_SEARCHES)
    if not n:
        return "Search limit reached for now. Do not search the web again; give your final answer."
    check.log(f"Web search {n}/{config.MAX_WEB_SEARCHES}: {question}")

    def run():
        answer, links = web_search(question[:400])
        if config.TEST_MODE:
            links = [l for l in links if tier_of_link(l) != 3]
        seen(check, links)
        listed = "\n".join(f"- {l} (tier {tier_of_link(l)})" for l in links) or "- none"
        return f"{answer}\n\nLinks cited:\n{listed}"

    return timed(check, "web_search", {"question": question}, run)


def download_page(link):
    # Returns (final link, text) or (final link, "") when the page cannot be read directly
    try:
        r = requests.get(link, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    except requests.RequestException:
        return link, ""          # some sites block plain downloads or have certificate problems
    if r.status_code >= 400:
        return r.url, ""
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S)
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())
    return r.url, (text[:4000] if len(text) > 800 else "")


def tool_open_page(check, link):
    link = link.strip()
    if not link.startswith("http"):
        return "Give a full link starting with http."
    if config.TEST_MODE and tier_of_link(link) == 3:
        return "Fact-checker pages are blocked in test mode."
    n = use_budget(check, "pages", config.MAX_PAGES)
    if not n:
        return "Page limit reached for now. Give your final answer."
    check.log(f"Open page {n}/{config.MAX_PAGES}: {link[:100]}")

    def run():
        final, text = download_page(link)
        if config.TEST_MODE and tier_of_link(final) == 3:
            return "This link leads to a fact-checker page, blocked in test mode."
        if text:
            seen(check, [link, final])     # the page really opened
            return f"Page: {final} (tier {tier_of_link(final)})\n{text}"
        # The page needs a browser. A web search reads it; only the links that search cites count as sources.
        if not use_budget(check, "web_searches", config.MAX_WEB_SEARCHES):
            return "The page could not be read directly, and the web search limit is reached."
        answer, links = web_search(f"What does this page say? Report names, numbers and dates exactly: {final}")
        if config.TEST_MODE:
            links = [l for l in links if tier_of_link(l) != 3]
        seen(check, links)
        listed = "\n".join(f"- {l} (tier {tier_of_link(l)})" for l in links) or "- none"
        return f"Search summary of the page (not the page itself; use only the links below as sources):\n{answer}\n\nLinks cited:\n{listed}"

    return timed(check, "open_page", {"link": link}, run)


def tool_reverse_image_search(check):
    if not check.image_url:
        return "No public image link for this content, so reverse search is not possible."
    if not use_budget(check, "image_searches", config.MAX_IMAGE_SEARCHES):
        return "Reverse image search was already used. Give your final answer."
    check.log("Reverse image search")

    def run():
        matches = reverse_image_search(check.image_url)
        if config.TEST_MODE:
            matches = [m for m in matches if tier_of_link(m["link"]) != 3]
        seen(check, [m["link"] for m in matches])
        if not matches:
            return "No pages found with the same image."
        return "\n".join(f"{m['date'] or 'no date'} | {m['source']} | {m['link']} (tier {tier_of_link(m['link'])}) | {m['title']}"
                         for m in matches)

    return timed(check, "reverse_image_search", {}, run)


def tool_look_at_image(check, question):
    if not check.image_for_reading:
        return "There is no image."
    if not use_budget(check, "image_questions", config.MAX_IMAGE_QUESTIONS):
        return "Image question limit reached. Give your final answer."
    return timed(check, "read_image", {"question": question},
                 lambda: read_image(check.image_for_reading, question[:300]))


# Tool definitions the agents see (OpenAI function tools)
TOOLS = {
    "search_x": {
        "run": tool_search_x,
        "schema": {"type": "function", "name": "search_x",
                   "description": "Search all X (Twitter) posts since 2006, newest first. Put dates in start_time/end_time, never in the query. To find the first post of a claim, search again with end_time = the oldest post date found.",
                   "parameters": {"type": "object", "properties": {
                       "query": {"type": "string", "description": "2 to 4 key words in the claim's language. Optional: from:<handle>."},
                       "start_time": {"type": "string", "description": "YYYY-MM-DDTHH:MM:SSZ or empty"},
                       "end_time": {"type": "string", "description": "YYYY-MM-DDTHH:MM:SSZ or empty"}},
                       "required": ["query", "start_time", "end_time"], "additionalProperties": False}}},
    "get_account": {
        "run": tool_get_account,
        "schema": {"type": "function", "name": "get_account",
                   "description": "Look up an X account: name, badge (government = official) and bio.",
                   "parameters": {"type": "object", "properties": {"username": {"type": "string"}},
                                  "required": ["username"], "additionalProperties": False}}},
    "web_search": {
        "run": tool_web_search,
        "schema": {"type": "function", "name": "web_search",
                   "description": "Search the web. Returns an answer and the links it cited, each with its tier.",
                   "parameters": {"type": "object", "properties": {"question": {"type": "string"}},
                                  "required": ["question"], "additionalProperties": False}}},
    "open_page": {
        "run": tool_open_page,
        "schema": {"type": "function", "name": "open_page",
                   "description": "Open a link (a news page, an official page, or a t.co link inside a post) and read what it says.",
                   "parameters": {"type": "object", "properties": {"link": {"type": "string"}},
                                  "required": ["link"], "additionalProperties": False}}},
    "reverse_image_search": {
        "run": tool_reverse_image_search,
        "schema": {"type": "function", "name": "reverse_image_search",
                   "description": "Find web pages with the same image (Google Lens), with dates. Can be used once.",
                   "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    "look_at_image": {
        "run": tool_look_at_image,
        "schema": {"type": "function", "name": "look_at_image",
                   "description": "Ask a question about the image (place, signs, logos, weather, watermark, date stamp).",
                   "parameters": {"type": "object", "properties": {"question": {"type": "string"}},
                                  "required": ["question"], "additionalProperties": False}}},
}
