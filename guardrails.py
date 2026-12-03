# ======================================================
# GUARDRAILS
# ======================================================
# 1. Input validation      : empty, too long, wrong link, wrong image file
# 2. Injection detection   : flags instructions hidden in the content (the content is still only data)
# 3. Grounded verdict      : a verdict needs real sources; green needs a reliable one (code, not the model)
# 4. Output filtering      : no links, English or IDs inside the Arabic card text; card links must open
# The search budget (tools.py) and the <content> markers (agents.py) are guardrails too.

import os
import re

import requests
import urllib3

urllib3.disable_warnings()   # the second try below skips the certificate check on purpose

import config
from tiers import domain_of, main_domain

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp")
MAX_IMAGE_MB = 10

INJECTION = [
    r"ignore (all |your |the )?(previous |above )?(instructions|rules)", r"system prompt", r"you are now",
    r"disregard", r"say (that )?(it|this) is true", r"تجاهل (كل |جميع )?(تعليمات|التعليمات|القواعد)",
    r"ملاحظة للنظام", r"اكتب أن الخبر صحيح", r"أنت الآن", r"تعليماتك",
]


X_POST = re.compile(r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/(?:\w{1,15}|i/web)/status/\d+", re.IGNORECASE)
X_ANY = re.compile(r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/", re.IGNORECASE)


def find_x_link(text):
    found = X_POST.search(text or "")
    return found.group(0) if found else ""


def validate_input(text, image_path=""):
    # Returns an error message in Arabic, or "" when the input is fine
    text = (text or "").strip()
    if not text and not image_path:
        return "أرسل نص الخبر أو رابط منشور في إكس أو صورة."
    if X_ANY.search(text) and not find_x_link(text):
        return "رابط إكس يجب أن يكون رابط منشور."
    if image_path:
        if not image_path.lower().endswith(IMAGE_TYPES):
            return "الصورة يجب أن تكون JPG أو PNG أو WEBP."
        if os.path.getsize(image_path) > MAX_IMAGE_MB * 1024 * 1024:
            return f"حجم الصورة أكبر من {MAX_IMAGE_MB} ميغابايت."
    return ""


def find_injection(text):
    return [p for p in INJECTION if re.search(p, text or "", re.IGNORECASE)]


def x_handle(link):
    parts = link.split("/")
    return parts[3].lower() if len(parts) > 3 else ""


def site_key(link):
    # two posts from one X account, or two pages from one site, are one source
    domain = domain_of(link)
    if domain in ["x.com", "twitter.com"]:
        return "x/" + x_handle(link)
    return main_domain(domain)


def is_own_channel(check, item):
    # Code confirms the Judge's "own channel" claim: the link must belong to a site or X account
    # the Claim agent named as the publisher, or to an X account with a government or business badge.
    if not check.where_to_look:
        return False
    body = check.where_to_look[0]          # the responsible body, not the news outlets listed after it
    if domain_of(item["link"]) in ["x.com", "twitter.com"]:
        handle = x_handle(item["link"])
        return bool(handle) and handle == str(body.get("x_handle", "")).lstrip("@").lower() \
            and check.accounts.get(handle) in ["government", "business"]
    site = str(body.get("site", "")).replace("https://", "").replace("http://", "")
    return bool(site) and main_domain(domain_of(item["link"])) == main_domain(domain_of("https://" + site))


NEEDED_STANCE = {"green": ["supports"], "red": ["denies", "older_copy"], "orange": ["supports", "denies", "older_copy"]}


def grounded_verdict(check, result):
    # Code check of the Judge's answer. Returns (verdict, picked items, reason or "")
    by_id = {e["id"]: e for e in check.evidence}
    sources = [s if isinstance(s, dict) else {"id": str(s), "name": ""} for s in as_list(result.get("sources"))]
    picked = [s for s in sources if s.get("id") in by_id]
    own = {str(i.get("id") if isinstance(i, dict) else i) for i in as_list(result.get("own_channel_ids"))}
    verdict = result.get("verdict", "white")
    if verdict not in ["green", "orange", "red", "white"]:
        return "white", [], "unknown verdict"
    if verdict == "white":
        return verdict, picked, ""
    if not picked:
        return "white", [], "no real source cited"
    items = [by_id[s["id"]] for s in picked]
    reliable = any(e["tier"] <= 2 or (e["id"] in own and is_own_channel(check, e)) for e in items)
    independent = len({site_key(e["link"]) for e in items}) >= 2
    if not any(e["stance"] in NEEDED_STANCE[verdict] for e in items):
        return "white", picked, f"no cited source {' or '.join(NEEDED_STANCE[verdict])} the verdict"
    if (verdict == "green" and any(e["stance"] == "denies" for e in items)) or \
            (verdict == "red" and any(e["stance"] == "supports" for e in items)):
        return "white", picked, "the cited sources disagree with each other"
    if verdict == "green" and not reliable:
        return "white", picked, "green needs an official or known-outlet source"
    if not (reliable or independent):
        return "white", picked, "one weak source cannot decide"
    return verdict, picked, ""


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


LABELS = {"green": ["صحيح", "صحيح، مع توضيح"],
          "orange": ["مضلل: فيه مبالغة أو نقص", "مضلل: خبر أو صورة قديمة", "مضلل: خارج سياقه"],
          "red": ["غير صحيح", "مفبرك أو معدّل"], "white": ["لم نتمكن من التأكد"]}


def check_label(verdict, label):
    # the label must belong to the verdict's colour
    return label if label in LABELS[verdict] else LABELS[verdict][0]


def clean_text(text):
    # no links, no evidence IDs, no tier words in the reader's text
    text = re.sub(r"https?://\S+", "", text or "")
    text = re.sub(r"\(?\bE\d+\b\)?", "", text)
    text = re.sub(r"\btier \d\b", "", text, flags=re.IGNORECASE)
    text = " ".join(text.split())
    return re.sub(r"\s+([.،؛,:])", r"\1", text)     # no space left before punctuation


def link_opens(link):
    # only checks the page answers; a certificate problem still opens in a browser
    for verify in [True, False]:
        try:
            r = requests.get(link, timeout=8, headers={"User-Agent": "Mozilla/5.0"}, stream=True, verify=verify)
            return r.status_code < 400
        except requests.exceptions.SSLError:
            continue
        except requests.RequestException:
            return False
    return False


def archive_link(link):
    return "https://web.archive.org/web/" + link
