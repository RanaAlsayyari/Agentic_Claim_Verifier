# ======================================================
# SOURCE TIERS — how much we trust a link or an account
# ======================================================
# Tier 1  Official: government and international bodies (any country), X grey badge
# Tier 2  Known outlets: sites fact-checkers cited as proof in AraFacts (train split)
# Tier 3  Fact-checkers: the 5 AraFacts sites, and any fact-check page; X gold badge
# Tier 4  Everything else
#
# Run once:  python tiers.py   (reads data/AraFacts, writes tiers.json)

import os
import json
from urllib.parse import urlparse, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS_FILE = os.path.join(HERE, "tiers.json")


def domain_of(link):
    return urlparse(link).netloc.lower().replace("www.", "")


def main_domain(domain):
    parts = domain.split(".")
    if len(parts) > 2 and parts[-2] in ["co", "com", "gov", "org", "net", "ac", "edu"]:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def is_official(domain):
    # Only governments can register these endings (cdc.gov, who.int, spa.gov.sa, gouv.fr, go.jp)
    parts = domain.split(".")
    if len(parts) < 2:
        return False
    if parts[-1] in ["gov", "int", "mil"]:
        return True
    return len(parts[-1]) == 2 and parts[-2] in ["gov", "gouv", "gob", "go", "mil"]


def is_fact_check_page(link):
    path = unquote(link).lower()
    return any(word in path for word in ["fact-check", "factcheck", "fact_check", "/tahaqaq", "تحقق", "مزيف", "زائف"])


if os.path.exists(TIERS_FILE):
    _tiers = json.load(open(TIERS_FILE, encoding="utf-8"))
    OUTLETS = set(_tiers["outlets"])
    FACT_CHECKERS = set(_tiers["fact_checkers"])
else:
    OUTLETS, FACT_CHECKERS = set(), set()


def tier_of_link(link):
    domain = domain_of(link)
    if is_official(domain):
        return 1
    if main_domain(domain) in FACT_CHECKERS or is_fact_check_page(link):
        return 3
    if main_domain(domain) in OUTLETS:
        return 2
    return 4


def tier_of_account(verified_type):
    if verified_type == "government":
        return 1
    if verified_type == "business":
        return 3
    return 4


# ------------------------------------------------------
# Build tiers.json from AraFacts 2 (80% train split only)
# ------------------------------------------------------

NOT_SOURCES = ["youtube.com", "youtu.be", "facebook.com", "twitter.com", "x.com", "instagram.com",
               "tiktok.com", "t.co", "t.me", "goo.gl", "perma.cc", "archive.ph", "archive.fo",
               "archive.vn", "archive.org", "archive.is", "ghostarchive.org", "google.com",
               "wikipedia.org", "blogspot.com", "flickr.com", "imdb.com", "alamy.com",
               "gettyimages.com", "gettyimages.ae", "gettyimages.fr", "afpforum.com", "apimages.com"]

# Tabloids and state media: cited as where a rumour started, not as proof
NOT_RELIABLE = ["dailymail.co.uk", "thesun.co.uk", "mirror.co.uk", "rt.com", "sputniknews.com",
                "sana.sy", "aps.dz", "wafa.ps", "ahram.org.eg", "akhbarelyom.com", "albayan.ae",
                "alhurra.com"]


def build():
    import ast
    import pandas as pd
    from collections import Counter

    data = pd.read_csv(os.path.join(HERE, "data", "AraFacts", "Dataset", "AraFacts 2", "AraFacts 2.csv"))
    train = data.sample(frac=0.8, random_state=42)

    fact_checkers = set()
    for name in data["source"].unique():
        urls = data[data["source"] == name]["source_url"].dropna()
        fact_checkers.add(Counter(main_domain(domain_of(u)) for u in urls).most_common(1)[0][0])

    counts = Counter()
    for cell in train["evidence_urls"]:
        try:
            links = ast.literal_eval(cell)
        except Exception:
            links = []
        for link in links:
            counts[main_domain(domain_of(link))] += 1

    outlets = []
    for domain, n in counts.most_common():
        if n < 50:
            break
        if domain in NOT_SOURCES or domain in NOT_RELIABLE or domain in fact_checkers or is_official(domain):
            continue
        outlets.append(domain)

    json.dump({"fact_checkers": sorted(fact_checkers), "outlets": outlets},
              open(TIERS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(fact_checkers), "fact-checkers,", len(outlets), "outlets ->", TIERS_FILE)


if __name__ == "__main__":
    build()
