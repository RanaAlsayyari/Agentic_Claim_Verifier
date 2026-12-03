# ======================================================
# WORKFLOW — plain code decides the order
# ======================================================
#
#  Input -> Intake -> Source check -> Claim agent
#        -> [official own post? fast path]
#        -> X tracer | Web agent | Image tracer   (in parallel)
#        -> Critique  (not enough? tracers again, max MAX_ROUNDS)
#        -> Judge -> code checks -> card

import time
from concurrent.futures import ThreadPoolExecutor

import config
import agents
import guardrails
from state import ClaimCheck
from tiers import tier_of_account
from tools import get_post, get_account, read_image, image_file_to_url

COLOURS = {"green": "🟢", "orange": "🟠", "red": "🔴", "white": "⚪"}


def intake(check):
    x_link = guardrails.find_x_link(check.user_input)
    if x_link:
        try:
            post = get_post(x_link)
        except Exception as err:
            check.error("get_post", err)
            raise ValueError("post not found") from err
        check.post_text, check.author, check.post_date, check.post_link = post["text"], post["author"], post["date"], post["link"]
        if post["photos"]:
            check.image_url = check.image_for_reading = post["photos"][0]
        check.log(f"Intake: X post by @{check.author} on {check.post_date}.")
    words = [w for w in check.user_input.split() if not (x_link and x_link in w)]   # drop the link and its ?s=20
    check.message_text = " ".join(words)[:config.MAX_INPUT_CHARS]
    if check.image_path:
        check.image_for_reading = image_file_to_url(check.image_path)

    # image reading and source check at the same time
    def read():
        text = read_image(check.image_for_reading,
                          "1. Copy all text written in this image, word for word (or NONE). "
                          "2. Then one line starting with 'IMAGE SHOWS:' describing what the image shows.")
        return text.replace("NONE", "").strip()

    def source():
        account = get_account(check.author)
        return account["verified_type"]

    with ThreadPoolExecutor() as pool:
        image_job = pool.submit(read) if check.has_image() else None
        source_job = pool.submit(source) if check.author else None
        if image_job:
            try:
                check.image_text = image_job.result()
            except Exception as err:          # the check goes on without the image text
                check.error("read_image", err)
        if source_job:
            check.verified_type = source_job.result()
            check.source_tier = tier_of_account(check.verified_type)
    check.log(f"Source check: @{check.author or '-'} badge {check.verified_type or '-'} -> tier {check.source_tier}")


def run_tracers(check, x_task, web_task, image_task=""):
    jobs = []
    with ThreadPoolExecutor() as pool:
        if x_task:
            jobs.append(pool.submit(agents.x_tracer, check, x_task))
        if web_task:
            jobs.append(pool.submit(agents.web_agent, check, web_task))
        if image_task and check.has_image():
            jobs.append(pool.submit(agents.image_tracer, check, image_task))
        for job in jobs:
            try:
                job.result()
            except Exception as err:          # one tracer failing does not stop the others
                check.error("tracer", err)


def run(user_input, image_path="", received=""):
    # received: the day the user got the message (default today); the evaluation passes the claim's date
    check = ClaimCheck(user_input=(user_input or "").strip(), image_path=image_path)
    if received:
        check.received = received

    problem = guardrails.validate_input(check.user_input, image_path)
    if problem:
        check.status, check.verdict, check.label, check.answer = "INVALID", "", "", problem
        check.log(f"Input rejected: {problem}")
        return finish(check)

    try:
        intake(check)
        hits = guardrails.find_injection(check.all_text())
        if hits:
            check.log(f"Guardrail: hidden instructions found in the content ({len(hits)}); treated as data only.")

        agents.claim_agent(check)

        if not check.checkable:
            check.verdict, check.label = "white", "لم نتمكن من التأكد"
            check.answer = "هذا رأي أو سخرية أو توقع، وليس خبرًا يمكن التحقق منه."
            return finish(check)

        # fast path: an official account (grey badge), or the claim subject's own badge-checked account
        # (named by the Claim agent as the publisher), posting its own news with nothing added by the sender
        body = str(check.where_to_look[0].get("x_handle", "")).lstrip("@").lower() if check.where_to_look else ""
        own_account = check.verified_type in ["government", "business"] and check.author.lower() == body
        adds_nothing = len(check.message_text.split()) <= 5      # e.g. "هل هذا صحيح؟"
        if (check.source_tier == 1 or own_account) and check.post_link and adds_nothing:
            check.seen_links.append(check.post_link)
            check.evidence.append({"id": "E1", "agent": "Source check", "link": check.post_link, "tier": 1,
                                   "date": check.post_date, "stance": "supports",
                                   "note": "The claim subject's own official account posted this itself."})
            check.log("Fast path: official account's own post -> Judge.")
        else:
            run_tracers(check, check.x_task, check.web_task,
                        "Find where this image appeared before, and whether it shows what the content says.")
            while check.rounds < config.MAX_ROUNDS:
                review = agents.critique(check)
                check.rounds += 1
                if agents.is_true(review.get("enough")):
                    break
                run_tracers(check, review.get("x_task", ""), review.get("web_task", ""))

        result = agents.judge(check)
        verdict, picked, reason = guardrails.grounded_verdict(check, result)
        if reason:
            check.log(f"Guardrail: Judge said {result.get('verdict')} -> white ({reason}).")
        check.verdict = verdict
        if verdict == result.get("verdict"):
            check.label = guardrails.check_label(verdict, result.get("label"))
            check.answer = guardrails.clean_text(str(result.get("answer") or ""))
            check.why = guardrails.clean_text(str(result.get("why") or ""))
            check.clarification = guardrails.clean_text(str(result.get("clarification") or ""))
            check.advice = guardrails.clean_text(str(result.get("advice") or ""))
        else:
            check.label = "لم نتمكن من التأكد"
            check.answer = "لم نجد مصدرًا موثوقًا يكفي لتأكيد الخبر أو نفيه."
            check.advice = "تمهّل قبل إعادة نشر الخبر حتى يصدر عن جهة موثوقة."
        by_id = {e["id"]: e for e in check.evidence}
        picked = sorted(picked, key=lambda s: by_id[s["id"]]["tier"])[:2]
        check.card_sources = [{"name": guardrails.clean_text(str(s.get("name") or "")), "link": by_id[s["id"]]["link"]}
                              for s in picked] if verdict != "white" else []
        check.status = "DONE"
    except Exception as err:
        check.error("workflow", err)
        check.status, check.verdict, check.label = "FAILED", "", ""
        check.answer = ("لم نجد المنشور؛ ربما حُذف أو الرابط غير صحيح." if str(err) == "post not found"
                        else "تعذّر إكمال التحقق الآن. حاول مرة أخرى بعد قليل.")
    return finish(check)


def finish(check):
    # links on the card must open; if not, give an archived copy
    with ThreadPoolExecutor() as pool:
        opens = list(pool.map(lambda s: guardrails.link_opens(s["link"]), check.card_sources))
    for source, ok in zip(check.card_sources, opens):
        source["opens"] = ok
        if not ok:
            check.log(f"Guardrail: link did not open, archive added: {source['link'][:80]}")
            source["archive"] = guardrails.archive_link(source["link"])
    check.seconds = round(time.time() - check.started, 1)
    check.log(f"Done in {check.seconds} s | X searches {check.x_searches} | web searches {check.web_searches} | "
              f"tool calls {len(check.tool_calls)} | errors {len(check.errors)}")
    check.save()
    return check


def card(check):
    if not check.verdict:
        return check.answer
    text = f"{COLOURS[check.verdict]} {check.label}\n{check.answer}"
    if check.why:
        text += f"\n\nلماذا؟\n{check.why}"
    if check.clarification:
        text += f"\n\nتوضيح: {check.clarification}"
    for source in check.card_sources:
        text += f"\n\nالمصدر: {source['name']}\n{source['link']}"
        if source.get("archive"):
            text += f"\nإن لم يفتح الرابط: {source['archive']}"
    if check.advice:
        text += f"\n\n{check.advice}"
    return text


if __name__ == "__main__":
    import sys
    print("\n" + card(run(" ".join(sys.argv[1:]))))
