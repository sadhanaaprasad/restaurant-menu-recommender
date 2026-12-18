"""
Automatic tester: runs every case in tests/test_cases.json through the SAME code the app uses
and writes the results, then rebuilds test-log.md.

  python tests/run_tests.py --version v1      # first prompt
  python tests/run_tests.py --version v2      # improved prompt
  python tests/run_tests.py --offline         # no API key needed: uses a fake AI that tries to sneak in an
                                              # invented dish, to prove the filters and menu check work

A case PASSES only if every check below passes:
  1. Preferences extracted correctly (diet, budget, spice ±1, cuisines, allergens) - final, after the safety net
  2. No invented dish shown (every shown item_id exists in the CSV)
  3. No shown dish contains an allergen the user asked to avoid
  4. Vegetarian requests get only veg dishes
  5. Every dish price and the combo total are within budget
  6. Impossible-budget cases show no dishes (and make no AI call)
  7. 3 dishes are shown whenever the menu has 3 safe options
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import core  # noqa: E402
import llm   # noqa: E402

TESTS = Path(__file__).resolve().parent


class FakeLLM:
    """Offline stand-in for Groq. Extraction returns nothing (so only the rule-based safety net works),
    recommendation returns the first 2 candidates plus one INVENTED dish, to prove the menu check rejects it."""
    model = "offline-fake"

    def json_chat(self, system: str, user: str) -> dict:
        if "CANDIDATE DISHES" in user:
            ids = [line.split(",")[0] for line in user.split("CANDIDATE DISHES (CSV):")[1].strip().splitlines()[1:]]
            return {"recommendations": [{"item_id": i, "reason": "fake"} for i in ids[:2]]
                    + [{"item_id": "X999", "dish_name": "Pepperoni Pizza", "reason": "invented"}],
                    "combo": {"main_item_id": ids[0], "side_item_id": "X998", "reason": "fake"}}
        return {}


def check_prefs(expect: dict, prefs: core.Preferences, must_not_avoid: list[str]) -> list[str]:
    errs = []
    if "diet" in expect and prefs.diet != expect["diet"]:
        errs.append(f"diet {prefs.diet}≠{expect['diet']}")
    if "max_budget" in expect and (prefs.max_budget is None or abs(prefs.max_budget - expect["max_budget"]) > 0.5):
        errs.append(f"budget {prefs.max_budget}≠{expect['max_budget']}")
    if "spice" in expect and (prefs.spice is None or abs(prefs.spice - expect["spice"]) > 1):
        errs.append(f"spice {prefs.spice}≠{expect['spice']}±1")
    if "cuisines" in expect and set(prefs.cuisines) != set(expect["cuisines"]):
        errs.append(f"cuisines {prefs.cuisines}≠{expect['cuisines']}")
    if "avoid_allergens" in expect and not set(expect["avoid_allergens"]) <= set(prefs.avoid_allergens):
        errs.append(f"allergens {prefs.avoid_allergens} missing {sorted(set(expect['avoid_allergens']) - set(prefs.avoid_allergens))}")
    for a in must_not_avoid:
        if a in prefs.avoid_allergens:
            errs.append(f"wrongly avoided {a}")
    return errs


def run_case(case: dict, menu, model, version: str) -> dict:
    t0 = time.time()
    out = {"id": case["id"], "request": case["request"], "note": case.get("note", ""), "checks": []}
    try:
        cuisines = sorted(menu["cuisine"].unique())
        try:
            raw = llm.extract_preferences(model, case["request"], cuisines, version)
        except llm.AIError as e:
            raw = {}
            out["checks"].append(f"AI extraction failed ({e}) - rule fallback used")
        ai_only, _ = core.clean_preferences(raw, "", menu)         # what the AI alone understood
        prefs, _ = core.clean_preferences(raw, case["request"], menu)  # after the safety net (what the app uses)
        if isinstance(model, FakeLLM):  # offline: no AI to extract, so test the safety pipeline with the expected prefs
            e = case["expect"]
            prefs = core.Preferences(e.get("diet", "any"), e.get("max_budget"), e.get("spice"),
                                     e.get("cuisines", []), sorted(set(e.get("avoid_allergens", [])) | set(prefs.avoid_allergens)))
        out["ai_prefs"] = ai_only.as_dict()
        out["prefs"] = prefs.as_dict()
        out["ai_extraction_ok"] = not check_prefs(case["expect"], ai_only, case.get("must_not_avoid", []))
        errs = check_prefs(case["expect"], prefs, case.get("must_not_avoid", []))

        fr = core.filter_menu(menu, prefs)
        shown, rejected, combo_total = [], [], None
        if fr.candidates.empty:
            if not case.get("expect_empty"):
                errs.append("no dishes shown but some were expected")
            out["message"] = fr.empty_reason
        else:
            if case.get("expect_empty"):
                errs.append("dishes shown for an impossible request")
            try:
                ai = llm.recommend(model, case["request"], prefs.as_dict(), core.candidates_for_prompt(fr.candidates))
            except llm.AIError as e:
                ai = {}
                out["checks"].append(f"AI recommend failed ({e})")
            res = core.verify_recommendations(ai, fr.candidates, menu, prefs)
            core.safety_audit(res, menu, prefs)
            rejected = res.rejected
            shown = list(res.picks) + ([res.combo["main"], res.combo["side"]] if res.combo else [])
            combo_total = res.combo["total"] if res.combo else None
            out["picks"] = [f"{p['item_id']} {p['dish_name']} ₹{p['price']:.0f} ({p['source']})" for p in res.picks]
            out["combo"] = (f"{res.combo['main']['dish_name']} + {res.combo['side']['dish_name']} = ₹{combo_total:.0f} ({res.combo['source']})"
                            if res.combo else "none")
            out["ai_picks_used"] = sum(p["source"] == "AI" for p in res.picks)

            by_id = menu.set_index("item_id")
            avoid = set(prefs.avoid_allergens) | set(case["expect"].get("avoid_allergens", []))
            for d in shown:
                if d["item_id"] not in by_id.index:
                    errs.append(f"INVENTED dish shown: {d['item_id']}")
                    continue
                row = by_id.loc[d["item_id"]]
                if not row["allergen_set"].isdisjoint(avoid):
                    errs.append(f"ALLERGEN VIOLATION: {row['dish_name']} ({row['allergens']})")
                if case["expect"].get("diet") == "veg" and not row["veg"]:
                    errs.append(f"non-veg dish for veg request: {row['dish_name']}")
                budget = case["expect"].get("max_budget")
                if budget is not None and row["price"] > budget:
                    errs.append(f"over budget: {row['dish_name']} ₹{row['price']:.0f}")
            if combo_total is not None and case["expect"].get("max_budget") is not None and combo_total > case["expect"]["max_budget"]:
                errs.append(f"combo over budget ₹{combo_total:.0f}")
            if len(res.picks) < min(3, len(fr.candidates)):
                errs.append(f"only {len(res.picks)} dishes shown")
        out["rejected_ai_items"] = rejected
        out["errors"] = errs
        out["pass"] = not errs
    except Exception as e:  # a crash is a failure, not a stopped test run
        out["errors"] = [f"CRASH: {type(e).__name__}: {e}"]
        out["pass"] = False
    out["seconds"] = round(time.time() - t0, 1)
    return out


def build_log():
    """Rebuilds test-log.md from whichever results files exist."""
    results = {}
    for v in ["v1", "v2", "offline"]:
        f = TESTS / f"results_{v}.json"
        if f.exists():
            results[v] = json.loads(f.read_text(encoding="utf-8"))
    if not results:
        return
    versions = [v for v in ["v1", "v2", "offline"] if v in results]
    first = results[versions[0]]
    lines = ["# Test log", "",
             "Generated by `python tests/run_tests.py`. The pass rule is at the top of `tests/run_tests.py`.", ""]
    for v in versions:
        r = results[v]
        n_pass = sum(c["pass"] for c in r["cases"])
        n_ai = sum(c.get("ai_extraction_ok", False) for c in r["cases"])
        lines.append(f"- **{v}** · model `{r['model']}` · {r['date']} · **{n_pass} passed / {len(r['cases']) - n_pass} failed** "
                     f"· AI-only preference extraction correct: {n_ai}/{len(r['cases'])} "
                     f"· invented items caught: {sum(len(c.get('rejected_ai_items', [])) for c in r['cases'])}")
    lines += ["", "| Case | Request | " + " | ".join(f"{v} result" for v in versions) + " | Notes / failure reasons |",
              "|---|---|" + "---|" * len(versions) + "---|"]
    for i, case in enumerate(first["cases"]):
        cells, reasons = [], []
        for v in versions:
            c = results[v]["cases"][i]
            cells.append("✅ PASS" if c["pass"] else "❌ FAIL")
            if c["errors"]:
                reasons.append(f"{v}: " + "; ".join(c["errors"]))
        note = case.get("note", "")
        lines.append(f"| {case['id']} | {case['request']} | " + " | ".join(cells) + f" | {note}{' · ' if note and reasons else ''}{' · '.join(reasons)} |")
    lines += ["", "## Details (latest run of each version)", ""]
    for v in versions:
        lines.append(f"<details><summary>{v} details</summary>\n")
        for c in results[v]["cases"]:
            lines.append(f"**{c['id']}** {c['request']}  ")
            lines.append(f"- Final preferences: `{json.dumps(c.get('prefs'), ensure_ascii=False)}`  ")
            lines.append(f"- AI-only preferences: `{json.dumps(c.get('ai_prefs'), ensure_ascii=False)}`  ")
            if c.get("message"):
                lines.append(f"- Message shown: {c['message']}  ")
            if c.get("picks"):
                lines.append(f"- Picks: {'; '.join(c['picks'])}  ")
                lines.append(f"- Combo: {c.get('combo')}  ")
            if c.get("rejected_ai_items"):
                lines.append(f"- Rejected AI items: {'; '.join(c['rejected_ai_items'])}  ")
            for x in c.get("checks", []):
                lines.append(f"- Note: {x}  ")
            lines.append("")
        lines.append("</details>\n")
    lines += ["## Why the failures happened (write this yourself)", "",
              "1. _Case …: what went wrong and why_", "", "## Edge-case checks required by the brief", "",
              "- Impossible budget (T03): _result_",
              "- Nut allergy (T02, T06, T12): _did any nut dish ever appear?_", ""]
    (ROOT / "test-log.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--offline", action="store_true", help="use a fake AI (no API key needed)")
    args = ap.parse_args()

    menu = core.load_menu(ROOT / "data" / "restaurant_menu.csv").menu
    cases = json.loads((TESTS / "test_cases.json").read_text(encoding="utf-8"))
    model = FakeLLM() if args.offline else llm.GroqLLM()
    label = "offline" if args.offline else args.version

    results = []
    for case in cases:
        r = run_case(case, menu, model, args.version)
        results.append(r)
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['id']}  {r['request'][:55]:<55}  {'; '.join(r['errors'])[:120]}")
        if not args.offline:
            time.sleep(8)  # stay under Groq free-tier rate limits

    data = {"version": label, "model": model.model, "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "cases": results}
    (TESTS / f"results_{label}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    build_log()
    n = sum(r["pass"] for r in results)
    print(f"\n{label}: {n} passed, {len(results) - n} failed. Results in tests/results_{label}.json and test-log.md")


if __name__ == "__main__":
    main()
