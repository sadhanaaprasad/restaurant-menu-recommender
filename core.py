"""
Everything that does NOT need the AI: loading and checking the CSV, the safety net for
allergens and budget, pandas filtering, and checking the AI's answers against the menu.

Rule from the brief: all counts, totals and filters are computed with pandas here,
never by the LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

REQUIRED_COLUMNS = ["item_id", "dish_name", "cuisine", "veg", "spice_level", "price", "allergens"]
OPTIONAL_COLUMNS = ["category"]  # Main / Side / Starter / Dessert / Beverage - helps build combos

# Canonical allergen -> words people use for it. Used for BOTH the menu column and user text.
ALLERGEN_SYNONYMS: dict[str, list[str]] = {
    "nuts": ["nut", "nuts", "peanut", "peanuts", "groundnut", "cashew", "cashews", "kaju", "almond",
             "almonds", "badam", "walnut", "walnuts", "pistachio", "pistachios", "hazelnut", "tree nut"],
    "dairy": ["dairy", "milk", "lactose", "cheese", "paneer", "butter", "ghee", "cream", "curd", "yogurt", "yoghurt"],
    "gluten": ["gluten", "wheat", "maida", "celiac", "coeliac"],
    "egg": ["egg", "eggs"],
    "soy": ["soy", "soya", "soybean"],
    "shellfish": ["shellfish", "prawn", "prawns", "shrimp", "crab", "lobster"],
    "fish": ["fish", "seafood"],
    "sesame": ["sesame", "til"],
}
_WORD_TO_ALLERGEN = {w: a for a, words in ALLERGEN_SYNONYMS.items() for w in words}

# Words that mean "keep this AWAY from me" when they appear near an allergen word
_AVOID_CUES = r"(allerg\w*|intoleran\w*|no|without|avoid\w*|free|skip|exclude|can'?t\s+(?:eat|have)|cannot\s+(?:eat|have)|don'?t\s+(?:eat|want)|not\s+allowed)"


class MenuError(ValueError):
    """The uploaded CSV can't be used. The message is shown to the user as-is."""


# ----------------------------------------------------------------------------------------
# 1. Load and validate the menu
# ----------------------------------------------------------------------------------------
@dataclass
class MenuReport:
    menu: pd.DataFrame
    dropped_rows: list[str] = field(default_factory=list)


def load_menu(file_or_path) -> MenuReport:
    try:
        df = pd.read_csv(file_or_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise MenuError("The file is empty. Please upload a CSV with a header row and dishes.")
    except Exception as e:  # not a CSV, wrong encoding, ...
        raise MenuError(f"Could not read the file as CSV ({type(e).__name__}). Please upload a .csv file.")
    return validate_menu(df)


def validate_menu(df: pd.DataFrame) -> MenuReport:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise MenuError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Required: " + ", ".join(REQUIRED_COLUMNS) + "."
        )
    if df.empty:
        raise MenuError("The CSV has the right columns but no dishes.")

    keep = REQUIRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    df = df[keep].apply(lambda s: s.astype(str).str.strip())

    dropped: list[str] = []
    df["price"] = pd.to_numeric(df["price"].str.replace(r"[₹,\s]|rs\.?|inr", "", case=False, regex=True), errors="coerce")
    df["spice_level"] = pd.to_numeric(df["spice_level"], errors="coerce")
    df["veg"] = df["veg"].str.lower().map({"yes": True, "y": True, "true": True, "veg": True,
                                           "no": False, "n": False, "false": False, "non-veg": False, "nonveg": False})

    bad = df["item_id"].eq("") | df["dish_name"].eq("") | df["price"].isna() | (df["price"] < 0) \
        | df["spice_level"].isna() | ~df["spice_level"].between(1, 5) | df["veg"].isna()
    for _, row in df[bad].iterrows():
        dropped.append(f"{row['item_id'] or '?'} ({row['dish_name'] or 'no name'})")
    df = df[~bad].copy()

    dup = df["item_id"].duplicated(keep="first")
    for _, row in df[dup].iterrows():
        dropped.append(f"{row['item_id']} (duplicate item_id)")
    df = df[~dup].copy()

    if df.empty:
        raise MenuError("No valid dishes found. Check that price is a number, spice_level is 1-5 and veg is Yes/No.")

    df["spice_level"] = df["spice_level"].astype(int)
    df["veg"] = df["veg"].astype(bool)
    df["allergen_set"] = df["allergens"].apply(parse_allergens)
    if "category" not in df.columns:
        df["category"] = ""
    df["category"] = df["category"].str.title()
    return MenuReport(df.reset_index(drop=True), dropped)


def parse_allergens(value: str) -> frozenset[str]:
    """'nuts;dairy' / 'Peanut, milk' / 'none' -> frozenset({'nuts','dairy'}). Unknown words are kept as-is."""
    if not value or value.strip().lower() in {"none", "nil", "-", "na", "n/a", ""}:
        return frozenset()
    out = set()
    for part in re.split(r"[;,/|]+", value.lower()):
        part = part.strip()
        if part:
            out.add(_WORD_TO_ALLERGEN.get(part, part))
    return frozenset(out)


# ----------------------------------------------------------------------------------------
# 2. Safety net: find allergies / budget / diet in the text WITHOUT the AI
# ----------------------------------------------------------------------------------------
def detect_allergens_in_text(text: str) -> set[str]:
    """
    Finds allergens the user wants to avoid, e.g. 'allergic to cashews', 'no dairy', 'nut-free',
    'lactose intolerant'. Runs even if the AI fails, so an allergy is never missed because of the AI.
    It errs on the safe side: an extra exclusion is better than a missed one, and the user can untick it.
    """
    t = text.lower()
    found: set[str] = set()
    tokens = re.findall(r"[a-z']+", t)
    for i, tok in enumerate(tokens):
        allergen = _WORD_TO_ALLERGEN.get(tok)
        if not allergen:
            continue
        window = " ".join(tokens[max(0, i - 4): i + 4])
        if re.search(rf"\b{_AVOID_CUES}\b", window):
            found.add(allergen)
    for w, a in _WORD_TO_ALLERGEN.items():  # "nut-free", "gluten free"
        if re.search(rf"\b{re.escape(w)}[\s-]*free\b", t):
            found.add(a)
    return found


def detect_diet_in_text(text: str) -> str | None:
    """'vegetarian' / 'pure veg' / 'no meat' -> 'veg'; 'non veg' / 'chicken' / 'mutton' -> 'non-veg'. Works without the AI."""
    t = text.lower()
    if re.search(r"\bnon[\s-]?veg", t):
        return "non-veg"
    if re.search(r"\b(vegetarian|vegan|veg|no meat|without meat)\b", t):
        return "veg"
    meat = re.search(r"\b(chicken|mutton|lamb|fish|prawns?|shrimp|meat|beef|pork)\b", t)
    if meat and not re.search(rf"\b(no|without|avoid|allergic to|allergy)\W+(\w+\W+)?{meat.group(1)}|{meat.group(1)}\W+allerg", t):
        return "non-veg"
    return None


def detect_budget_in_text(text: str) -> float | None:
    t = text.lower().replace(",", "")
    patterns = [
        r"(?:under|below|within|max(?:imum)?|upto|up to|less than|budget(?: of| is)?|not more than)\s*(?:rs\.?|₹|inr)?\s*(\d+(?:\.\d+)?)",
        r"(?:rs\.?|₹|inr)\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*(?:rs|rupees|₹|inr|bucks)\b",
        r"(\d+(?:\.\d+)?)\s*(?:tak|la|kulla|max|maximum|only|tops|limit)\b",
        r"(?:around|about|approx\.?|roughly|budget)\s*(?:rs\.?|₹|inr)?\s*(\d+(?:\.\d+)?)",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            return float(m.group(1))
    return None


# ----------------------------------------------------------------------------------------
# 3. Preferences: clean whatever the AI returned into a safe, known shape
# ----------------------------------------------------------------------------------------
@dataclass
class Preferences:
    diet: str = "any"                    # "veg" | "non-veg" | "any"
    max_budget: float | None = None      # total INR for the order
    spice: int | None = None             # preferred level 1-5
    cuisines: list[str] = field(default_factory=list)
    avoid_allergens: list[str] = field(default_factory=list)
    notes: str = ""

    def as_dict(self) -> dict:
        return {"diet": self.diet, "max_budget": self.max_budget, "spice": self.spice,
                "cuisines": self.cuisines, "avoid_allergens": self.avoid_allergens, "notes": self.notes}


def clean_preferences(raw: dict, text: str, menu: pd.DataFrame) -> tuple[Preferences, list[str]]:
    """Validates the AI's JSON and merges in the rule-based safety net. Returns prefs + notes for the UI."""
    notes: list[str] = []
    raw = raw if isinstance(raw, dict) else {}

    diet = str(raw.get("diet") or "any").lower().replace("_", "-").strip()
    diet = {"vegetarian": "veg", "vegan": "veg", "nonveg": "non-veg", "non vegetarian": "non-veg",
            "non-vegetarian": "non-veg"}.get(diet, diet)
    if diet not in {"veg", "non-veg", "any"}:
        diet = "any"
    rule_diet = detect_diet_in_text(text)
    if diet == "any" and rule_diet:
        diet = rule_diet
        notes.append(f"Diet '{rule_diet}' was found by the rule-based check.")

    budget = _to_float(raw.get("max_budget"))
    rule_budget = detect_budget_in_text(text)
    if budget is None and rule_budget is not None:
        budget = rule_budget
        notes.append(f"Budget ₹{rule_budget:.0f} was found by the rule-based check.")
    if budget is not None and budget < 0:
        budget = None

    spice = _to_float(raw.get("spice"))
    spice = int(min(5, max(1, round(spice)))) if spice is not None else None

    menu_cuisines = {c.lower(): c for c in menu["cuisine"].unique()}
    cuisines = []
    for c in raw.get("cuisines") or []:
        key = str(c).lower().strip()
        match = menu_cuisines.get(key) or next((v for k, v in menu_cuisines.items() if key in k or k in key), None)
        if match and match not in cuisines:
            cuisines.append(match)
        elif not match:
            notes.append(f"Cuisine '{c}' is not on this menu, so it was ignored.")

    ai_allergens = {_WORD_TO_ALLERGEN.get(str(a).lower().strip(), str(a).lower().strip())
                    for a in (raw.get("avoid_allergens") or []) if str(a).strip()}
    rule_allergens = detect_allergens_in_text(text)
    added = rule_allergens - ai_allergens
    if added:
        notes.append("Safety net added allergen(s) the AI missed: " + ", ".join(sorted(added)))
    allergens = sorted(ai_allergens | rule_allergens)

    return Preferences(diet, budget, spice, cuisines, allergens, str(raw.get("notes") or "")[:200]), notes


def _to_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(str(v).replace("₹", "").replace(",", "").strip())
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------
# 4. pandas filtering BEFORE the AI (hard rules) + ranking
# ----------------------------------------------------------------------------------------
@dataclass
class FilterResult:
    candidates: pd.DataFrame
    counts: dict[str, int]
    relaxed: list[str]
    empty_reason: str = ""


def filter_menu(menu: pd.DataFrame, prefs: Preferences, max_rows: int = 40) -> FilterResult:
    """
    HARD filters (never relaxed): diet, allergens, budget.
    SOFT filters (relaxed if nothing is left): cuisine, spice within ±1.
    """
    counts = {"menu": len(menu)}
    df = menu
    if prefs.diet == "veg":
        df = df[df["veg"]]
    elif prefs.diet == "non-veg":
        # non-veg eaters can still get veg sides; keep all, but rank non-veg first later
        pass
    counts["after_diet"] = len(df)

    avoid = set(prefs.avoid_allergens)
    if avoid:
        df = df[df["allergen_set"].apply(lambda s: s.isdisjoint(avoid))]
    counts["after_allergens"] = len(df)

    if prefs.max_budget is not None:
        df = df[df["price"] <= prefs.max_budget]
    counts["after_budget"] = len(df)

    if df.empty:
        return FilterResult(df, counts, [], _empty_reason(menu, prefs))

    relaxed = []
    soft = df
    if prefs.cuisines:
        c = soft[soft["cuisine"].isin(prefs.cuisines)]
        if c.empty:
            relaxed.append("No dishes matched your cuisine within your other limits, so all cuisines are shown.")
        else:
            soft = c
    if prefs.spice is not None:
        s = soft[(soft["spice_level"] - prefs.spice).abs() <= 1]
        if s.empty:
            relaxed.append("No dishes matched your spice level, so the closest ones are shown.")
        else:
            soft = s
    counts["after_preferences"] = len(soft)

    ranked = soft.assign(
        _diet_rank=soft["veg"].astype(int) if prefs.diet == "non-veg" else 0,
        _spice_gap=(soft["spice_level"] - (prefs.spice or soft["spice_level"])).abs(),
        _is_main=(soft["category"].str.lower() != "main").astype(int),
    ).sort_values(["_diet_rank", "_spice_gap", "_is_main", "price"]).drop(columns=["_diet_rank", "_spice_gap", "_is_main"])
    return FilterResult(ranked.head(max_rows), counts, relaxed)


def _empty_reason(menu: pd.DataFrame, prefs: Preferences) -> str:
    base = menu
    if prefs.diet == "veg":
        base = base[base["veg"]]
    if prefs.avoid_allergens:
        base = base[base["allergen_set"].apply(lambda s: s.isdisjoint(set(prefs.avoid_allergens)))]
    if base.empty:
        return "No dishes on this menu fit your diet and allergy needs together."
    cheapest = base.nsmallest(1, "price").iloc[0]
    return (f"No dish fits a budget of ₹{prefs.max_budget:.0f}. The cheapest dish that fits your diet and allergies is "
            f"{cheapest['dish_name']} at ₹{cheapest['price']:.0f}. Try a budget of at least ₹{cheapest['price']:.0f}.")


def candidates_for_prompt(candidates: pd.DataFrame) -> str:
    """Only the columns the prompt needs, as compact CSV text (never the whole file)."""
    cols = ["item_id", "dish_name", "cuisine", "category", "veg", "spice_level", "price"]
    out = candidates[cols].copy()
    out["veg"] = out["veg"].map({True: "Yes", False: "No"})
    out["price"] = out["price"].map(lambda p: f"{p:.0f}")
    return out.to_csv(index=False)


# ----------------------------------------------------------------------------------------
# 5. CRITICAL RULE: check every AI-recommended item_id against the filtered menu
# ----------------------------------------------------------------------------------------
@dataclass
class VerifiedResult:
    picks: list[dict]          # {item_id, dish_name, cuisine, veg, spice_level, price, allergens, reason, source}
    combo: dict | None         # {main, side, total, reason, source}
    rejected: list[str]        # invented / not allowed ids the AI returned
    notes: list[str]


def verify_recommendations(ai: dict, candidates: pd.DataFrame, menu: pd.DataFrame, prefs: Preferences,
                           want: int = 3) -> VerifiedResult:
    ai = ai if isinstance(ai, dict) else {}
    allowed = candidates.set_index("item_id")
    menu_ids = set(menu["item_id"])
    rejected, notes, picks, seen = [], [], [], set()

    for rec in (ai.get("recommendations") or []):
        if not isinstance(rec, dict):
            continue
        iid = str(rec.get("item_id", "")).strip()
        if iid in seen:
            continue
        if iid not in allowed.index:
            label = (menu.loc[menu["item_id"] == iid, "dish_name"].iloc[0] if iid in menu_ids
                     else rec.get("dish_name") or "unnamed dish")
            why = "not on the menu (invented)" if iid not in menu_ids else "on the menu but breaks your diet/allergy/budget filter"
            rejected.append(f"{label} [{iid or 'no id'}]: {why}")
            continue
        seen.add(iid)
        picks.append(_card(allowed.loc[iid], iid, str(rec.get("reason") or "").strip() or "Matches your preferences.", "AI"))
        if len(picks) == want:
            break

    if len(picks) < want:  # top up from the pandas ranking so the user still gets 3 valid dishes
        for iid, row in allowed.iterrows():
            if len(picks) == want:
                break
            if iid not in seen:
                seen.add(iid)
                picks.append(_card(row, iid, "Added by the menu filter (fits all your limits).", "filter"))
        if picks and any(p["source"] == "filter" for p in picks):
            notes.append("Some dishes were added by the filter because the AI gave fewer than 3 valid ones.")

    combo = _verify_combo(ai.get("combo"), allowed, prefs, rejected, menu_ids, notes)
    return VerifiedResult(picks, combo, rejected, notes)


def _verify_combo(raw, allowed: pd.DataFrame, prefs: Preferences, rejected, menu_ids, notes) -> dict | None:
    budget = prefs.max_budget
    if isinstance(raw, dict):
        main_id, side_id = str(raw.get("main_item_id", "")).strip(), str(raw.get("side_item_id", "")).strip()
        problems = [f"combo item [{i}] {'not on the menu (invented)' if i not in menu_ids else 'breaks your filters'}"
                    for i in (main_id, side_id) if i not in allowed.index]
        if not problems and main_id != side_id:
            total = float(allowed.loc[main_id, "price"] + allowed.loc[side_id, "price"])  # pandas does the maths
            if budget is None or total <= budget:
                return {"main": _card(allowed.loc[main_id], main_id, "", "AI"),
                        "side": _card(allowed.loc[side_id], side_id, "", "AI"),
                        "total": total, "reason": str(raw.get("reason") or "").strip(), "source": "AI"}
            problems.append(f"AI combo total ₹{total:.0f} is over your budget ₹{budget:.0f}")
        rejected.extend(problems)

    fallback = best_combo(allowed.reset_index(), budget)
    if fallback:
        notes.append("Combo was built by the pandas filter (the AI's combo was missing or invalid).")
    return fallback


def best_combo(candidates: pd.DataFrame, budget: float | None) -> dict | None:
    """Cheapest-gap combo: the main + side pair with the highest total that still fits the budget."""
    if candidates.empty:
        return None
    cat = candidates["category"].str.lower()
    mains = candidates[cat == "main"] if (cat == "main").any() else candidates
    sides = candidates[cat.isin(["side", "starter", "beverage", "dessert"])] if cat.isin(["side", "starter", "beverage", "dessert"]).any() else candidates
    pairs = mains.assign(_k=1).merge(sides.assign(_k=1), on="_k", suffixes=("_m", "_s"))
    pairs = pairs[pairs["item_id_m"] != pairs["item_id_s"]]
    pairs["total"] = pairs["price_m"] + pairs["price_s"]
    if budget is not None:
        pairs = pairs[pairs["total"] <= budget]
    if pairs.empty:
        return None
    best = pairs.sort_values("total", ascending=False).iloc[0]
    rows = candidates.set_index("item_id")
    return {"main": _card(rows.loc[best["item_id_m"]], best["item_id_m"], "", "filter"),
            "side": _card(rows.loc[best["item_id_s"]], best["item_id_s"], "", "filter"),
            "total": float(best["total"]), "reason": "Best main + side pair that fits your budget.", "source": "filter"}


def _card(row, iid: str, reason: str, source: str) -> dict:
    return {"item_id": iid, "dish_name": row["dish_name"], "cuisine": row["cuisine"], "veg": bool(row["veg"]),
            "spice_level": int(row["spice_level"]), "price": float(row["price"]), "allergens": row["allergens"],
            "category": row.get("category", ""), "reason": reason, "source": source}


def safety_audit(result: VerifiedResult, menu: pd.DataFrame, prefs: Preferences) -> list[str]:
    """
    Final independent check right before display (defence in depth - should always find nothing).
    Removes any unsafe item from the result IN PLACE and returns a message for each one removed.
    """
    by_id = menu.set_index("item_id")
    avoid = set(prefs.avoid_allergens)

    def problem(it: dict) -> str | None:
        iid = it["item_id"]
        if iid not in by_id.index:
            return f"{iid} is not in the menu"
        row = by_id.loc[iid]
        if not row["allergen_set"].isdisjoint(avoid):
            return f"{row['dish_name']} contains an allergen you asked to avoid"
        if prefs.diet == "veg" and not row["veg"]:
            return f"{row['dish_name']} is not vegetarian"
        if prefs.max_budget is not None and row["price"] > prefs.max_budget:
            return f"{row['dish_name']} is over budget"
        return None

    messages, safe = [], []
    for it in result.picks:
        msg = problem(it)
        (messages.append(msg) if msg else safe.append(it))
    result.picks = safe
    if result.combo:
        msgs = [m for m in (problem(result.combo["main"]), problem(result.combo["side"])) if m]
        if prefs.max_budget is not None and result.combo["total"] > prefs.max_budget:
            msgs.append("combo is over budget")
        if msgs:
            messages += msgs
            result.combo = None
    return messages
