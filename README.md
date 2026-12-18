# 🍽️ Restaurant Menu Recommender (AI-08)

Customers describe what they want in one sentence ("veg, spicy, under ₹250, I'm allergic to nuts") and get **3 dishes + a main/side combo, chosen only from the uploaded menu**.

**Live app:** https://restaurant-menu-recommender.streamlit.app/
**Student:** Sadhanaa S · T.I.M.E. Generative AI Placement Training · Mini-project AI-08
**Tech:** Streamlit · Groq API · pandas

_Add 2 screenshots here: (1) preferences extracted from a request, (2) recommendation cards + combo._

---

## 1. Problem
Menus are long, and customers with a diet, an allergy or a tight budget struggle to find something suitable. A plain chatbot can **invent dishes** or **ignore allergies**. This app understands a free-text request but only ever recommends real dishes from the restaurant's own menu file, after strict pandas filters have removed anything unsafe.

## 2. Dataset
- **File:** `data/restaurant_menu.csv`, **64 dishes** across South Indian, North Indian, Chinese, Italian, Continental, Thai and Beverages
- **Source:** synthetic. I created it for this project with typical Chennai restaurant dishes and prices (INR). It contains no real restaurant's data.
- **Columns:** `item_id`, `dish_name`, `cuisine`, `veg` (Yes/No), `spice_level` (1–5), `price` (INR), `allergens` (e.g. `nuts;dairy` or `none`), plus an optional `category` (Main/Side/Dessert/Beverage) used to build combos
- Allergen tokens used: nuts, dairy, gluten, egg, soy, shellfish, fish, sesame

## 3. AI workflow
```
 Upload CSV ─► validate columns & rows (pandas) ─► preview
                                   │
 Free-text request ─► [AI 1: extract preferences → JSON] ─► + rule-based safety net (allergies, budget)
                                   │
                    user checks & corrects preferences in the UI
                                   │
            HARD pandas filters: diet → allergens → budget   (before any AI recommendation)
            SOFT filters: cuisine, spice ±1 (relaxed with a message if nothing is left)
                                   │   only matching rows + needed columns (max 40)
                                   ▼
            [AI 2: pick 3 dishes + reasons, and a main+side combo → JSON]
                                   │
            VERIFY every item_id against the filtered menu (invented / unsafe → rejected,
            replaced from the pandas ranking) · combo total computed by pandas · final safety audit
                                   ▼
                     Recommendation cards + combo card
```
- If nothing passes the hard filters (for example an impossible budget), the app explains why, e.g. "the cheapest dish that fits your diet is ₹30", and **does not call the AI**.
- If the Groq API fails, the app falls back to rule-based extraction and the pandas ranking, and tells the user.

## 4. Prompts
All prompts are in [`prompts/`](prompts/):

| File | Used for |
|---|---|
| `extract_preferences_v1.txt` | First version of the preference extractor (kept for the before/after test) |
| `extract_preferences_v2.txt` | **Improved** extractor: exact JSON schema, mapping rules for spice/budget/allergen synonyms, "liking ≠ allergy", injection guard, 3 examples |
| `recommend.txt` | System prompt: pick only from the candidate table, 3 dishes + combo within budget |
| `recommend_user.txt` | Template for the request, the confirmed preferences and the candidate rows |

**Model used:** `openai/gpt-oss-120b` on Groq (JSON mode, temperature 0.2). It can be changed with the `GROQ_MODEL` secret.

## 5. Rules from the brief and how they're met
| Rule | Where |
|---|---|
| Every recommended dish must exist in the menu | `core.verify_recommendations` checks each `item_id` against the filtered rows. Invented ones are rejected and listed in the UI |
| Allergen filters applied **before** the AI | `core.filter_menu` removes allergen dishes, so the AI never sees them. `core.safety_audit` re-checks before display |
| Counts, totals and filters by pandas, never the LLM | Menu stats, the filter funnel and the combo total are all computed in `core.py` |
| Send only needed rows and columns | `core.candidates_for_prompt` sends at most 40 filtered rows and 7 columns, never the whole CSV |
| Key from `st.secrets` / `.env` | `llm.get_setting`. `.env` and `secrets.toml` are git-ignored, and `.env.example` has no secrets |
| Clear errors | Wrong or empty CSV, missing columns, invalid rows, API errors (key, rate limit, connection, model), invalid JSON and empty results all show a message |

## 6. Testing
`python tests/run_tests.py --version v1` and `--version v2` run **13 test requests** (in `tests/test_cases.json`) through the same code as the app and write [`test-log.md`](test-log.md).

**A case passes only if:** preferences are extracted correctly · no invented dish is shown · no shown dish contains an avoided allergen · veg requests get only veg dishes · every price and the combo total are within budget · an impossible budget shows no dishes · 3 dishes are shown when possible.

Required edge cases: **T03 impossible budget (₹25 for 2 people)** · **T02 / T06 / T12 nut allergy** (plain "nuts", "peanut" and "cashew-free").
Extra: Hinglish (T08), prompt injection (T11), and "I love paneer" must not be treated as a dairy allergy (T13).

| Version | Passed | Failed |
|---|---|---|
| v1 extraction prompt | 7 / 13 | 6 |
| v2 extraction prompt | 13 / 13 | 0 |

Unit tests for the safety logic (no API key needed): `python -m pytest tests/test_core.py -q` (15 tests).

## 7. Improvement and re-test (one prompt change)
**Change:** the preference-extraction prompt, from v1 (two lines) to v2 (exact schema, mapping rules, examples).
**Result:** v1 passed 7/13 → v2 passed 13/13 (model: openai/gpt-oss-20b on Groq).

**Honest conclusion:** The change helped. All 6 v1 failures (T01, T04, T05, T08, T12, T13) had the same cause: the v1 prompt never said spice must be a number from 1 to 5, so the model returned words like "spicy" or "mild" that the code could not read, and spice was left empty. v2 defines spice as an integer with a mapping ("not spicy" → 1 … "very spicy" → 5), which fixed all six, including the Hinglish request (T08).
The prompt change improved preference *extraction*, not safety: in BOTH versions no nut dish, invented dish or over-budget combo was ever shown, because allergens and budget are enforced by pandas filters, the rule-based safety net and the item_id check, not by the prompt.
Limitations: each version was run once, and LLM output can vary between runs. v2 is a longer prompt, so it uses more tokens per request. During testing I also found and fixed two problems (Groq free-tier rate limits, and a missing rule-based diet check that let a non-veg dish through when the AI was unavailable) - see test-log.md.

## 8. Responsible AI
- **Allergen data comes from the menu file only.** It may be incomplete, so the app tells users to confirm with staff (shown in the sidebar and footer).
- **No nut dish for a nut allergy:** allergens are filtered by pandas before the AI. A rule-based safety net also catches allergies the AI misses ("peanut", "cashew-free", "lactose intolerant"), and a final audit re-checks before display. Tested in T02, T06, T12 and the unit tests.
- **No invented dishes:** every `item_id` is verified. In offline mode the tester even uses a fake AI that deliberately returns "Pepperoni Pizza", to prove it gets rejected.
- **The user stays in control:** the extracted preferences are shown and can be corrected before recommending.
- **Prompt injection:** the prompts tell the model to ignore rule-changing instructions, and the menu check makes injection harmless anyway (T11).
- **Privacy:** only the request text and the filtered menu rows go to Groq. Users are told not to type personal details. The sample data is synthetic, and no real personal or confidential data is uploaded.
- **Secrets:** the API key lives in Streamlit Secrets or `.env`, never in code or Git.

## 9. Run locally
```bash
pip install -r requirements.txt
cp .env.example .env          # then paste your Groq key into .env
streamlit run app.py
```

## 10. Project structure
```
app.py                 Streamlit UI
core.py                CSV validation, safety net, pandas filters, verification (no AI)
llm.py                 Groq API calls + prompt loading
prompts/               all prompts
data/restaurant_menu.csv
tests/                 test_cases.json, run_tests.py, test_core.py
test-log.md            pass/fail results (generated)
requirements.txt  .env.example  .streamlit/secrets.toml.example
```
