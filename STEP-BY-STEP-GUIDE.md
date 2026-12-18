# AI-08 Restaurant Menu Recommender: what to do, in order

Everything is already built: app, sample menu (64 dishes), prompts, tester and README. Your job is to **run it, test it, put it on GitHub with a proper commit history, deploy it, and fill in your results**. This takes about 2–3 hours.

---

## Part A: Setup (20 min)

**A1. Install Python 3.11 or 3.12** from python.org. On Windows, tick **"Add Python to PATH"** during install.
Check it: open PowerShell and run `python --version`.

**A2. Get a free Groq API key**
Go to **console.groq.com**, sign in, open **API Keys → Create API Key**, and copy it (it starts with `gsk_`). Keep it private.

**A3. Unzip the project and install the libraries**
```powershell
cd Downloads\restaurant-menu-recommender
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(Mac: `source .venv/bin/activate`.)

**A4. Add your key**
Copy `.env.example` to a new file called `.env` and paste your key after `GROQ_API_KEY=`.
`.env` is git-ignored, so it will never go to GitHub.

**A5. Run it**
```powershell
streamlit run app.py
```
The browser opens at localhost:8501. Switch on **Use sample menu**, click an example request, then **Understand my request**, then **Find my dishes**.
📸 Take screenshots of the preferences step, the recommendation cards and the combo. You'll need them for the README and the demo.

---

## Part B: Check the safety logic (5 min, no API key needed)
```powershell
python -m pytest tests/test_core.py -q
python tests/run_tests.py --offline
```
- The first should say **15 passed**.
- The second uses a fake AI that tries to sneak in an invented "Pepperoni Pizza". It should say **13 passed**, which proves the menu check and allergen filter work even when the AI misbehaves. This becomes the "offline" column in `test-log.md`.

---

## Part C: Real tests and the ONE prompt change (30 min)

**C1. Test the first prompt (v1)**
```powershell
python tests/run_tests.py --version v1
```

**C2. Test the improved prompt (v2)**
```powershell
python tests/run_tests.py --version v2
```
Both runs write into **`test-log.md`** automatically: a pass/fail table for 13 inputs, with reasons and details.

**C3. Fill in the gaps in `test-log.md` (bottom section)**
- **Why each failure happened.** Look at "Final preferences" vs what was expected, e.g. "v1 returned spice 'high' instead of a number", or "v1 missed the budget in Hinglish".
- **Edge cases:** T03 (impossible budget) and T02/T06/T12 (nut allergy). Confirm that no nut dish appeared.
- You can also try 2–3 requests by hand in the app and note the results.

**C4. Fill in README sections 6 and 7** with the numbers (v1 passed __/13 → v2 passed __/13).
**Be honest.** If v2 didn't help on some case, or made one worse, say so. The brief asks for this.

> **What counts as "the one change":** only the preference-extraction prompt changed, from `extract_preferences_v1.txt` to `extract_preferences_v2.txt`. The recommendation prompt and the code stay the same between the two runs.

> **Rate limit?** If you see "Groq rate limit reached", wait a minute and run again.

---

## Part D: GitHub with a meaningful commit history (20 min)
The brief marks you on commit history, so **don't upload everything in one commit**. Create an empty public repo on GitHub called `restaurant-menu-recommender`, then run:

```powershell
git init
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/restaurant-menu-recommender.git

git add .gitignore requirements.txt .env.example .streamlit/secrets.toml.example
git commit -m "Project setup: requirements, gitignore, env example"

git add data/
git commit -m "Add synthetic restaurant menu dataset (64 dishes)"

git add core.py
git commit -m "Add CSV validation, allergen safety net and pandas filters"

git add llm.py prompts/extract_preferences_v1.txt prompts/recommend.txt prompts/recommend_user.txt
git commit -m "Add Groq client and first prompts"

git add app.py
git commit -m "Add Streamlit UI: upload, preferences, recommendation cards, combo"

git add tests/test_core.py tests/test_cases.json tests/run_tests.py
git commit -m "Add unit tests and automatic test runner with 13 cases"

git add prompts/extract_preferences_v2.txt
git commit -m "Improve preference-extraction prompt (v2): schema, rules, examples"

git add test-log.md tests/results_*.json
git commit -m "Add v1 vs v2 test results"

git add README.md STEP-BY-STEP-GUIDE.md
git commit -m "Write README with workflow, tests, improvement and responsible AI"

git push -u origin main
```
✅ Before pushing, run `git status` and make sure **`.env` is NOT listed**. If it is, stop and check `.gitignore`.

---

## Part E: Deploy on Streamlit Community Cloud (15 min)
1. Go to **share.streamlit.io** and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**. Choose your repo, branch `main`, main file `app.py`.
3. Open **Advanced settings → Secrets** and paste:
   ```
   GROQ_API_KEY = "gsk_your_real_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Click **Deploy** and wait 2–3 minutes. Test it end-to-end with the sample menu.
5. Paste the app link at the top of `README.md`, then commit:
   `git commit -am "Add live app link" && git push`

> If the app shows "Model … is not available", Groq has retired that model. Pick a current one from console.groq.com/docs/models and change `GROQ_MODEL` in Secrets. No code change is needed.

---

## Part F: Submission checklist (from the brief)
☐ `app.py` and `requirements.txt` in the repo
☐ Sample CSV in `data/` (64 rows, at least 50 required)
☐ `prompts/` with all prompts
☐ `.env.example`, with no secrets anywhere in the repo
☐ Meaningful commit history (Part D)
☐ Streamlit Community Cloud link works
☐ API key in app Secrets, not in code
☐ Runs end-to-end on the sample CSV
☐ README: problem and dataset source · AI workflow and prompts · model name · test results · improvement and re-test · responsible AI · live link
☐ `test-log.md` with 10+ inputs, including impossible budget and nut allergy

**Also:** put the repo link in your T.I.M.E. portfolio's `4-ai-mini-project/` folder.

---

## Demo script (about 2 minutes)
1. Upload the menu and show the preview and stats. Point out that "all numbers are from pandas".
2. Type: **"I'm allergic to peanuts, veg, spicy, under 250"**.
3. Show the extracted preferences. Change one value to show the user can correct the AI.
4. Show the cards and the combo. Point out the total, computed by pandas, is within budget.
5. Type **"Full meal for ₹25"** to show the clear message and that no AI call is made.
6. Open `test-log.md` and say: "13 tests, v1 __ passed, v2 __ passed. No nut dish ever appeared, and invented dishes are rejected."

## Viva questions you might get
- **How do you stop invented dishes?** Every `item_id` the AI returns is checked against the filtered menu in `core.verify_recommendations`. Anything not there is rejected and replaced from the pandas ranking.
- **Why filter before the AI?** If the AI never sees a nut dish, it can't recommend one. A final `safety_audit` double-checks anyway.
- **What if the AI misses an allergy?** The rule-based `detect_allergens_in_text` adds it. It errs on the safe side, and the user can untick it.
- **Why not send the whole CSV?** It costs more tokens, risks leaking data, and gives the AI more chances to pick unsafe dishes. Only the filtered rows and 7 columns are sent.
- **Where's the key?** In `st.secrets` on the Cloud and `.env` locally. Both are git-ignored.
