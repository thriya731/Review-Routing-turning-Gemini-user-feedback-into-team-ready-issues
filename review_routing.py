#log in
from google.colab import auth
auth.authenticate_user()

#setup and load data
import json, time
import gspread
import pandas as pd
from google.auth import default

SHEET_URL = "GOOGLE_SHEET_URL"   # form responses + answer key 
RAW_TAB = "AI"                      # form responses tab
KEY_TAB = "Labeled sheet"                # hand-labeled answer key tab
TS_FORMAT = "%d/%m/%Y %H:%M:%S"             # day-first timestamps from the Google Form

creds, _ = default()
gc = gspread.authorize(creds)
sheet = gc.open_by_url(GOOGLE_SHEET_URL)

# Raw reviews
raw_tab = sheet.worksheet(RAW_TAB)
raw_df = pd.DataFrame(raw_tab.get_all_records())

review_col = [c for c in raw_df.columns if c.strip().startswith("Based on your experience")][0]
raw_df = raw_df.rename(columns={review_col: "Review"})

# Drop the hand-typed complaint type so the model can never see the answer.
raw_df = raw_df.drop(columns=[c for c in raw_df.columns if c.strip() == "Type of Complaint"])

# Answer key lives in its own table, the model is never given it.
key_tab = sheet.worksheet(KEY_TAB)
key_df = pd.DataFrame(key_tab.get_all_records())

print(list(raw_df.columns), "| reviews:", len(raw_df), "| key rows:", len(key_df))

#install the Gemini tool
!pip install -q -U google-genai

#connect to Gemini
from google import genai
from google.genai import types
from google.colab import userdata

client = genai.Client(api_key=userdata.get("API"))
MODEL = "gemini-3.5-flash-lite"

#taxonomy
taxonomy = {
    "Response length": {"primary": "Model Behavior", "additional": "Product Management"},
    "Accuracy and trust": {"primary": "Model Training", "additional": "Search & Grounding Engineering"},
    "Memory and context": {"primary": "Personalization & Memory", "additional": "Conversation Infrastructure"},
    "Tone and style": {"primary": "Product Design", "additional": "Model Evaluation"},
    "Integration and control": {"primary": "Ecosystem Engineering", "additional": "Product UX"},
    "Speed and device problems": {"primary": "Platform Engineering", "additional": "App Reliability"},
    "Positive feedback": {"primary": "Product team", "additional": ""},
    "Other / not sure": {"primary": "Human reviewer", "additional": ""},
}

# Every label in the answer key must exist in the taxonomy.
print(set(key_df["True Category"]) - set(taxonomy.keys()))

#prompt
PROMPT_TEMPLATE = """You are helping a product team sort user reviews of Gemini.

Read the review and give these fields:
- sentiment: positive, negative, or mixed
- category: exactly one of the categories below
- second_category: another category if the review has a second problem, otherwise "none"
- problem: one short plain sentence describing the problem ("none" if there is no problem)

Categories:
- Response length: answers are too long, repetitive, or padded
- Accuracy and trust: wrong, inconsistent, or unreliable answers
- Memory and context: forgets earlier instructions or conversation details
- Tone and style: robotic, overly structured, or unnatural
- Integration and control: unhappy with Gemini built into Google products, wants more control
- Speed and device problems: slow, laggy, crashes, or problems on a specific device
- Positive feedback: only praise, no complaint
- Other / not sure: unclear or does not fit any category

Rules:
- If the review contains any complaint, choose a complaint category, even if the tone is positive.
- Use "Positive feedback" only when there is no complaint at all.
- Judge the meaning of the review, not single words.

Reply with JSON only, using the keys sentiment, category, second_category, and problem.

Review:
{review}
"""

def build_prompt(review):
    return PROMPT_TEMPLATE.replace("{review}", review)

#classify one review
def classify(review):
    result = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=build_prompt(review),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0
                )
            )
            result = json.loads(response.text)
            break
        except Exception as e:
            print("Attempt", attempt + 1, "failed:", str(e)[:150])
            time.sleep(30)

    if result is None:
        result = {"category": "Other / not sure",
                  "problem": "Model failed, needs a human look"}

    if result.get("category") not in taxonomy:
        result["category"] = "Other / not sure"

    for key in ["sentiment", "second_category", "problem"]:
        result.setdefault(key, "none")

    team = taxonomy[result["category"]]
    result["primary_team"] = team["primary"]
    result["additional_team"] = team["additional"]
    return result

#split off the unseen reviews and match them to your labels
CUTOFF = "2026-11-17"

raw_df["Timestamp_dt"] = pd.to_datetime(raw_df["Timestamp"], format=TS_FORMAT)
new_df = raw_df[raw_df["Timestamp_dt"] >= CUTOFF].reset_index(drop=True)

# Match each review to its label by review text.
new_df["match_key"] = new_df["Review"].str.strip(" .")
key_df["match_key"] = key_df["Original review"].str.strip(" .")

print("New reviews with a label:", new_df["match_key"].isin(key_df["match_key"]).sum(), "of", len(new_df))

#running the model on the unseen reviews
test_results = []

for i in range(len(new_df)):
    review = new_df.loc[i, "Review"]
    result = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=build_prompt(review),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0
                )
            )
            result = json.loads(response.text)
            break
        except Exception as e:
            print("Review", i, "attempt", attempt + 1, "failed:", str(e)[:150])
            time.sleep(30)
    if result is None:
        result = {"sentiment": "error", "category": "error",
                  "second_category": "error", "problem": "failed after 3 attempts"}
    result["Review"] = review
    result["match_key"] = new_df.loc[i, "match_key"]
    test_results.append(result)
    print("Done", i + 1, "of", len(new_df))
    time.sleep(6)

test_df = pd.DataFrame(test_results)
print("Errors:", (test_df["category"] == "error").sum())

test_compare = test_df.merge(key_df, on="match_key")
print("Rows compared:", len(test_compare))

#compare to labels
test_compare["category_match"] = test_compare["category"].str.strip() == test_compare["True Category"].str.strip()
test_compare["sentiment_match"] = test_compare["sentiment"].str.strip().str.lower() == test_compare["True sentiment"].str.strip().str.lower()

print("Category accuracy:", test_compare["category_match"].mean())
print("Sentiment accuracy:", test_compare["sentiment_match"].mean())

#error analysis
test_compare["is_wrong"] = ~test_compare["category_match"]
test_compare["word_count"] = test_compare["Review"].str.split().str.len()
test_compare["has_second"] = test_compare["second_category"] != "none"

print(test_compare.groupby("has_second")["is_wrong"].agg(["sum", "count", "mean"]))
print()
print(test_compare.groupby("is_wrong")["word_count"].mean())

#sentiment disagreements
wrong_s = test_compare[~test_compare["sentiment_match"]]

for _, row in wrong_s.iterrows():
    print("S.no", row["S.no"], "| model:", row["sentiment"], "| label:", row["True sentiment"])
    print("Review:", row["Original review"][:120])
    print()

#two routing rules
THRESHOLD = 5        # complaints needed in one category...
WINDOW_DAYS = 7      # ...within this many days before a team gets them
WINDOW = pd.Timedelta(days=WINDOW_DAYS)

#create the demo sheet
out = gc.create("Review Routing Demo")

headers = ["Timestamp", "Review", "Sentiment", "Category", "Second category",
           "Problem", "Primary team", "Additional team", "Status"]

all_tab = out.sheet1
all_tab.update_title("All routed")
all_tab.append_row(headers)

tab_names = ["Human review", "Model Behavior", "Model Training",
             "Personalization & Memory", "Product Design",
             "Ecosystem Engineering", "Platform Engineering"]

for name in tab_names:
    tab = out.add_worksheet(title=name, rows=200, cols=len(headers))
    tab.append_row(headers)

print(out.url)

#the counting rule, with a quick test on made-up dates
def count_recent(category, when, history):
    return sum(1 for h in history
               if h["category"] == category and when - WINDOW <= h["when"] <= when)

def decide(category, when, history):
    if category == "Other / not sure":
        return "human", None
    if category == "Positive feedback":
        return "logged", None
    n = count_recent(category, when, history) + 1
    if n >= THRESHOLD:
        return "route", n
    return "wait", n

# Sanity check with made-up dates.
t0 = pd.Timestamp("2026-11-01")
history = [{"category": "Memory and context", "when": t0 + pd.Timedelta(days=d)}
           for d in [0, 1, 2, 3]]

print(decide("Memory and context", t0 + pd.Timedelta(days=4), history))    # route, 5
print(decide("Memory and context", t0 + pd.Timedelta(days=12), history))   # wait, 1
print(decide("Accuracy and trust", t0 + pd.Timedelta(days=4), history))    # wait, 1
print(decide("Positive feedback", t0 + pd.Timedelta(days=4), history))     # logged
print(decide("Other / not sure", t0 + pd.Timedelta(days=4), history))      # human

#classify new reviews, plan, and write to the sheet
def get_done_timestamps():
    rows = all_tab.get_all_records()
    return set(str(r["Timestamp"]) for r in rows)

def classify_new(limit=5):
    """Classify the oldest reviews that are not yet in 'All routed' (calls the Gemini API)."""
    done = get_done_timestamps()
    todo = raw_df[~raw_df["Timestamp"].astype(str).isin(done)].copy()
    todo["when"] = pd.to_datetime(todo["Timestamp"], format=TS_FORMAT)
    todo = todo.sort_values("when").head(limit)

    rows = []
    for _, r in todo.iterrows():
        res = classify(r["Review"])
        rows.append({"Timestamp": r["Timestamp"], "when": r["when"],
                     "Review": r["Review"], **res})
        print("Classified", len(rows), "of", len(todo))
        time.sleep(6)   # stay under the free-tier requests-per-minute limit
    return pd.DataFrame(rows)

def load_history():
    rows = all_tab.get_all_records()
    return [{"category": r["Category"],
             "when": pd.to_datetime(str(r["Timestamp"]), format=TS_FORMAT)}
            for r in rows]

def plan(batch):
    history = load_history()
    statuses = []
    route_to = []
    for _, r in batch.iterrows():
        action, n = decide(r["category"], r["when"], history)
        if action == "route":
            statuses.append(f"Routed to {r['primary_team']}")
            route_to.append(r["primary_team"])
        elif action == "wait":
            statuses.append(f"Waiting ({n} of {THRESHOLD})")
            route_to.append("")
        elif action == "human":
            statuses.append("Sent to human reviewer")
            route_to.append("Human review")
        else:
            statuses.append("Logged (positive)")
            route_to.append("")
        history.append({"category": r["category"], "when": r["when"]})
    result = batch.copy()
    result["Status"] = statuses
    result["route_to"] = route_to
    return result

def to_row(r):
    return [str(r["Timestamp"]), r["Review"], r["sentiment"], r["category"],
            r["second_category"], r["problem"], r["primary_team"],
            r["additional_team"], r["Status"]]

def write_plan(planned):
    all_tab.append_rows([to_row(r) for _, r in planned.iterrows()],
                        value_input_option="RAW")
    for _, r in planned.iterrows():
        if r["route_to"]:
            out.worksheet(r["route_to"]).append_row(to_row(r), value_input_option="RAW")
            time.sleep(1.2)   # stay under the Sheets write limit
    print("Wrote", len(planned), "reviews")

#release waiting reviews, and the one-click function
def release_waiting():
    """When a category reaches the threshold, move its earlier waiting reviews to the team tab."""
    values = all_tab.get_all_values()
    header, rows = values[0], values[1:]
    ix = {name: i for i, name in enumerate(header)}

    def when_of(row):
        return pd.to_datetime(row[ix["Timestamp"]], format=TS_FORMAT)

    latest_routed = {}
    for row in rows:
        if row[ix["Status"]].startswith("Routed to"):
            cat, t = row[ix["Category"]], when_of(row)
            if cat not in latest_routed or t > latest_routed[cat]:
                latest_routed[cat] = t

    updates = []
    moved = {}
    for n, row in enumerate(rows):
        cat = row[ix["Category"]]
        if row[ix["Status"]].startswith("Waiting") and cat in latest_routed:
            t = when_of(row)
            if latest_routed[cat] - WINDOW <= t <= latest_routed[cat]:
                team = row[ix["Primary team"]]
                new_status = "Routed to " + team
                updates.append({"range": f"I{n + 2}", "values": [[new_status]]})   # column I = Status
                row[ix["Status"]] = new_status
                moved.setdefault(team, []).append(row)

    if updates:
        all_tab.batch_update(updates, value_input_option="RAW")
        for team, team_rows in moved.items():
            out.worksheet(team).append_rows(team_rows, value_input_option="RAW")
            time.sleep(1.2)
    print("Released", len(updates), "waiting reviews")

def run_pipeline(limit=10):
    """One click: classify new reviews, apply the rule, write to the sheets, release waiting reviews."""
    batch = classify_new(limit=limit)
    if len(batch) == 0:
        print("No new reviews to process")
        return
    planned = plan(batch)
    write_plan(planned)
    release_waiting()
    print(planned[["Timestamp", "category", "Status"]])
#run it
run_pipeline(limit=20)   # safe to re-run: reviews already in "All routed" are skipped
