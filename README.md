Backstory: A Gemini model reads each user review, assigns a sentiment and one of eight issue categories, and a lookup table maps the category to the team that owns that issue. A complaint is only routed to a team once 5 reviews in the same category arrive within 7 days, so teams see patterns instead of one-off comments.

Curious how it works? Let me explain:

1. Collect. Real people submit reviews through a Google Form; responses land in a Google Sheet.
2. Classify. A Gemini model (gemini-3.5-flash-lite, temperature 0) returns JSON: sentiment, category, an optional second category, and a one-line problem description. Reviews the model cannot place, or fails on, go to a human reviewer.
3. Look up the team. The model only picks the category. A plain lookup table picks the team, which keeps routing predictable and easy to audit.
4. Apply the rule. Complaints wait until 5 in the same category fall inside a 7-day window, then they move to the team's tab (earlier waiting reviews are released too). Positive feedback is logged only.
5. Evaluate. I hand-labeled every review and kept the labels in a separate tab the model never sees.

The categories were designed from the first 31 reviews, so scoring on those would be leaky. I then collected 20 new reviews, labeled them before running anything, and ran the same model and prompt once with no tuning afterwards.

SET 1. First 31 reviews (used to design the categories, so not a fair test) - Category Accuracy: 100% , Sentiment Accuracy: 90%
SET 2. 20 unseen reviews - Category Accuracy: 75%, Sentiment Accuracy: 85%

What the misses showed:

1. Complaints about Gemini not following instructions had no good category in my taxonomy, so the gap is in the category design.
2. Two all-praise reviews were labeled inconsistently with my own taxonomy.
3. Sentiment disagreements were all reviews containing both praise and a complaint, where "mixed" versus "negative" is a judgment call.

Despite the wonder somethings can make you wander. Here are the limitations:

1. Small dataset (about 50 labeled reviews), all labeled by one person. Treat the percentages as a first look.
2. Three positive-only reviews were never labeled, so the Positive feedback category is untested.
3. "Routing" is a demo: reviews move between tabs in a Google Sheet; nothing is sent to real teams.
4. A threshold reduces noise but can delay a single serious review. A production version would need an exception for urgent cases.
5. Not built yet: a model that predicts when the classifier is likely to be wrong (too few mistakes so far to learn from).

