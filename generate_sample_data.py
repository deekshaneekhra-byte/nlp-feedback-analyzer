"""Run this once to regenerate sample_data.csv if needed."""
import pandas as pd
import random
from datetime import datetime, timedelta

random.seed(42)

APP_STORE = [
    # positive
    "Love the new update! The dashboard loads so much faster now.",
    "Clean interface, easy to navigate. My team adopted it in a week.",
    "Best project management tool I've used. Notifications work perfectly.",
    "Great app overall. The mobile sync is seamless.",
    "Five stars. Customer support answered my question in under an hour.",
    "Really impressed by the export functionality. Saves me hours every week.",
    "The dark mode is beautiful. My eyes thank you.",
    "Onboarding flow is super intuitive. Got started without any help.",
    "Collaboration features are excellent. My remote team loves it.",
    "Solid performance, no crashes in 3 months of daily use.",
    "The search is incredibly fast. Finds anything instantly.",
    "Integration with Slack works flawlessly. Highly recommended.",
    "Exactly what I needed for managing client projects. Excellent value.",
    "Quick and responsive. Does everything advertised.",
    "The new kanban board is a game changer for my workflow.",
    # negative
    "App crashes every time I try to attach a file. Completely unusable.",
    "Constant login issues. Have to re-authenticate multiple times a day.",
    "The update broke the calendar view. Now it shows wrong dates.",
    "Way too slow on older iPhones. Unacceptable for a paid app.",
    "Notifications stopped working after the latest update. Please fix.",
    "Can't export to PDF anymore. This was a critical feature for me.",
    "Billing page is confusing. Was charged twice this month.",
    "The app freezes when I have more than 20 tasks open.",
    "Terrible UX after the redesign. Can't find basic features anymore.",
    "Data sync is broken. Lost two hours of work yesterday.",
    "The search function returns irrelevant results half the time.",
    "Camera permission keeps getting reset. Bug in iOS integration.",
    "Keeps logging me out randomly. Very frustrating.",
    "The offline mode doesn't work at all. Why advertise it then?",
    "Reports take forever to generate. Used to be instant.",
    # neutral
    "Decent app. Does what it says but nothing special.",
    "OK for basic use. Missing some advanced features I need.",
    "Works fine most of the time. Had one crash last week.",
    "Average experience. Support was helpful when I had an issue.",
    "It's fine. Not as polished as competitors but functional.",
    "Good enough for personal use. Might not scale for larger teams.",
    "The design is modern but some flows feel unintuitive.",
    "Acceptable performance. Occasional lag during peak hours.",
    "Three stars. Does the job, room for improvement.",
    "Standard features, nothing innovative. Works as expected.",
]

SUPPORT_TICKETS = [
    # positive
    "Your support team resolved my billing issue within 30 minutes. Amazing service!",
    "The agent walked me through the setup step by step. Very patient and helpful.",
    "Quick resolution to my API integration problem. The documentation link was exactly what I needed.",
    "Problem solved on first contact. Couldn't ask for better support.",
    "The team went above and beyond to migrate my data. Truly exceptional.",
    "Fast response and accurate solution. Renewed my subscription because of this.",
    "Support chat was available immediately. Issue fixed in 10 minutes.",
    "Received a follow-up call to make sure everything was working. Great touch.",
    "The workaround provided was clever and solved my problem completely.",
    "Agent was knowledgeable and fixed my SSO configuration in minutes.",
    # negative
    "Waited 3 days for a response. By the time they replied, I had to cancel my project.",
    "Ticket escalated 4 times and still unresolved after two weeks. Extremely frustrated.",
    "The agent didn't understand my question and kept sending irrelevant articles.",
    "Billing error not corrected after 3 separate tickets. I want a refund.",
    "No response to critical bug report for 5 business days. This is unacceptable.",
    "Told my issue was 'not a bug' but it clearly is. Every user on my team has the same problem.",
    "Closed my ticket without resolving it. Had to reopen and start over.",
    "Support hours don't cover my timezone. Business in Asia can't get help.",
    "The fix they provided broke something else. Now I have two problems.",
    "Copy-pasted response doesn't address my specific issue at all.",
    "Asked for a refund, been ignored for 10 days. Considering a chargeback.",
    "Agent admitted they don't know how the feature works. That's not reassuring.",
    # neutral
    "Ticket resolved eventually. Took longer than I'd like but outcome was fine.",
    "Standard support experience. Nothing exceptional either way.",
    "Issue was resolved but communication could be clearer.",
    "Response time was acceptable. Solution worked.",
    "Support was adequate. Three follow-up emails but got there in the end.",
    "The issue was a known bug. At least they acknowledged it and gave a timeline.",
    "Average response time. The agent was professional.",
    "Redirected to documentation. Found the answer eventually.",
    "Got a response within 24 hours. Problem took another day to fully resolve.",
    "Satisfactory support. Would like faster replies in the future.",
]

NPS_SURVEY = [
    # positive / promoter
    "I would absolutely recommend this to anyone managing a distributed team. It's transformed our workflow.",
    "10/10. We switched from Asana and haven't looked back. The automation features save us 5 hours a week.",
    "Highly recommend. The pricing is fair and the product keeps getting better.",
    "Best investment our team made this year. Onboarding new members takes minutes now.",
    "I've recommended it to three other teams at my company. They all love it too.",
    "Product has improved significantly in the past 6 months. Clear roadmap, responsive team.",
    "If you're managing client work, this is the tool. Nothing else comes close at this price point.",
    "The analytics features alone are worth the subscription. Deep insights into team productivity.",
    "Switched from Monday.com. This is far superior for our engineering workflows.",
    "Would recommend. The API is solid and let us build custom integrations easily.",
    "Excellent product. Support is fast and the team actually listens to feature requests.",
    "We've used this for two years. Reliability has been outstanding. 9 out of 10.",
    # negative / detractor
    "I would not recommend right now. Too many bugs and the pricing went up 40% with fewer features.",
    "Switched to a competitor last month. The performance degradation over the past quarter was the last straw.",
    "Not worth the premium price. Missing critical features that competitors offer for less.",
    "The mobile app is so bad it makes the whole product feel half-finished. Can't recommend.",
    "We're actively evaluating alternatives. The recent data loss incident destroyed my trust.",
    "Score: 2. The product direction seems to be moving away from power users toward enterprise bloat.",
    "Would tell people to look at alternatives. Support is too slow for a business-critical tool.",
    "The annual price increase without new features is frustrating. Feels like we're being taken for granted.",
    "We had a major outage during a product launch. Cost us a client. Score is 1.",
    "The new UI is confusing. My whole team complained after the redesign.",
    # neutral / passive
    "It's a solid tool. Not the cheapest but does the job. Would recommend with caveats.",
    "Score: 7. Good product overall, but the reporting module needs work.",
    "Neutral. We use it daily but wouldn't actively promote it.",
    "Depends on your use case. Works well for us but I can see limitations for others.",
    "Decent. The integrations are good but the native features are mediocre.",
    "Score: 6. Has potential. Waiting to see if the roadmap delivers before recommending.",
    "It's fine. My team isn't complaining but they're not excited either.",
    "Middle of the road. Strong core feature set but rough edges on advanced features.",
    "Would recommend to some people. Not the right fit for everyone.",
    "Score: 7. Good value for smaller teams, pricing gets steep as you scale.",
]

sentiment_weights = {
    "app_store":        {"positive": 0.35, "negative": 0.40, "neutral": 0.25},
    "support_ticket":   {"positive": 0.25, "negative": 0.50, "neutral": 0.25},
    "nps_survey":       {"positive": 0.40, "negative": 0.35, "neutral": 0.25},
}

source_pools = {
    "app_store": APP_STORE,
    "support_ticket": SUPPORT_TICKETS,
    "nps_survey": NPS_SURVEY,
}

pos_slices = {
    "app_store":      APP_STORE[:15],
    "support_ticket": SUPPORT_TICKETS[:10],
    "nps_survey":     NPS_SURVEY[:12],
}
neg_slices = {
    "app_store":      APP_STORE[15:30],
    "support_ticket": SUPPORT_TICKETS[10:22],
    "nps_survey":     NPS_SURVEY[12:22],
}
neu_slices = {
    "app_store":      APP_STORE[30:],
    "support_ticket": SUPPORT_TICKETS[22:],
    "nps_survey":     NPS_SURVEY[22:],
}

start_date = datetime(2025, 12, 1)
end_date   = datetime(2026, 5, 31)

rows = []
sources = ["app_store", "support_ticket", "nps_survey"]
counts  = {"app_store": 200, "support_ticket": 160, "nps_survey": 170}

fid = 1
for source, n in counts.items():
    w = sentiment_weights[source]
    sentiments = (
        ["positive"] * int(n * w["positive"]) +
        ["negative"] * int(n * w["negative"]) +
        ["neutral"]  * int(n * w["neutral"])
    )
    # fill remainder
    while len(sentiments) < n:
        sentiments.append(random.choice(["positive", "negative", "neutral"]))
    random.shuffle(sentiments)

    for sent in sentiments:
        pool = pos_slices[source] if sent == "positive" else (
               neg_slices[source] if sent == "negative" else neu_slices[source])
        text = random.choice(pool)
        delta = random.randint(0, (end_date - start_date).days)
        date  = (start_date + timedelta(days=delta)).strftime("%Y-%m-%d")
        rows.append({"feedback_id": f"FB{fid:04d}", "text": text, "date": date, "source": source})
        fid += 1

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("sample_data.csv", index=False)
print(f"Generated {len(df)} rows → sample_data.csv")
