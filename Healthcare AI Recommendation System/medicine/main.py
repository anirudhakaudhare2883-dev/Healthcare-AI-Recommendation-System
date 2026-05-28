from flask import Flask, request, render_template, jsonify, session, redirect, url_for
import numpy as np
import pandas as pd
import os
import time
import re
import html
import feedparser
import hashlib
import urllib.parse
import requests
import json

# -----------------------------
# YouTube client (optional)
# -----------------------------
try:
    from googleapiclient.discovery import build
except ImportError:
    build = None

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")  # read ONLY from environment

# -----------------------------
# Flask app Setup
# -----------------------------
app = Flask(__name__)
app.secret_key = "medical_ai_secret"

# =====================================================
# LOAD NEW INTERACTIVE DATASET
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Path pointing to your new augmented dataset
dataset_path = os.path.join(BASE_DIR, "Final_Augmented_dataset_Diseases_and_Symptoms.csv")

df = pd.read_csv(dataset_path)

possible_names = ["Disease", "disease", "prognosis", "target"]
disease_column = None

for name in possible_names:
    if name in df.columns:
        disease_column = name
        break

if disease_column is None:
    disease_column = df.columns[0]

df.rename(columns={disease_column: "target"}, inplace=True)
symptom_columns = [c for c in df.columns if c != "target"]

# =====================================================
# KNOWLEDGE CACHE
# =====================================================
KNOWLEDGE_FILE = os.path.join(BASE_DIR, "knowledge_base.json")

if os.path.exists(KNOWLEDGE_FILE):
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        knowledge_cache = json.load(f)
else:
    knowledge_cache = {}

def save_cache():
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        json.dump(knowledge_cache, f, indent=4)

# =====================================================
# WIKIPEDIA API & DISEASE INFO ENGINE
# =====================================================
def fetch_wikipedia_summary(disease):
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{disease}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get("extract", "")
    except:
        pass
    return ""

def generate_structured_recommendations(disease):
    d = disease.lower()
    # DIGESTIVE
    if any(x in d for x in ["gastritis", "gastroenteritis", "ileus", "diarrhea", "vomiting"]):
        return {
            "precaution": "Avoid oily/spicy food. Maintain hydration with ORS and clean fluids.",
            "medication": "ORS, antacids (for gastritis), antiemetics if needed. Avoid antibiotics unless prescribed.",
            "diet": "BRAT diet (banana, rice, applesauce, toast), boiled vegetables, coconut water.",
            "workout": "Complete rest. Avoid exercise until recovery."
        }
    # RESPIRATORY
    elif any(x in d for x in ["bronchitis", "pneumonia", "copd", "asthma"]):
        return {
            "precaution": "Avoid cold exposure and smoke. Use mask in polluted areas.",
            "medication": "Bronchodilators, steam inhalation, cough suppressants. Antibiotics if bacterial.",
            "diet": "Warm soups, ginger tea, honey, high-protein diet.",
            "workout": "Breathing exercises (pranayama). Avoid heavy cardio."
        }
    # NEUROLOGICAL
    elif any(x in d for x in ["migraine", "headache", "epilepsy"]):
        return {
            "precaution": "Avoid stress and bright lights. Maintain regular sleep.",
            "medication": "Pain relievers or migraine medication if prescribed.",
            "diet": "Avoid excess caffeine. Eat small regular meals.",
            "workout": "Light yoga and stretching."
        }
    # MUSCULOSKELETAL
    elif any(x in d for x in ["arthritis", "back pain", "joint pain"]):
        return {
            "precaution": "Avoid heavy lifting. Maintain correct posture.",
            "medication": "NSAIDs if prescribed.",
            "diet": "Calcium-rich foods, leafy greens, omega-3 sources.",
            "workout": "Physiotherapy and light stretching."
        }
    # DEFAULT
    else:
        return {
            "precaution": f"For {disease}, consult a physician for accurate diagnosis.",
            "medication": "Follow doctor's prescription only.",
            "diet": "Balanced diet and proper hydration.",
            "workout": "Light activity if condition allows."
        }

def fetch_info(disease):
    key = disease.lower()
    if key in knowledge_cache:
        return knowledge_cache[key]

    description = fetch_wikipedia_summary(disease)
    recommendations = generate_structured_recommendations(disease)

    info = {
        "description": description if description else f"{disease} requires professional medical diagnosis.",
        "precaution": recommendations["precaution"],
        "medication": recommendations["medication"],
        "diet": recommendations["diet"],
        "workout": recommendations["workout"]
    }

    knowledge_cache[key] = info
    save_cache()
    return info

# =====================================================
# QUESTION ALGORITHM & BODY SYSTEMS
# =====================================================
def get_best_question(filtered_df, asked):
    best = None
    best_balance = 1
    for col in symptom_columns:
        if col in asked:
            continue
        if col not in filtered_df.columns:
            continue

        ratio = filtered_df[col].mean()
        balance = abs(0.5 - ratio)
        if balance < best_balance:
            best_balance = balance
            best = col
    return best

def calculate_top5(filtered_df):
    if filtered_df.empty:
        return []
    counts = filtered_df["target"].value_counts()
    total = counts.sum()

    results = []
    for disease, count in counts.items():
        percent = round((count / total) * 100, 2)
        results.append((disease, percent))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:5]

body_systems = {
    "respiratory": ["cough", "shortness_of_breath", "breathing_fast", "chest_tightness"],
    "digestive": ["nausea", "vomiting", "diarrhea", "abdominal_pain"],
    "neurological": ["headache", "dizziness"],
    "musculoskeletal": ["joint_pain", "muscle_pain", "back_pain"],
    "general": ["fever", "chills", "weakness"]
}

for key in body_systems:
    body_systems[key] = [s for s in body_systems[key] if s in symptom_columns]

# -----------------------------
# YouTube Search Logic
# -----------------------------
def search_youtube(query):
    fallback_videos = [
        {"title": "Healthy Lifestyle Tips", "videoId": "Y8Hdf-7d1iQ", "thumbnail": "https://img.youtube.com/vi/Y8Hdf-7d1iQ/hqdefault.jpg"},
        {"title": "Importance of Balanced Diet", "videoId": "xyQY8a-ng6g", "thumbnail": "https://img.youtube.com/vi/xyQY8a-ng6g/hqdefault.jpg"},
        {"title": "Daily Exercise Routine", "videoId": "Y8Hdf-7d1iQ", "thumbnail": "https://img.youtube.com/vi/Y8Hdf-7d1iQ/hqdefault.jpg"},
    ]

    if not build or not YOUTUBE_API_KEY:
        return fallback_videos

    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        req = youtube.search().list(
            part="snippet",
            maxResults=3,
            q=query,
            type="video",
            safeSearch="moderate"
        )
        res = req.execute()

        videos = []
        for item in res.get("items", []):
            vid = item.get("id", {}).get("videoId")
            sn = item.get("snippet", {})
            if not vid:
                continue
            thumbs = sn.get("thumbnails", {})
            thumb = (thumbs.get("high") or thumbs.get("medium") or thumbs.get("default") or {}).get("url")

            videos.append({
                "title": sn.get("title", "Untitled"),
                "videoId": vid,
                "thumbnail": thumb or ""
            })
        return videos if videos else fallback_videos
    except Exception:
        return fallback_videos


# -----------------------------
# LIVE BLOG (RSS) - News Logic
# -----------------------------
DEFAULT_NEWS_IMAGE = "https://images.unsplash.com/photo-1580281657527-47f249e8fcd2?auto=format&fit=crop&q=80&w=1200"
NEWS_CACHE = {"ts": 0, "items": []}
NEWS_TTL_SECONDS = 30 * 60

HEALTH_RSS_SOURCES = [
    ("WHO News", "https://www.who.int/rss-feeds/news-english.xml"),
    ("CDC Newsroom", "https://tools.cdc.gov/api/v2/resources/media/403372.rss"),
    ("NIH News Releases", "https://www.nih.gov/news-events/news-releases/rss.xml"),
    ("Medical Xpress", "https://medicalxpress.com/rss-feed/"),
]

def _clean_text(s: str) -> str:
    if not s: return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _extract_image(entry) -> str:
    candidates = []
    media = entry.get("media_content") or entry.get("media_thumbnail")
    if isinstance(media, list):
        for m in media:
            if m.get("url"): candidates.append(m.get("url"))

    for l in (entry.get("links") or []):
        href, ltype, rel = l.get("href"), (l.get("type") or "").lower(), (l.get("rel") or "").lower()
        if href and (rel == "enclosure" or "image" in ltype):
            candidates.append(href)

    blob = entry.get("summary", "") or entry.get("description", "") or ""
    m = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', blob, flags=re.I)
    if m: candidates.append(m.group(1))

    for url in candidates:
        if not url: continue
        url = url.strip()
        if url.startswith("//"): url = "https:" + url
        if url.startswith("http"): return url
    return ""

def _proxy_image(url: str) -> str:
    if not url or not url.startswith("http"): return DEFAULT_NEWS_IMAGE
    clean = url.replace("https://", "").replace("http://", "")
    return f"https://images.weserv.nl/?url={urllib.parse.quote(clean, safe='')}&w=1200&fit=cover"

def fetch_health_news(limit: int = 12, force: bool = False):
    now = time.time()
    if (not force) and NEWS_CACHE["items"] and (now - NEWS_CACHE["ts"] < NEWS_TTL_SECONDS):
        return NEWS_CACHE["items"][:limit]

    items = []
    seen_links = set()

    for source_name, url in HEALTH_RSS_SOURCES:
        feed = feedparser.parse(url)
        for entry in feed.get("entries", []):
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            published = entry.get("published", "") or entry.get("updated", "") or "Latest"

            raw_summary = entry.get("summary", "") or entry.get("description", "") or ""
            summary_text = _clean_text(raw_summary)

            if not title or not link or link in seen_links: continue
            seen_links.add(link)

            post_id = hashlib.sha1(link.encode("utf-8")).hexdigest()[:16]
            image = _proxy_image(_extract_image(entry))
            excerpt = summary_text[:220] + ("..." if len(summary_text) > 220 else "")
            content_html = f'<p>{html.escape(summary_text)}</p><p><strong>Source:</strong> <a href="{link}" target="_blank">Original Article</a></p>'

            items.append({
                "id": post_id, "title": title, "author": source_name,
                "date": published, "image": image, "excerpt": excerpt,
                "content": content_html, "source_url": link
            })

    NEWS_CACHE["ts"] = now
    NEWS_CACHE["items"] = items
    return items[:limit]

def get_post_by_id(post_id: str):
    for p in fetch_health_news(limit=60):
        if p["id"] == post_id: return p
    return None


# =====================================================
# MAIN ROUTES
# =====================================================
@app.route("/")
def landing_page():
    # Landing page template
    return render_template("landing.html")

# The unified predictive interactive checker route
@app.route("/predict", methods=["GET", "POST"])
def predict_route():
    if "stage" not in session:
        session["stage"] = "system"

    stage = session["stage"]

    # STAGE 1: Choose System
    if stage == "system":
        if request.method == "POST":
            system = request.form.get("system")
            if system in body_systems:
                session.clear()
                session["stage"] = "question"
                session["system"] = system
                session["yes"] = []
                session["no"] = []
                session["asked"] = []
                return redirect(url_for("predict_route"))
        return render_template("predict.html", stage="system", systems=body_systems.keys())

    # STAGE 2: Answer Questions
    if stage == "question":
        yes = session.get("yes", [])
        no = session.get("no", [])
        asked = session.get("asked", [])
        system = session.get("system")

        mask = pd.Series(True, index=df.index)
        for s in yes: mask &= (df[s] == 1)
        for s in no: mask &= (df[s] == 0)

        filtered_df = df[mask]
        remaining = filtered_df["target"].nunique()

        if request.method == "POST":
            # Optional check to restart form
            if request.form.get("reset"):
                session.clear()
                return redirect(url_for("predict_route"))

            symptom = request.form.get("symptom")
            answer = request.form.get("answer")

            if symptom and symptom in symptom_columns:
                if symptom not in asked: asked.append(symptom)
                if answer == "yes": yes.append(symptom)
                elif answer == "no": no.append(symptom)

                session["yes"] = yes
                session["no"] = no
                session["asked"] = asked

            return redirect(url_for("predict_route"))

        # Transition to Result if filtered enough
        if remaining <= 5 or len(asked) >= 10:
            session["stage"] = "result"
            return redirect(url_for("predict_route"))

        # Ask primary body system questions first
        for s in body_systems.get(system, []):
            if s not in asked:
                return render_template("predict.html", stage="question", symptom=s, remaining=remaining)

        # Fall back to algorithmic best question
        next_q = get_best_question(filtered_df, asked)
        if not next_q:
            session["stage"] = "result"
            return redirect(url_for("predict_route"))

        return render_template("predict.html", stage="question", symptom=next_q, remaining=remaining)

    # STAGE 3: Show Result
    if stage == "result":
        yes = session.get("yes", [])
        no = session.get("no", [])

        mask = pd.Series(True, index=df.index)
        for s in yes: mask &= (df[s] == 1)
        for s in no: mask &= (df[s] == 0)

        filtered_df = df[mask]
        results = calculate_top5(filtered_df)

        if not results:
            session.clear()
            return render_template("predict.html", stage="result", final_output=None)

        top_disease, top_percent = results[0]
        other_diseases = [d[0] for d in results[1:]]

        # Fetch disease details
        info = fetch_info(top_disease)
        youtube_videos = search_youtube(top_disease + " treatment and natural remedies")

        final_output = {
            "primary_disease": top_disease,
            "confidence": top_percent,
            "other_possibilities": other_diseases,
            "description": info["description"],
            "precaution": info["precaution"],
            "medication": info["medication"],
            "diet": info["diet"],
            "workout": info["workout"],
            "youtube_videos": youtube_videos
        }

        # Clear session to allow new diagnosis next time user visits /predict
        session.clear()

        return render_template("predict.html", stage="result", final_output=final_output)

# Static Pages
@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/developer")
def developer():
    return render_template("developer.html")

# Blog / Live News
@app.route("/blog")
def blog():
    force = request.args.get("force") == "1"
    posts = fetch_health_news(limit=18, force=force)
    return render_template("blog.html", posts=posts)

@app.route("/blog/<post_id>")
def blog_detail(post_id):
    post = get_post_by_id(post_id)
    if post:
        return render_template("blog_detail.html", post=post)
    return "Post not found (try reloading /blog).", 404

@app.route("/api/news")
def api_news():
    force = request.args.get("force") == "1"
    posts = fetch_health_news(limit=18, force=force)
    return jsonify(posts)

@app.route("/antigravity")
def antigravity_hero():
    return render_template("antigravity.html")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)