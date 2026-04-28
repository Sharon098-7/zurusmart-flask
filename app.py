from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle, os, re
from geopy.distance import geodesic
from dotenv import load_dotenv
from difflib import get_close_matches

try:
    import google.generativeai as genai
except:
    genai = None

load_dotenv()
app = Flask(__name__)
CORS(app)

# Load data
with open("model/hybrid_df.pkl", "rb") as f:
    hybrid_df = pickle.load(f)

# Load conservancies data (which already has website_url column)
conservancies_df = pd.read_csv("data/AllConservancies.csv")
attractions_df = pd.read_csv("data/NearbyAttractions.csv")
try:
    userhistory_df = pd.read_csv("data/UserHistory.csv")
except:
    userhistory_df = pd.DataFrame(columns=["user_id", "conservancy_id"])

# Print debug info about conservancies_df
print(f"\n📊 DEBUG: conservancies_df info:")
print(f"Shape: {conservancies_df.shape}")
print(f"Columns: {conservancies_df.columns.tolist()}")
print(f"conservancy_id dtype: {conservancies_df['conservancy_id'].dtype}")
print(f"Sample conservancy_ids: {conservancies_df['conservancy_id'].head().tolist()}")

# Check if website_url column exists in CSV
if 'website_url' in conservancies_df.columns:
    print(f"\n✅ Found website_url column in CSV")
    
    # Clean up the website_url column
    conservancies_df['website_url'] = conservancies_df['website_url'].fillna("N/A")
    conservancies_df['website_url'] = conservancies_df['website_url'].astype(str).str.strip()
    conservancies_df['website_url'] = conservancies_df['website_url'].apply(
        lambda x: "N/A" if x.lower() in ["", "nan", "none", "null", "n/a"] else x
    )
    
    # Count valid URLs
    valid_urls = conservancies_df[conservancies_df['website_url'] != "N/A"].shape[0]
    print(f"✅ Found {valid_urls} valid website URLs in CSV")
    
    # Show sample URLs
    sample_urls = conservancies_df[conservancies_df['website_url'] != "N/A"][['conservancy', 'conservancy_id', 'website_url']].head(10)
    if not sample_urls.empty:
        print(f"\n📝 Sample URLs from CSV:")
        for _, row in sample_urls.iterrows():
            print(f"  ID {row['conservancy_id']} - {row['conservancy']}: {row['website_url']}")
else:
    print(f"\n❌ No website_url column found in CSV!")
    print(f"Available columns: {conservancies_df.columns.tolist()}")
    conservancies_df["website_url"] = "N/A"

# Debug: Check final data
print(f"\n📋 Final check - Sample conservancies with website URLs:")
sample = conservancies_df[['conservancy', 'conservancy_id', 'website_url']].head(10)
for _, row in sample.iterrows():
    status = "✅" if row['website_url'] != "N/A" else "❌"
    print(f"  {status} {row['conservancy']} (ID: {row['conservancy_id']}): '{row['website_url']}'")

# Count actual website URLs
has_real_website = conservancies_df[conservancies_df['website_url'] != "N/A"].shape[0]
print(f"\n🌐 Conservancies with actual website URLs: {has_real_website}/{len(conservancies_df)}")

# Gemini setup
gemini_model = None
gemini_quota_exceeded = False
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if genai and GEMINI_KEY:
    try:
        genai.configure(api_key=GEMINI_KEY)
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        print("✅ Gemini AI initialized successfully")
    except Exception as e:
        print("❌ Gemini error:", e)
else:
    print("⚠️ Gemini not configured - using fallback responses")

def safe_get(row, col):
    """Safely get value from row, handling NaN and None properly"""
    if col not in row:
        return "N/A"
    val = row[col]
    if pd.isna(val) or val is None:
        return "N/A"
    
    val_str = str(val).strip()
    if val_str == "" or val_str.lower() in ["nan", "none", "null"]:
        return "N/A"
    
    return val_str

def explode_vals(series, full_phrase=False):
    vals = set()
    for cell in series.dropna():
        s = str(cell).lower()
        if full_phrase and s.strip():
            vals.add(s.strip())
        parts = re.split(r",|;|/|\|", s)
        for p in parts:
            if (p := p.strip()) and len(p) > 1:
                vals.add(p)
    return sorted(vals)

KEYWORDS = {
    "regions": explode_vals(conservancies_df["region"]),
    "animals": explode_vals(conservancies_df["species_name"]),
    "cultures": explode_vals(conservancies_df["culture"], True),
    "activities": explode_vals(conservancies_df["activity_name"], True),
    "months": ["january","february","march","april","may","june","july","august","september","october","november","december"]
}

def fuzzy_find_conservancy(name):
    if not name:
        return None
    n = name.lower().strip()
    variants = [n, n + " conservancy"] if not n.endswith(" conservancy") else [n, n.replace(" conservancy", "")]
    
    for v in set(variants):
        match = conservancies_df[conservancies_df['conservancy'].str.lower().eq(v)]
        if not match.empty:
            return match.iloc[0]['conservancy']
        match = conservancies_df[conservancies_df['conservancy'].str.lower().str.contains(rf"\b{re.escape(v)}\b", na=False)]
        if not match.empty:
            return match.iloc[0]['conservancy']
    
    matches = get_close_matches(name, conservancies_df['conservancy'].unique(), n=1, cutoff=0.6)
    return matches[0] if matches else None

def create_google_maps_url(lat, lon):
    """Create a Google Maps URL from latitude and longitude"""
    if lat == "N/A" or lon == "N/A":
        return None
    try:
        return f"https://www.google.com/maps?q={lat},{lon}"
    except:
        return None

def create_conservancy_page_url(cons_id):
    if cons_id == "N/A" or not cons_id:
        return None
    return f"/ZURUSMART/conservancies.php?id={cons_id}"

def get_conservancy_info(name):
    cons = fuzzy_find_conservancy(name)
    if not cons:
        return None
    
    row = conservancies_df[conservancies_df['conservancy'] == cons].iloc[0]

    info_fields = [
        ("conservancy", "conservancy"),
        ("conservancy_id", "conservancy_id"),
        ("region", "region"),
        ("wildlife", "species_name"),
        ("activities", "activity_name"),
        ("culture", "culture"),
        ("best_time", "best_visit_time"),
        ("latitude", "latitude"),
        ("longitude", "longitude"),
        ("website", "website_url")
    ]
    
    info = {}
    for key, col in info_fields:
        info[key] = safe_get(row, col)
    
    info["maps_url"] = create_google_maps_url(info.get("latitude"), info.get("longitude"))
    info["page_url"] = create_conservancy_page_url(info.get("conservancy_id"))
    
    return info

def search_conservancies_by_wildlife(animal, limit=10):
    a = animal.lower().strip()
    variants = [a, a+'s', a[:-1] if a.endswith('s') else a, a+'es', a[:-2] if a.endswith('es') else a]
    pattern = '|'.join([re.escape(v) for v in variants])
    matches = conservancies_df[conservancies_df['species_name'].str.lower().str.contains(pattern, na=False, regex=True)]
    
    results = []
    for _, r in matches.head(limit).iterrows():
        result = {
            "conservancy": safe_get(r, "conservancy"),
            "region": safe_get(r, "region"),
            "wildlife": safe_get(r, "species_name"),
            "activities": safe_get(r, "activity_name"),
            "website": safe_get(r, "website_url")
        }
        results.append(result)
    
    return results

def get_nearby_attractions(cons_id, max_km=30, max_n=3):
    try:
        cons = conservancies_df[conservancies_df["conservancy_id"] == str(cons_id)]
        if cons.empty:
            return "Not found"
        lat, lon = cons.iloc[0][["latitude","longitude"]]
        df = attractions_df.copy()
        df["distance_km"] = df.apply(lambda r: geodesic((lat,lon),(r["latitude"],r["longitude"])).km, axis=1)
        df = df[df["distance_km"] <= max_km].sort_values("distance_km").head(max_n)
        return ", ".join([f"{r['attraction']} ({r['distance_km']:.1f} km)" for _, r in df.iterrows()]) if not df.empty else "No nearby attractions."
    except:
        return "No nearby attractions."

def normalize_recommendation_intent(text):
    triggers = ["recommend", "suggest", "advise", "i would like", "i want", "can you recommend", "can you suggest", "help me choose", "show me", "i need", "looking for", "find me"]
    txt_low = text.lower()
    txt_low = re.sub(r'\bconsa[vw]anc[yi]\b', 'conservancy', txt_low)
    txt_low = re.sub(r'\bconservanc[yi]es\b', 'conservancies', txt_low)
    
    if any(t in txt_low for t in triggers):
        cleaned = re.sub(r"(can you|please|kindly|show me)?\s*(recommend|suggest|advise|help me choose|i would like|i want|i need|looking for|find me)\s*(conservancy|conservancies|me|a|an|the)?\s*", "", txt_low).strip()
        cleaned = re.sub(r"^(in|at|for|with|a|an|the)\s+", "", cleaned)
        return cleaned, True
    return text, False

def search_in_data(query, col):
    q = query.lower().strip()
    results = []
    for cell in conservancies_df[col].dropna().astype(str):
        if q in cell.lower():
            results.append(cell)
    return list(set(results))[:10]

def extract_preferences(text):
    txt_low = (text or "").lower()
    found = {k: [] for k in KEYWORDS}    
    if m := re.search(r"which conservancies have\s+(.+)", txt_low):
        item = m.group(1).strip()
        for cat in ["animals", "activities", "cultures"]:
            for kw in KEYWORDS[cat]:
                if kw in item or item in kw:
                    found[cat].append(kw)
                    return found, {cat: kw}, True
    
    for k in ["regions", "animals", "activities", "months"]:
        for it in KEYWORDS[k]:
            if re.search(rf"\b{re.escape(it)}\b", txt_low):
                found[k].append(it)
    
    culture_matches = search_in_data(txt_low, "culture")
    for match in culture_matches:
        for kw in KEYWORDS["cultures"]:
            if match.lower() in kw or kw in match.lower():
                if kw not in found["cultures"]:
                    found["cultures"].append(kw)
    
    like_pats = ["i like", "i love", "i prefer", "i want", "i need", "looking for", "interested in"]
    for pat in like_pats:
        if pat in txt_low and (m := re.search(rf"{pat}\s+(.+?)(?:\.|$|\?|,)", txt_low)):
            liked = m.group(1).strip()
            for k in ["cultures", "regions", "animals", "activities"]:
                for it in KEYWORDS[k]:
                    if it in liked or liked in it:
                        found[k].append(it)
                        break
    
    if len(txt_low.split()) <= 2 and not any(found.values()):
        q = txt_low.strip()
        for k in ["months", "animals", "activities", "cultures", "regions"]:
            for it in KEYWORDS[k]:
                if q in it or it in q:
                    found[k].append(it)
                    break
            if found[k]:
                break
    
    prefs = {k: (found[k][0] if k != "cultures" else 
                 (lambda: next((conservancies_df[conservancies_df["culture"].str.contains(found[k][0], case=False, na=False)].iloc[0]["culture"]
                 if not conservancies_df[conservancies_df["culture"].str.contains(found[k][0], case=False, na=False)].empty else found[k][0]), found[k][0]))())
             if found[k] else None for k in found}
    
    is_q = any(q in txt_low for q in ["what is","tell me about","are there","do you have","where is","information about","details about","best time","when to visit","which conservancies","where can i"])
    return found, prefs, is_q

def hybrid_recommend(region=None, animal=None, culture=None, besttime=None, activity=None, top_n=5, user_id=None):
    df = hybrid_df.copy()
    
    df['conservancy_id'] = df['conservancy_id'].astype(str)
    
    conds = []
    
    if region:
        r_low = region.lower()
        if r_low in [r.lower() for r in KEYWORDS["regions"]]:
            conds.append(df["region"].str.lower().str.contains(r_low, na=False))
    for col, val in [("species_name", animal), ("culture", culture), ("activity_name", activity), ("best_visit_time", besttime)]:
        if val:
            conds.append(df[col].str.lower().str.contains(val.lower(), na=False))
    
    if conds:
        df = df[conds[0]] if len(conds) == 1 else df[[any(c.iloc[i] for c in conds) for i in range(len(df))]]
    
    df["hybrid_score"] = 0
    for col, val in [("region", region), ("species_name", animal), ("culture", culture), ("activity_name", activity), ("best_visit_time", besttime)]:
        if val:
            v_low = val.lower()
            df.loc[df[col].str.lower().str.contains(v_low, na=False), "hybrid_score"] += 1.0
    
    if user_id and not userhistory_df.empty:
        try:
            userhistory_df['conservancy_id'] = userhistory_df['conservancy_id'].astype(str)
            visited = userhistory_df[userhistory_df["user_id"] == int(user_id)]["conservancy_id"].tolist()
            if visited:
                df.loc[df["conservancy_id"].isin(visited), "hybrid_score"] *= 0.7
        except:
            pass
    
    df = df.sort_values("hybrid_score", ascending=False).head(top_n)
    
    if not df.empty:
        df["nearby_attractions"] = df["conservancy_id"].apply(get_nearby_attractions)
        df["maps_url"] = df.apply(lambda r: create_google_maps_url(r.get("latitude"), r.get("longitude")), axis=1)
        
        df["website_url"] = df["conservancy_id"].apply(
            lambda x: safe_get(
                conservancies_df[conservancies_df["conservancy_id"] == str(x)].iloc[0], 
                "website_url"
            ) if not conservancies_df[conservancies_df["conservancy_id"] == str(x)].empty else "N/A"
        )
        
        print("\n[DEBUG hybrid_recommend] Website URLs in recommendations:")
        for _, row in df.iterrows():
            print(f"  {row['conservancy']} (ID: {row['conservancy_id']}): '{row.get('website_url', 'N/A')}'")
    
    cols = ["conservancy", "conservancy_id", "region", "species_name", "activity_name", "culture", 
            "best_visit_time", "hybrid_score", "nearby_attractions", "maps_url", "latitude", 
            "longitude", "website_url"]
    
    for c in cols:
        if c not in df.columns:
            df[c] = "N/A"
    
    return df[cols].reset_index(drop=True)

def format_list(items, limit=3):
    lst = items.split(',') if items and items != 'N/A' else []
    disp = ', '.join([i.strip() for i in lst[:limit]])
    return disp + (f" and {len(lst) - limit} more" if len(lst) > limit else "")

def format_conservancy_rich(info):
    wildlife = [w.strip() for w in str(info.get('wildlife', '')).split(',') if w.strip() and w.strip() != 'N/A']
    activities = [a.strip() for a in str(info.get('activities', '')).split(',') if a.strip() and a.strip() != 'N/A']

    html = f"""
    <div class="conservancy-card" style="border: 1px solid #ddd; border-radius: 8px; padding: 15px; margin: 10px 0; background-color: #f9f9f9;">
        <h3 style="color: #2c3e50; margin-top: 0;">{info['conservancy']}</h3>
        <p><strong>Region:</strong> {info['region']}</p>
        <p><strong>Wildlife:</strong> {', '.join(wildlife)}</p>
        <p><strong>Activities:</strong> {', '.join(activities)}</p>
        <p><strong>Culture:</strong> {info['culture']}</p>
        <p><strong>Best Time to Visit:</strong> {info['best_time']}</p>
    """

    if info.get("maps_url"):
        html += f"""
        <p style="margin: 5px 0;">📍 <a href="{info['maps_url']}" target="_blank" style="color: #1a73e8; text-decoration: none;">
        View on Google Maps</a></p>
        """

    website_url = info.get("website", "N/A")
    if website_url and website_url != "N/A" and str(website_url).strip() not in ["", "nan", "none", "null"]:
        website_url = str(website_url).strip()
        if not website_url.startswith(('http://', 'https://')):
            website_url = 'http://' + website_url
        html += f"""
        <p style="margin: 5px 0;">🌐 <a href="{website_url}" target="_blank" style="color: #1a73e8; text-decoration: none;">
        Visit Official Website</a></p>
        """

    if info.get("page_url"):
        html += f"""
        <p style="margin: 5px 0;">🦁 <a href="{info['page_url']}" target="_top" style="color: #1a73e8; text-decoration: none;">
        Open Conservancy Page (Book & Details)</a></p>
        """

    html += "</div>"
    return html

def format_recommendations_rich(df, header=None):
    if df.empty:
        return "<p>No matching conservancies found.</p>"

    html = f"<h3 style='color: #2c3e50;'>{header}</h3>" if header else ""

    for i, r in df.iterrows():
        wildlife = [w.strip() for w in str(r['species_name']).split(',') if w.strip()]
        activities = [a.strip() for a in str(r['activity_name']).split(',') if a.strip()]

        maps_url = r.get("maps_url")
        page_url = create_conservancy_page_url(r.get("conservancy_id"))
        
        website_html = ""
        website_url = r.get("website_url", "N/A")
        
        print(f"[DEBUG format_recommendations_rich] {r['conservancy']}: website_url = '{website_url}'")
        
        if website_url and website_url != "N/A" and str(website_url).strip() not in ["", "nan", "none", "null"]:
            website_url = str(website_url).strip()
            if not website_url.startswith(('http://', 'https://')):
                website_url = 'http://' + website_url
            website_html = f"""
            <p style="margin: 5px 0;">🌐 <a href="{website_url}" target="_blank" style="color: #1a73e8; text-decoration: none;">
            Visit Official Website</a></p>
            """

        html += f"""
        <div class="conservancy-card" style="border: 1px solid #ddd; border-radius: 8px; padding: 15px; margin: 15px 0; background-color: #f9f9f9;">
            <h4 style="color: #2c3e50; margin-top: 0;">{i+1}. {r['conservancy']}</h4>
            <p><strong>Region:</strong> {r['region']}</p>
            <p><strong>Wildlife:</strong> {', '.join(wildlife)}</p>
            <p><strong>Activities:</strong> {', '.join(activities)}</p>
            <p><strong>Cultural Experiences:</strong> {r['culture']}</p>
            <p><strong>Best Time to Visit:</strong> {r['best_visit_time']}</p>
            <p><strong>Nearby Attractions:</strong> {r['nearby_attractions']}</p>
        """

        if maps_url:
            html += f"""
            <p style="margin: 5px 0;">📍 <a href="{maps_url}" target="_blank" style="color: #1a73e8; text-decoration: none;">
            View on Google Maps</a></p>
            """

        if website_html:
            html += website_html

        if page_url:
            html += f"""
            <p style="margin: 5px 0;">🦁 <a href="{page_url}" target="_top" style="color: #1a73e8; text-decoration: none;">
            Open Conservancy Page (Book & Details)</a></p>
            """

        html += "</div><hr style='border: 1px solid #eee; margin: 20px 0;'>"

    return html

def format_wildlife_list(results):
    """Format wildlife search results in a concise list format"""
    if not results:
        return "No conservancies found with that wildlife."
    
    out = "## Conservancies with This Wildlife\n\n"
    
    for i, r in enumerate(results, 1):
        website_info = ""
        website_url = r.get('website', 'N/A')
        if website_url and website_url != 'N/A' and str(website_url).strip() not in ["", "nan", "none", "null"]:
            website_url = str(website_url).strip()
            if not website_url.startswith(('http://', 'https://')):
                website_url = 'http://' + website_url
            website_info = f" [🌐 <a href='{website_url}' target='_blank'>Website</a>]"
        
        out += f"{i}. **{r['conservancy']}** — {r['region']}{website_info}\n"
    
    return out.strip()
    
def detect_wildlife_question(text):
    txt = text.lower()
    
    rec_triggers = ["recommend", "suggest", "i would like", "i want", "find me", "looking for conservancy", "looking for conservancies"]
    if any(t in txt for t in rec_triggers):
        return None, None
    
    if "where can i see" in txt:
        return txt.replace("where can i see", "").strip(), None
    if m := re.search(r"which conservancies have\s+(.+)", txt):
        return m.group(1).strip(), None
    if m := re.search(r"are there\s+([a-z\s]+?)\s+(?:in|at|on)\s+([a-z\s]+)", txt):
        return m.group(1).strip(), m.group(2).replace(' conservancy', '').strip()
    
    if "?" in txt or txt.startswith(("are", "is", "do", "does", "can", "where")):
        if m := re.search(r"([a-z\s]+)\s+in\s+([a-z\s]+)", txt):
            return m.group(1).strip(), m.group(2).replace(' conservancy', '').strip()
    
    if len(txt.split()) <= 2 and "with" not in txt and "and" not in txt:
        for word in txt.split():
            if word in explode_vals(conservancies_df['species_name']):
                return word, None
    
    return None, None

def detect_best_time_question(text):
    pats = [r"best time to visit\s+([a-z\s]+)", r"when is the best time for\s+([a-z\s]+)", r"best month for\s+([a-z\s]+)", r"when should i visit\s+([a-z\s]+)", r"best time to go to\s+([a-z\s]+)", r"when to visit\s+([a-z\s]+)"]
    for pat in pats:
        if m := re.search(pat, text.lower()):
            return m.group(1).replace(' conservancy', '').strip()
    return None

def detect_conservancy_info_request(text):
    pats = [r"tell me about\s+([a-z\s]+)", r"information about\s+([a-z\s]+)", r"details about\s+([a-z\s]+)", r"what is\s+([a-z\s]+)", r"describe\s+([a-z\s]+)"]
    for pat in pats:
        if m := re.search(pat, text.lower()):
            return m.group(1).strip()
    return text.strip() if fuzzy_find_conservancy(text.strip()) else None

def enhance_with_gemini(text, qtype="recommendation"):
    if not gemini_model or gemini_quota_exceeded:
        return text
    if len(text) > 1500:
        print(f"[GEMINI] Skipping enhancement - text too long ({len(text)} chars)")
        return text
    
    try:
        prompts = {
            "recommendation": f"""CRITICAL: Keep ALL data including website links. Do not remove or modify any HTML links.
Keep all website links and maps URLs exactly as they are.

{text}

Enhanced version with better prose but IDENTICAL data and links:""",
            "info": f"""Rewrite this conservancy info professionally but keep ALL website links exactly as they are:

{text}""",
        }
        resp = gemini_model.start_chat(history=[]).send_message(
            prompts.get(qtype, f"Improve professionally. Keep ALL data and HTML links. NO EMOJIS:\n{text}"),
            generation_config={"temperature": 0.5, "max_output_tokens": 2500}
        )
        
        if len(resp.text) < len(text) * 0.8:  
            print(f"[GEMINI] Response truncated! Using original. (Original: {len(text)}, Gemini: {len(resp.text)})")
            return text
        
        return resp.text
    except Exception as e:
        print(f"[GEMINI] Enhancement error: {e}")
        if "quota" in str(e).lower():
            globals()['gemini_quota_exceeded'] = True
        return text

@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data = request.json or {}
        msg, is_rec = normalize_recommendation_intent((data.get("message") or "").strip())
        user_id = data.get("user_id")
        display = data.get("username") or "Guest"
        
        if not msg:
            return jsonify({"reply": f"Hello {display}! 😊 How can I help you today?", "status": "success"})
        
        if any(q in msg.lower() for q in ["which regions", "what regions", "list regions", "available regions", "regions are there"]):
            return jsonify({"reply": f"**Available regions:** {', '.join([r.title() for r in KEYWORDS['regions']])}", "status": "success"})
        
        if loc := detect_best_time_question(msg):
            if cons := fuzzy_find_conservancy(loc):
                info = get_conservancy_info(cons)
                return jsonify({"reply": f"The best time to visit **{cons}** is typically during **{info.get('best_time', 'N/A')}**.", "status": "success"})
            return jsonify({"reply": f"Sorry, I couldn't find a conservancy named '{loc}'.", "status": "success"})
        
        animal, loc = detect_wildlife_question(msg)
        
        if animal and not loc and not is_rec:
            results = search_conservancies_by_wildlife(animal)
            if results:
                return jsonify({"reply": format_wildlife_list(results), "status": "success"})
            domestic = ['hen', 'chicken', 'cow', 'goat', 'sheep', 'pig', 'donkey', 'horse', 'cat', 'dog']
            reply = f"I couldn't find any conservancies with '{animal}'. " + ("Conservancies focus on wild animals. " if animal.lower() in domestic else "") + f"Try: {', '.join(KEYWORDS['animals'][:10])}..."
            return jsonify({"reply": reply, "status": "success"})
        
        if animal and loc:
            if cons := fuzzy_find_conservancy(loc):
                info = get_conservancy_info(cons)
                wl = (info.get('wildlife') or "").lower()
                if animal.lower() in wl or (animal.endswith('s') and animal[:-1] in wl) or (animal + 's' in wl):
                    return jsonify({"reply": f"Yes — **{cons}** lists {animal}s among its wildlife.", "status": "success"})
                return jsonify({"reply": f"No — **{cons}** does not list {animal}s. Wildlife listed: {info.get('wildlife', 'N/A')}", "status": "success"})
            
            if not is_rec:
                results = search_conservancies_by_wildlife(animal, 5)
                if results:
                    reply = f"Couldn't find '{loc}' but here are conservancies with {animal}s:\n" + "\n".join([f"• **{r['conservancy']}** ({r['region']})" for r in results])
                    return jsonify({"reply": reply, "status": "success"})
                return jsonify({"reply": f"Couldn't find '{loc}' or conservancies with {animal}.", "status": "success"})
        
        if info_req := detect_conservancy_info_request(msg):
            if cons := fuzzy_find_conservancy(info_req):
                info = get_conservancy_info(cons)
                if info:
                    fmt = format_conservancy_rich(info)
                    return jsonify({"reply": fmt, "status": "success"})
            return jsonify({"reply": f"Sorry, couldn't find '{info_req}'. Check spelling or try another.", "status": "success"})
        
        # Extract preferences
        found, prefs, is_q = extract_preferences(msg)
        if is_rec:
            is_q = False
        
        has_prefs = any(v for v in prefs.values() if v)
        
        if prefs.get("cultures") and not conservancies_df["culture"].str.contains(prefs["cultures"], case=False, na=False).any():
            avail = conservancies_df["culture"].dropna().unique()[:10]
            return jsonify({"reply": f"Couldn't find '{prefs['cultures']}' culture. Available: {', '.join(avail)}", "status": "success"})
        
        if has_prefs:
            month = next((m for m in KEYWORDS["months"] if m in msg.lower()), None)
            rec_df = hybrid_recommend(prefs.get("regions"), prefs.get("animals"), prefs.get("cultures"), month, prefs.get("activities"), 5, user_id)
            
            all_found = []
            for k, v in found.items():
                if v:
                    for item in v[:2]:
                        all_found.append(prefs.get(k).split(',')[0].strip() if k == "cultures" and prefs.get(k) else item)
            
            header = f"Found conservancies matching: {', '.join(set(all_found))}" if all_found else "Here are some conservancies you might like:"
            fmt = format_recommendations_rich(rec_df, header)
            
            if gemini_model and not gemini_quota_exceeded:
                enhanced = enhance_with_gemini(fmt, "recommendation")
                if enhanced != fmt:  
                    fmt = enhanced
            
            return jsonify({"reply": fmt, "recommendations": rec_df.to_dict(orient="records"), "status": "success"})
        
        msg_low = msg.lower().strip()
        if len(msg_low.split()) <= 2:
            if not any(r.lower() in msg_low for r in KEYWORDS['regions']):
                reg_ind = ['region', 'area', 'zone', 'province', 'county', 'district']
                if any(i in msg_low for i in reg_ind) or msg_low in ['central', 'north', 'south', 'east', 'west', 'coastal', 'north eastern']:
                    return jsonify({"reply": f"No conservancies for '{msg}' region. Available: {', '.join([r.title() for r in KEYWORDS['regions']])}.", "status": "success"})
            
            if msg_low in ['hen', 'chicken', 'cow', 'goat', 'sheep', 'pig', 'donkey', 'horse', 'cat', 'dog']:
                return jsonify({"reply": f"No conservancies with '{msg}'. Try wild animals: {', '.join(KEYWORDS['animals'][:10])}...", "status": "success"})
        
        fallback_keywords = ["how", "what", "where", "when", "why", "who", "can i", "do you", "is there", "are there", "tell", "show", "give", "provide", "explain", "describe"]
        if any(kw in msg_low for kw in fallback_keywords) or "?" in msg:
            if gemini_model and not gemini_quota_exceeded:
                try:
                    context_conservancies = ', '.join(conservancies_df['conservancy'].head(20).tolist())
                    context_regions = ', '.join(KEYWORDS['regions'])
                    
                    prompt = f"""You are ZuruSmart, a helpful AI assistant for Kenya wildlife conservancies.

User question: "{msg}"

CONTEXT:
- You have data on these conservancies: {context_conservancies}...
- Available regions: {context_regions}
- You can help with: conservancy recommendations, wildlife searches, best visiting times, activities

Answer the question:"""
                    
                    chat = gemini_model.start_chat(history=[])
                    response = chat.send_message(prompt, generation_config={
                        "temperature": 0.7,
                        "max_output_tokens": 800
                    })
                    return jsonify({"reply": response.text, "status": "success"})
                except Exception as e:
                    print(f"Gemini fallback error: {e}")
                    if "quota" in str(e).lower():
                        globals()['gemini_quota_exceeded'] = True
            
            return jsonify({"reply": (
                f"## Sorry, I Don't Have That Information\n\n"
                "**I Can Help You With:**\n\n"
                "• **Finding Conservancies** - 'recommend conservancies in coast with elephants'\n"
                "• **Wildlife Searches** - 'which conservancies have lions?'\n"
                "• **Conservancy Details** - 'tell me about Kalama conservancy'\n"
                "• **Best Visiting Times** - 'best time to visit Kalama'\n"
                "• **Activity-Based Search** - 'conservancies for hiking'\n\n"
                "Try rephrasing your question using one of these formats."
            ), "status": "success"})
        
        # SIMPLIFIED GREETING
        return jsonify({"reply": f"Hello {display}! 😊 How can I help you today?", "status": "success"})
    
    except Exception as e:
        print(f"[ERROR] Chat endpoint error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"reply": "An unexpected error occurred.", "status": "error"}), 500

@app.route("/test-websites", methods=["GET"])
def test_websites():
    """Test endpoint to check website URLs"""
    try:
        test_cons = conservancies_df[['conservancy', 'conservancy_id', 'website_url']].head(10)
        
        result = []
        for _, row in test_cons.iterrows():
            result.append({
                "conservancy": row['conservancy'],
                "conservancy_id": row['conservancy_id'],
                "website_url": row['website_url'],
                "has_website": row['website_url'] not in ["N/A", "nan", None] and str(row['website_url']).strip() != ""
            })
        
        return jsonify({
            "status": "success",
            "data": result,
            "total_with_websites": conservancies_df[conservancies_df['website_url'] != "N/A"].shape[0],
            "total_conservancies": len(conservancies_df)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    print(f"\n🚀 Starting ZuruSmart Flask Application...")
    print(f"📊 Loaded {len(conservancies_df)} conservancies")
    print(f"📍 Regions: {KEYWORDS['regions']}")
    print(f"🦁 Sample animals: {KEYWORDS['animals'][:10]}")
    
    has_real_website = conservancies_df[conservancies_df['website_url'] != "N/A"].shape[0]
    print(f"🌐 Conservancies with actual website URLs: {has_real_website}/{len(conservancies_df)}")
    
    if has_real_website > 0:
        print(f"✅ Successfully loaded {has_real_website} website URLs from CSV!")
        # Show some sample URLs that actually have websites
        sample_with_urls = conservancies_df[conservancies_df['website_url'] != "N/A"][['conservancy', 'website_url']].head(5)
        print(f"\n📝 Sample working URLs:")
        for _, row in sample_with_urls.iterrows():
            print(f"  • {row['conservancy']}: {row['website_url']}")
    else:
        print("\n⚠️ WARNING: No website URLs found! Please ensure:")
        print("1. Your CSV file has a 'website_url' column")
        print("2. The column contains valid URLs (not empty or 'N/A')")
        print("3. Check the /test-websites endpoint to debug")
    
    print(f"\n🌐 Server running on:")
    print(f"   http://localhost:5000")
    print(f"   http://127.0.0.1:5000")
    print(f"\n📡 API Endpoint: http://localhost:5000/api/chat")
    print(f"🔍 Test Websites: http://localhost:5000/test-websites")
    print("\n✅ Ready to accept requests!\n")
    
    app.run(host="0.0.0.0", port=5000, debug=True)