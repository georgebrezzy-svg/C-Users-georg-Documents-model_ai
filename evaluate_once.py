import os, json, requests, numpy as np
import re

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY env var before running.")
HEADERS = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

# === HIGH-FASHION RUNWAY RANGES (in cm) ===
FEMALE_RANGES = {
    "height_cm": (175, 180),
    "bust":  (78, 84),
    "waist": (58, 63),
    "hips":  (85, 90),
}

MALE_RANGES = {
    "height_cm": (183, 190),
    "chest": (90, 100),
    "waist": (73, 82),
    "hips":  (88, 96),
}
# ==========================================

# --- Measurement parsing helpers ---
def _to_cm(values, unit="cm"):
    nums = [float(v) for v in values]
    if unit.lower() in ["in", "inch", "inches"]:
        return [round(v * 2.54, 1) for v in nums]
    return nums

def parse_measurements(meas_str):
    """
    Accepts: "84-60-89", "84/60/89", "84 60 89", "32-24-35 in"
    Returns cm dict: {"bust_or_chest": x, "waist": y, "hips": z}
    """
    if not meas_str or not isinstance(meas_str, str):
        return None
    s = meas_str.strip().lower()
    unit = "cm"
    if " in" in s or s.endswith("in"):
        unit = "in"
    s_clean = re.sub(r"[^0-9\-/ ,.]", " ", s)
    parts = re.split(r"[-/ ,]+", s_clean)
    parts = [p for p in parts if p]
    if len(parts) < 3:
        return None
    vals = parts[:3]
    try:
        nums_cm = _to_cm(vals, unit=unit)
        return {"bust_or_chest": nums_cm[0], "waist": nums_cm[1], "hips": nums_cm[2]}
    except Exception:
        return None

def within(value, lo, hi):
    return value is not None and lo <= value <= hi

# --- Load memory ---
MEM = json.load(open("embeddings.json","r",encoding="utf-8"))
MEM_MAT = np.array([m["embedding"] for m in MEM], dtype=np.float32)
MEM_MAT = MEM_MAT / (np.linalg.norm(MEM_MAT, axis=1, keepdims=True) + 1e-12)

# --- AI helper functions ---
def describe(url: str) -> str:
    body = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "messages": [
            {"role":"system","content":"Describe the subject for fashion modeling suitability. Max 2 lines. Avoid sensitive attributes; focus on symmetry, bone structure, proportions, skin clarity, editorial/commercial vibe."},
            {"role":"user","content":[
                {"type":"text","text":"Describe this applicant image."},
                {"type":"image_url","image_url":{"url":url}}
            ]}
        ]
    }
    r = requests.post("https://api.openai.com/v1/chat/completions", headers=HEADERS, json=body, timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()

def embed(txt: str) -> np.ndarray:
    body = {"model":"text-embedding-3-large","input":txt}
    r = requests.post("https://api.openai.com/v1/embeddings", headers=HEADERS, json=body, timeout=60)
    r.raise_for_status()
    v = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)

def score_applicant(applicant_urls):
    sims = []
    for u in applicant_urls:
        d = describe(u)
        v = embed(d)
        s = MEM_MAT @ v  # cosine similarity
        sims.append(float(np.max(s)))
        print(f"\nPhoto: {u}\nBest similarity: {max(s):.3f}")
    best = max(sims) if sims else 0.0
    return best

# --- Decision logic ---
def decide(gender, height_cm, age, best_sim, measurements_str=None):
    # Age rule
    if age is not None and (age < 16 or age > 23):
        return "REJECTED (age)"

    # Height rule
    if gender == "Male":
        lo, hi = MALE_RANGES["height_cm"]
        if (height_cm is not None) and not (lo <= height_cm <= hi):
            return "REJECTED (male height)"
    elif gender == "Female":
        lo, hi = FEMALE_RANGES["height_cm"]
        if (height_cm is not None) and not (lo <= height_cm <= hi):
            return "REJECTED (female height)"

    # Measurements
    m = parse_measurements(measurements_str) if measurements_str else None
    if m:
        if gender == "Male":
            chest_ok = within(m["bust_or_chest"], *MALE_RANGES["chest"])
            waist_ok = within(m["waist"], *MALE_RANGES["waist"])
            hips_ok  = within(m["hips"],  *MALE_RANGES["hips"])
            if not (chest_ok and waist_ok and hips_ok):
                return "REJECTED (male measurements)"
        elif gender == "Female":
            bust_ok  = within(m["bust_or_chest"], *FEMALE_RANGES["bust"])
            waist_ok = within(m["waist"], *FEMALE_RANGES["waist"])
            hips_ok  = within(m["hips"],  *FEMALE_RANGES["hips"])
            if not (bust_ok and waist_ok and hips_ok):
                return "REJECTED (female measurements)"

    # Similarity thresholds
    if best_sim >= 0.78: return "SELECTED"
    if best_sim >= 0.60: return "NEEDS_REVIEW"
    return "REJECTED"

# --- Example run ---
if __name__ == "__main__":
    applicant_photos = [
        "https://res.cloudinary.com/dphw7jvyg/image/upload/v1756935005/IMG_4606_gch73z.jpg",
        "https://res.cloudinary.com/dphw7jvyg/image/upload/v1756935011/IMG_5086_uuphll.jpg"
    ]
    gender, height_cm, age = "Female", 177, 18

    # Example measurement string
    measurements_str = "82-60-88"  # cm format

    best = score_applicant(applicant_photos)
    decision = decide(gender, height_cm, age, best, measurements_str=measurements_str)
    print("\nFinal decision:", decision, "| similarity:", round(best, 3))
