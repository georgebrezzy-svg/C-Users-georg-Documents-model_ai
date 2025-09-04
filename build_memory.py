import os, json, time, math, requests
import numpy as np

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY env var before running.")
HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "Content-Type": "application/json"
}

IN_JSON = "references.json"
OUT_JSON = "embeddings.json"
CHECKPOINT_EVERY = 25  # save progress every N refs

def describe_image(url: str) -> str:
    body = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Describe the subject for fashion modeling suitability. "
                    "Max 2 lines. Avoid sensitive attributes; focus on symmetry, bone structure, "
                    "proportions, skin clarity, posture, and editorial/commercial vibe."
                )
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this reference image for scouting memory."},
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }
        ]
    }
    r = requests.post("https://api.openai.com/v1/chat/completions",
                      headers=HEADERS, json=body, timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()

def embed_text(text: str) -> list:
    body = {"model": "text-embedding-3-large", "input": text}
    r = requests.post("https://api.openai.com/v1/embeddings",
                      headers=HEADERS, json=body, timeout=60)
    r.raise_for_status()
    return r.json()["data"][0]["embedding"]

def main():
    refs = json.load(open(IN_JSON, "r", encoding="utf-8"))
    memory = []

    # resume support: if embeddings.json exists, load and skip done items
    done_ids = set()
    if os.path.exists(OUT_JSON):
        try:
            old = json.load(open(OUT_JSON, "r", encoding="utf-8"))
            memory.extend(old)
            done_ids = {m["id"] for m in old}
            print(f"Resuming… already have {len(done_ids)} vectors")
        except Exception:
            pass

    total = len(refs)
    for i, ref in enumerate(refs, start=1):
        if ref["id"] in done_ids:
            continue
        url = ref["url"]
        try:
            desc = describe_image(url)
            vec = embed_text(desc)
            memory.append({
                "id": ref["id"],
                "url": url,
                "desc": desc,
                "embedding": vec
            })
            print(f"[{len(memory)}/{total}] OK: {ref['id']}")
        except Exception as e:
            print(f"[{i}] ERROR {ref['id']}: {e}")
        # be gentle with API
        time.sleep(0.15)

        # checkpoint
        if len(memory) % CHECKPOINT_EVERY == 0:
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(memory, f)
            print(f"Checkpoint saved at {len(memory)} items")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(memory, f)
    print(f"Saved {OUT_JSON} with {len(memory)} vectors")

if __name__ == "__main__":
    main()
