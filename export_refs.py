import json
import cloudinary
import cloudinary.api

# Configure Cloudinary with your account credentials
cloudinary.config(
    cloud_name="dphw7jvyg",          # your Cloudinary cloud name
    api_key="456466759189686",       # your API key
    api_secret="pnRl-nnODG0TmBW_Hl49-E-J_5o",  # your API secret
    secure=True
)

# Change this to your Cloudinary folder name
PREFIX = ""   # empty prefix = list everything in the root


all_refs = []
next_cursor = None

while True:
    res = cloudinary.api.resources(
        type="upload",
        resource_type="image",
        prefix=PREFIX,
        max_results=500,
        next_cursor=next_cursor
    )
    for asset in res.get("resources", []):
        all_refs.append({
            "id": asset["public_id"],
            "url": asset["secure_url"],
            "width": asset.get("width"),
            "height": asset.get("height"),
            "tags": asset.get("tags", [])
        })
    next_cursor = res.get("next_cursor")
    if not next_cursor:
        break

with open("references.json", "w", encoding="utf-8") as f:
    json.dump(all_refs, f, indent=2)

print(f"Saved references.json with {len(all_refs)} items")
