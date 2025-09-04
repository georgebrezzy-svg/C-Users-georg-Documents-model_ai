import cloudinary, cloudinary.api

cloudinary.config(
    cloud_name="dphw7jvyg",
    api_key="456466759189686",
    api_secret="pnRl-nnODG0TmBW_Hl49-E-J_5o",
    secure=True
)

# List first 10 uploaded images with NO prefix filter
res = cloudinary.api.resources(type="upload", resource_type="image", max_results=10)
print("Count:", len(res.get("resources", [])))
for r in res.get("resources", []):
    print("public_id:", r["public_id"])
