import base64, json, subprocess

with open("response.json") as f:
    data = json.load(f)

b64 = data["heatmap_data_url"].split(",")[1]
with open("heatmap.png", "wb") as f:
    f.write(base64.b64decode(b64))

print("Saved! Opening heatmap.png...")
subprocess.Popen(["explorer", "heatmap.png"])