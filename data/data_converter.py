import base64

with open("data.txt", "r") as f:
    data = f.read().strip()

# Remove data URI prefix if present
if "," in data and data.startswith("data:"):
    data = data.split(",", 1)[1]

pdf_bytes = base64.b64decode(data)

with open("document.pdf", "wb") as f:
    f.write(pdf_bytes)