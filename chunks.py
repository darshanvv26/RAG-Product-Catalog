import fitz  # PyMuPDF
import json
import re
from collections import defaultdict

# === Step 1: Load PDF ===
pdf_path = "OUTPUT.pdf"
doc = fitz.open(pdf_path)

# === Step 2: Extract text (preserve structure) ===
text = ""
for page in doc:
    text += page.get_text("text")

# === Step 3: Split by Product Sections ===
product_blocks = re.split(r"\*\*Product:\*\*\s*", text)
product_data = {}

for block in product_blocks[1:]:  # Skip the preamble before first Product
    lines = block.strip().splitlines()
    product_name = lines[0].strip()
    
    # Initialize dict for this product
    current_section = None
    product_info = {}

    # iterate over the rest of the lines
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue

        # Detect new bold section headers like **Overview:**, **Tech Specs:**
        header_match = re.match(r"\*\*(.*?)\:\*\*", line)
        if header_match:
            current_section = header_match.group(1).strip()
            product_info[current_section] = []
        elif current_section:
            # Keep bullets or text as-is to retain markdown-style
            product_info[current_section].append(line)
        else:
            # General text before any section header
            if "_general" not in product_info:
                product_info["_general"] = []
            product_info["_general"].append(line)

    # Store in main dictionary
    product_data[product_name] = product_info

# === Step 4: Save JSON Output ===
with open("product_catalog.json", "w", encoding="utf-8") as f:
    json.dump(product_data, f, indent=4, ensure_ascii=False)

print(f"✅ Extracted {len(product_data)} products into 'product_catalog.json'")

# === Step 5: Categorize Products ===
CATEGORY_KEYWORDS = {
    "phones": ["pixel 7", "pixel 6", "pixel 5", "pixel fold", "pixel 8", r"\bpixel\s*\d+a\b"],
    "tablets": ["pixel tablet"],
    "watches": ["pixel watch", "fitbit sense", "fitbit versa", "fitbit inspire", "fitbit charge", "fitbit luxe"],
    "earbuds": ["pixel buds", "earbuds", "comply premium foam tips"],
    "accessories": ["case", "band", "charger", "power adapter", "mount", "stand", "foam tips", "adapter"],
    "home_audio": ["nest audio", "nest mini", "nest hub", "chromecast", "audio package"],
    "home_security": ["nest cam", "nest doorbell", "nest protect", "nest aware", "nest x yale", "floodlight", "anti-theft mount", "nest connect"],
    "networking": ["google wifi", "nest wifi"],
    "thermostat": ["nest thermostat", "learning thermostat", "temperature sensor", "power connector"],
    "packages_bundles": ["package", "bundle"],
    "services_policies": ["financing", "trade-in", "terms of sale", "terms & conditions"],
    "smart_home_accessories": ["philips hue", "smart plug", "lock", "deadbolt"],
    "wearable_accessories": ["band", "leather band", "stretch band", "woven band", "links band"]
}

def categorize_product(name: str):
    n = name.lower()
    categories = set()
    for cat, patterns in CATEGORY_KEYWORDS.items():
        for p in patterns:
            if re.search(p, n):
                categories.add(cat)
                break
    # Derived rules
    if "watch" in n and "band" in n:
        categories.add("wearable_accessories")
    if "package" in n or "bundle" in n:
        categories.add("packages_bundles")
    return sorted(categories)

# After building product_data
categorized_index = defaultdict(list)
for prod_name, prod_info in product_data.items():
    cats = categorize_product(prod_name)
    product_data[prod_name] = {
        "categories": cats,
        "sections": prod_info,   # original structure retained
        "raw_text": "\n".join(
            line for section_list in prod_info.values() for line in (section_list if isinstance(section_list, list) else [])
        )
    }
    for c in cats:
        categorized_index[c].append(prod_name)

# Save enriched catalog
with open("product_catalog_categorized.json", "w", encoding="utf-8") as f:
    json.dump(product_data, f, indent=2, ensure_ascii=False)

with open("category_index.json", "w", encoding="utf-8") as f:
    json.dump(categorized_index, f, indent=2, ensure_ascii=False)

print("✅ Added categories. Files: product_catalog_categorized.json, category_index.json")
