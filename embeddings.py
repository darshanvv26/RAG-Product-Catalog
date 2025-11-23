import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
import json
import os

# === Paths ===
DATA_PATH = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\chunks\product_catalog_categorized.json"
OUTPUT_DIR = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\vector_store"

# Create output directory if missing
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Step 1: Load product catalog ===
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# === Step 2: Prepare chunks ===
chunks = []

for product, info in data.items():
    categories = info.get("categories", [])
    for section, texts in info.get("sections", {}).items():
        if texts:
            chunk_text = "\n".join(texts)
            chunks.append({
                "product_name": product,
                "category": categories[0] if categories else "uncategorized",
                "section_name": section,
                "chunk_text": chunk_text
            })

print(f"🧩 Total chunks prepared: {len(chunks)}")

# === Step 3: Generate embeddings ===
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode([c["chunk_text"] for c in chunks], convert_to_numpy=True)

# === Step 4: Save embeddings & metadata ===
for i, emb in enumerate(embeddings):
    chunks[i]["embedding"] = emb.tolist()

# Save metadata separately
with open(os.path.join(OUTPUT_DIR, "product_chunks_metadata.pkl"), "wb") as f:
    pickle.dump(chunks, f)

# === Step 5: Create FAISS index ===
emb_matrix = np.array([c["embedding"] for c in chunks]).astype("float32")
index = faiss.IndexFlatL2(emb_matrix.shape[1])
index.add(emb_matrix)

# Save FAISS index
faiss.write_index(index, os.path.join(OUTPUT_DIR, "product_chunks.index"))

print("✅ Embeddings and FAISS index saved locally!")
print(f"📁 Directory: {OUTPUT_DIR}")
