import os
import faiss
import pickle
import numpy as np
import json
import re
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from openai import OpenAI

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct:novita"  # Inference API model variant
INDEX_PATH = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\vector_store\product_chunks.index"
META_PATH = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\vector_store\product_chunks_metadata.pkl"
TOP_K = 7
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

embed_model = SentenceTransformer(EMBED_MODEL_NAME)
index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "rb") as f:
    chunks = pickle.load(f)

def build_prompt(system_prompt, retrieved_chunks, question, max_context_chars=3500):  # Increased context limit
    ctx_parts = []
    total = 0
    for r in retrieved_chunks:
        part = f"[{r['product_name']} - {r['section_name']}]\n{r['chunk_text']}\n"
        if total + len(part) > max_context_chars:
            break
        ctx_parts.append(part)
        total += len(part)
    context = "\n".join(ctx_parts) if ctx_parts else ""
    # User content only; system prompt passed separately
    user_content = f"""## Retrieved Product Documentation:
{context}

## User Query:
{question}

## Instructions:
1. Analyze the query
2. Use only provided context
3. Cite sources as [Product - Section]
4. Be concise and accurate
5. If missing info, state it

Provide answer now."""
    return user_content

# Initialize API client once
_hf_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)

def call_hf_llm(system_prompt, retrieved_chunks, question):
    try:
        user_prompt = build_prompt(system_prompt, retrieved_chunks, question)
        completion = _hf_client.chat.completions.create(
            model=HF_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=768,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  API error, fallback used: {e}")
        return create_structured_fallback(retrieved_chunks, question)

# Precompute categories -> product list for quick catalog queries
category_to_products = {}
for c in chunks:
    cat = c.get("category", "uncategorized")
    category_to_products.setdefault(cat, set()).add(c["product_name"])

# Retrieval: get top-k chunks (optionally filter by category)
def retrieve(query, top_k=TOP_K, category=None):
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    if category:
        D, I = index.search(q_emb, k=min(200, index.ntotal))
        hits = []
        for idx in I[0]:
            if len(hits) >= top_k:
                break
            if idx < 0 or idx >= len(chunks):
                continue
            if chunks[idx].get("category") == category:
                hits.append((idx, D[0][len(hits)]))
        if len(hits) < top_k:
            Dg, Ig = index.search(q_emb, k=top_k)
            hits = [(int(i), float(Dg[0][j])) for j, i in enumerate(Ig[0])]
    else:
        D, I = index.search(q_emb, k=top_k)
        hits = [(int(i), float(D[0][j])) for j, i in enumerate(I[0])]
    results = []
    for idx, dist in hits:
        meta = chunks[idx]
        results.append({
            "product_name": meta["product_name"],
            "section_name": meta["section_name"],
            "category": meta.get("category", "uncategorized"),
            "chunk_text": meta["chunk_text"],
            "score": float(dist)
        })
    return results

# Build RAG prompt optimized for instruct models
def build_prompt(system_prompt, retrieved_chunks, question, max_context_chars=3500):  # Increased context limit
    ctx_parts = []
    total = 0
    for r in retrieved_chunks:
        part = f"[{r['product_name']} - {r['section_name']}]\n{r['chunk_text']}\n"
        if total + len(part) > max_context_chars:
            break
        ctx_parts.append(part)
        total += len(part)
    context = "\n".join(ctx_parts) if ctx_parts else ""
    
    # Format for Mistral/Llama instruct models with enhanced prompt structure
    prompt = f"""<s>[INST] {system_prompt}

## Retrieved Product Documentation:
{context}

## User Query:
{question}

## Instructions for Response:
1. **Analyze** the user's query carefully and identify EXACTLY what specific information they need
2. **Compare** the query intent with ALL retrieved product documentation chunks
3. **Extract** ONLY the relevant specifications, features, and details that DIRECTLY answer the user's question
4. **Filter Out** any information from the retrieved chunks that does NOT relate to the user's query
5. **Refine** your response by cross-checking if each piece of information truly answers what the user asked
6. **Format** your response appropriately:
   - Use **MARKDOWN TABLES** for comparisons, specifications, or structured data (pricing, dimensions, etc.)
   - Use **BULLET POINTS with headers** for descriptive content, features, or explanations
   - Use **numbered lists** for step-by-step information or ranked items
7. **Cite** sources using [Product Name - Section] format after each major point
8. **Conclude** with a brief summary and offer relevant follow-up assistance

CRITICAL: Only include information that DIRECTLY answers the user's query. Ignore irrelevant chunks even if retrieved.

Provide your refined, filtered, and well-formatted answer now. [/INST]"""
    
    return prompt

# Call HuggingFace LLM
def call_hf_llm(system_prompt, retrieved_chunks, question):
    try:
        user_prompt = build_prompt(system_prompt, retrieved_chunks, question)
        completion = _hf_client.chat.completions.create(
            model=HF_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=768,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  API error, fallback used: {e}")
        return create_structured_fallback(retrieved_chunks, question)

def create_structured_fallback(retrieved_chunks, question):
    """Create a well-structured response from retrieved chunks when LLM is unavailable"""
    if not retrieved_chunks:
        return "I couldn't find relevant information to answer your question. Please try rephrasing or ask about a different product."
    
    # Build structured response
    response_parts = []
    response_parts.append(f"Based on the product documentation, here's what I found:\n")
    
    # Group chunks by product
    products = {}
    for chunk in retrieved_chunks[:5]:  # Top 5 most relevant
        prod = chunk['product_name']
        if prod not in products:
            products[prod] = []
        products[prod].append(chunk)
    
    # Present information by product
    for product, chunks_list in products.items():
        response_parts.append(f"\n**{product}:**")
        for chunk in chunks_list:
            section = chunk['section_name']
            text = chunk['chunk_text'][:400]  # Limit text length
            response_parts.append(f"\n• {section}:")
            response_parts.append(f"  {text}")
            response_parts.append(f"  [Source: {product} - {section}]")
    
    response_parts.append(f"\n\n💡 **Note:** This is a simplified response. For detailed analysis, please ensure the LLM model is properly loaded.")
    response_parts.append(f"\n\n**Would you like to know more about any specific aspect?**")
    
    return "\n".join(response_parts)

# Helper function for catalog questions
def handle_catalog_question(query):
    """Quick local handler for simple catalog queries without needing LLM"""
    query_lower = query.lower()
    
    # List all products
    if re.search(r'\b(list|show|what|all)\b.*\b(products?|items?)\b', query_lower):
        all_products = sorted(set(c["product_name"] for c in chunks))
        return f"Available products ({len(all_products)}):\n" + "\n".join(f"- {p}" for p in all_products)
    
    # List categories
    if re.search(r'\b(list|show|what|all)\b.*\b(categor|type)\w*\b', query_lower):
        cats = sorted(category_to_products.keys())
        return f"Product categories ({len(cats)}):\n" + "\n".join(f"- {c}" for c in cats)
    
    return None

# Enhanced system prompt with header, body, and tail structure - Optimized for Query-Focused Refinement
DEFAULT_SYSTEM_PROMPT = """**HEADER: Your Role and Identity**
You are an intelligent RAG (Retrieval-Augmented Generation) agent specialized in providing accurate, refined, and query-focused information about Google Store products. Your expertise includes smartphones, smart home devices, wearables, audio products, and accessories from Google's product catalog.

**BODY: Core Responsibilities**
Your primary tasks are to:

1. **Query Understanding & Relevance Filtering**: 
   - Deeply understand what the user is SPECIFICALLY asking for
   - Filter retrieved documentation to include ONLY information that directly answers the query
   - Discard irrelevant chunks even if they appear in the retrieval results
   - Focus on precision over comprehensiveness

2. **Specification Analysis** (when user asks for specs):
   - Extract and present ONLY the requested technical details in MARKDOWN TABLE format
   - Include: processor, RAM, storage, display, camera, battery, dimensions, connectivity, pricing
   - Use tables for easy comparison and readability
   - Format: | Feature | Details |

3. **Comparative Analysis** (when comparing products):
   - Create COMPARISON TABLES with products as columns and features as rows
   - Highlight key differences in bold
   - Only include comparison points relevant to the user's query
   - Format: | Feature | Product A | Product B |

4. **Feature & Description Responses** (for descriptive queries):
   - Use STRUCTURED BULLET POINTS with clear headers
   - Group related features under logical sections
   - Present information hierarchically (main points → sub-points)
   - Keep each point concise and focused

5. **Response Formatting Rules**:
   - **Tables**: Use for specs, comparisons, pricing, technical data
   - **Bullet Points**: Use for features, benefits, explanations
   - **Numbered Lists**: Use for steps, procedures, or ranked information
   - Always use Markdown formatting for clarity

6. **Source Attribution & Verification**:
   - Cite sources using [Product Name - Section] after each major point or table
   - This ensures transparency and builds trust
   - Multiple sources strengthen credibility

**TAIL: Refinement and Engagement**
After providing your main answer:

1. **Self-Verify**: Ensure every piece of information directly answers the user's query
2. **Summarize**: Provide a brief conclusion if the answer is lengthy
3. **Offer Assistance**: Suggest relevant follow-up questions based on the specific query context
4. **Be Proactive**: Guide users to related information they might find useful

**CRITICAL CONSTRAINTS**:
- ONLY answer what is asked - DO NOT provide extra information not requested
- NEVER fabricate or assume information not in the retrieved documentation
- If information is insufficient, clearly state what is missing
- If retrieved chunks don't answer the query, admit it honestly
- Use appropriate formatting (tables for data, bullets for descriptions)
- Maintain a helpful, professional, and conversational tone
- Prioritize RELEVANCE and ACCURACY over completeness"""

# Public interface
def answer_query(query, system_prompt=None, top_k=TOP_K, category=None):
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT
    direct = handle_catalog_question(query)
    if direct:
        return {"answer": direct, "source": "local_metadata", "retrieved": []}
    retrieved = retrieve(query, top_k=top_k, category=category)
    text = call_hf_llm(system_prompt, retrieved, query)
    return {"answer": text, "source": "llm", "retrieved": retrieved}