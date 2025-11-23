import os
import streamlit as st
from llm_reasnor import answer_query, category_to_products, TOP_K

st.set_page_config(page_title="RAG Product Catalog", layout="wide")

st.title("🔍 Google Store RAG Assistant")

# Sidebar controls
st.sidebar.header("Query Options")
top_k = st.sidebar.slider("Top K Chunks", min_value=3, max_value=15, value=TOP_K, step=1)
category = st.sidebar.selectbox(
    "Filter by Category (optional)",
    options=["(none)"] + sorted(category_to_products.keys()),
    index=0
)
if category == "(none)":
    category = None

system_prompt_override = st.sidebar.text_area(
    "System Prompt Override (optional)",
    value="",
    height=150,
    placeholder="Leave blank to use default."
)

st.sidebar.markdown("---")
st.sidebar.write("Environment")
st.sidebar.write(f"HF_TOKEN set: {'✅' if os.getenv('HF_TOKEN') else '❌'}")

# Main input
query = st.text_input("Enter your question about Google products", placeholder="e.g. Compare Pixel 7 and Pixel 8 camera features")

submit = st.button("Ask")

if submit and query.strip():
    with st.spinner("Retrieving and generating answer..."):
        result = answer_query(
            query=query.strip(),
            system_prompt=system_prompt_override if system_prompt_override.strip() else None,
            top_k=top_k,
            category=category
        )

    st.subheader("Answer")
    st.write(result["answer"])

    if result["retrieved"]:
        st.subheader(f"Retrieved Chunks ({len(result['retrieved'])})")
        for i, r in enumerate(result["retrieved"], 1):
            with st.expander(f"{i}. {r['product_name']} - {r['section_name']}  (score: {r['score']:.4f})"):
                st.write(r["chunk_text"])
                st.caption(f"Source: {r['product_name']} - {r['section_name']} | Category: {r['category']}")
else:
    st.info("Enter a query and press Ask.")

st.markdown("---")
st.caption("RAG Product Catalog • Streamlit UI")