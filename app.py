import streamlit as st
import os
from query_data import query_rag
from dotenv import load_dotenv

# Load environment variables for model names
load_dotenv()

# --- Page Configuration ---
st.set_page_config(page_title="Board Game RAG", page_icon="🎲")

st.title("🎲 Board Game Expert")
st.markdown(f"Running locally with **{os.getenv('LOCAL_MODEL')}**")

# --- UI Components ---
# This mimics the widgets.Text and widgets.Button from your Colab code
query_input = st.text_input(
    "Ask a rule...", 
    placeholder="e.g., How many points is the longest train in Ticket to Ride?",
    key="user_query"
)

# Success-styled button similar to your Colab success button
if st.button("Ask Llama", type="primary"):
    if query_input:
        with st.spinner(f"Searching rulebooks for: {query_input}..."):
            try:
                # Calls your existing query_rag function from query_data.py
                answer = query_rag(query_input)
                
                st.subheader("ANSWER:")
                st.write(answer)
                
                # Optional: The CLI already prints sources, 
                # but you can extend query_rag to return them for display here.
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a question first.")

# --- Sidebar Info ---
with st.sidebar:
    st.header("System Settings")
    st.info(f"**Model:** {os.getenv('LOCAL_MODEL')}")
    st.info(f"**Embeddings:** {os.getenv('EMBEDDING_MODEL')}")
    st.info(f"**Ollama URL:** {os.getenv('OLLAMA_BASE_URL')}")