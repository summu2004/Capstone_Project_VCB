import streamlit as st
import os
import requests
import json
from typing import Any
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

st.set_page_config(page_title="VCB - Vet Bot", page_icon="🐾")

GOOGLE_API_KEY = "AIzaSyBm_dFd7M5vTCGtkHw00bV53122Kga363M" 

class DirectGemini(CustomLLM):
    api_key: str
    model_name: str

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=self.model_name)

    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        headers = {'Content-Type': 'application/json'}
        data = {"contents": [{"parts": [{"text": prompt}]}]}
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=15)
            if response.status_code != 200:
                return CompletionResponse(text=f"Error {response.status_code}: {response.text}")
            
            result = response.json()
            if 'candidates' in result and len(result['candidates']) > 0:
                return CompletionResponse(text=result['candidates'][0]['content']['parts'][0]['text'])
            return CompletionResponse(text="I couldn't generate a response. Please try again.")
        except Exception as e:
            return CompletionResponse(text=f"Connection Error: {e}")

    def stream_complete(self, prompt: str, **kwargs: Any):
        yield self.complete(prompt, **kwargs)

@st.cache_resource(show_spinner=False)
def load_data():
    with st.spinner("🧠 Loading Veterinary Knowledge Base..."):
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.embedding = embed_model
        
        Settings.llm = DirectGemini(api_key=GOOGLE_API_KEY, model_name="gemini-2.0-flash")

        PERSIST_DIR = "./storage"
        if not os.path.exists(PERSIST_DIR):
            st.error("Storage not found! Please run 'vcb_bot.py' once first to create the index.")
            return None
            
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context, embed_model=embed_model)
        return index.as_query_engine(similarity_top_k=3)

st.title("🐾 Veterinary Chat Bot (VCB)")
st.markdown("I am an AI assistant for veterinarians. Describe the animal's symptoms below.")

with st.sidebar:
    st.header("About VCB")
    st.info("This bot uses RAG (Retrieval Augmented Generation) to answer questions based on veterinary knowledge.")
    st.markdown("---")
    st.caption("Powered by CSE_146")

query_engine = load_data()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Describe the symptoms (e.g., 'My cat is not eating')..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if query_engine:
            with st.spinner("Consulting the virtual doctor..."):
                full_prompt = f"You are a Veterinary Assistant. Diagnose this based on the context: {prompt}"
                response = query_engine.query(full_prompt)
                st.markdown(response.response)
                
                st.session_state.messages.append({"role": "assistant", "content": response.response})
        else:
            st.error("System not initialized.")