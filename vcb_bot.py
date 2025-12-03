import os
import sys
import requests
import json
from typing import Any, List, Optional
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

GOOGLE_API_KEY = "AIzaSyBm_dFd7M5vTCGtkHw00bV53122Kga363M" # <--- PASTE YOUR KEY HERE

class DirectGemini(CustomLLM):
    api_key: str
    model_name: str

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=self.model_name)

    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        headers = {'Content-Type': 'application/json'}
        data = {
            "contents": [{
                "parts": [{"text": prompt}]
            }]
        }
        response = requests.post(url, headers=headers, json=data)
        
        if response.status_code != 200:
            raise ValueError(f"Error {response.status_code}: {response.text}")

        try:
            result = response.json()
            if 'candidates' in result and len(result['candidates']) > 0:
                answer_text = result['candidates'][0]['content']['parts'][0]['text']
                return CompletionResponse(text=answer_text)
            else:
                return CompletionResponse(text="Error: Google returned no text.")
        except Exception as e:
            return CompletionResponse(text=f"Error parsing Google response: {e}")

    def stream_complete(self, prompt: str, **kwargs: Any):
        yield self.complete(prompt, **kwargs)

def find_working_model(api_key):
    candidates = [
        "gemini-2.0-flash", 
        "gemini-2.0-flash-lite", 
        "gemini-2.5-flash",
        "gemini-1.5-flash"
    ]
    
    print("2. Connecting to Google (Finding working model)...")
    for model in candidates:
        print(f"   - Testing '{model}'...", end=" ")
        try:
            llm = DirectGemini(api_key=api_key, model_name=model)
            test = llm.complete("Hi") 
            if "Error" in test.text: raise Exception("API Error")
            print("Success! ✅")
            return llm
        except Exception:
            print("Failed ❌")
            continue
            
    print("\nCRITICAL ERROR: Google rejected all model names.")
    sys.exit()

PERSIST_DIR = "./storage"

def initialize_vcb():
    print("1. Setting up Local Reader (CPU)...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.embedding = embed_model
    
    Settings.llm = find_working_model(GOOGLE_API_KEY)

    if not os.path.exists(PERSIST_DIR):
        print("\n--- FIRST RUN: INDEXING ---")
        if not os.path.exists("data"):
            os.makedirs("data")
            print("ERROR: Created 'data' folder. Add PDFs and restart.")
            sys.exit()
            
        documents = SimpleDirectoryReader("data").load_data()
        if not documents:
            print("ERROR: 'data' folder is empty!")
            sys.exit()
            
        print(f"Reading {len(documents)} pages...")
        
        index = VectorStoreIndex.from_documents(
            documents, 
            embed_model=embed_model
        )
        
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print("Saved to './storage'.")
    else:
        print("\n--- LOADING DATABASE ---")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(
            storage_context,
            embed_model=embed_model
        )

    return index.as_query_engine(similarity_top_k=3)

if __name__ == "__main__":
    if "AIza" not in GOOGLE_API_KEY:
        print("CRITICAL: You forgot to paste your API Key in line 16.")
    else:
        try:
            query_engine = initialize_vcb()
            print("\n" + "="*50)
            print(" VCB IS ONLINE")
            print("="*50)
            
            while True:
                user_input = input("\nDescribe symptoms (or 'exit'): ")
                if user_input.lower() in ['exit', 'quit']:
                    break
                
                print("Thinking...")
                prompt = f"You are a Vet. Context: {user_input}"
                response = query_engine.query(prompt)
                print(f"\nDiagnosis:\n{response}\n")
                print("-" * 50)
                
        except Exception as e:
            print(f"\nCRITICAL ERROR: {e}")