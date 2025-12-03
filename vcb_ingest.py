import os
import sys
import time
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PERSIST_DIR = "./storage"
DATA_DIR = "data"
LOG_FILE = "processed_log.txt"
BATCH_SIZE = 10

def load_processed_files():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            return set(line.strip() for line in f)
    return set()

def mark_batch_as_processed(filenames):
    with open(LOG_FILE, "a") as f:
        for name in filenames:
            f.write(f"{name}\n")

def ingest_books():
    print("--- HIGH-PERFORMANCE INGESTION SYSTEM ---")
    
    print("1. Loading High-Performance Embedding Model...")
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        embed_batch_size=100 
    )
    Settings.embedding = embed_model
    
    if os.path.exists(PERSIST_DIR):
        print(f"2. Found existing database. Loading...")
        try:
            storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
            index = load_index_from_storage(storage_context, embed_model=embed_model)
        except Exception:
            print("CRITICAL ERROR: Database is corrupt.")
            print("Please DELETE the 'storage' folder and run this again.")
            sys.exit()
    else:
        print("2. Creating new database...")
        index = VectorStoreIndex.from_documents([], embed_model=embed_model)
        if not os.path.exists(PERSIST_DIR):
            index.storage_context.persist(persist_dir=PERSIST_DIR)

    if not os.path.exists(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}' folder missing.")
        sys.exit()

    all_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith('.pdf')]
    processed_files = load_processed_files()
    files_to_do = [f for f in all_files if f not in processed_files]
    
    total_remaining = len(files_to_do)
    if total_remaining == 0:
        print("\nAll books are already processed!")
        return

    print(f"\nQueue: {total_remaining} new books.")
    print(f"Batch Size: {BATCH_SIZE} books per save.")
    print("Starting... (CPU Usage should increase now)")

    for i in range(0, total_remaining, BATCH_SIZE):
        batch_files = files_to_do[i : i + BATCH_SIZE]
        batch_paths = [os.path.join(DATA_DIR, f) for f in batch_files]
        
        print(f"\n[Batch {i//BATCH_SIZE + 1}] Reading {len(batch_files)} books: {batch_files}")
        
        try:
            print("   Loading text...", end=" ")
            documents = SimpleDirectoryReader(input_files=batch_paths).load_data()
            print(f"Loaded {len(documents)} pages.")
            
            print("   Embedding & Indexing (High CPU usage)...", end=" ")
            t_start = time.time()
            for doc in documents:
                index.insert(doc)
            print(f"Done in {time.time() - t_start:.1f}s.")
            
            print("   Saving to disk...", end=" ")
            index.storage_context.persist(persist_dir=PERSIST_DIR)
            mark_batch_as_processed(batch_files)
            print("✅ Saved.")
            
        except Exception as e:
            print(f"\n❌ FAILED Batch: {e}")
            print("Skipping this batch to prevent crash loop...")

    print("\n" + "="*50)
    print(" DONE. You can now run the App.")
    print("="*50)

if __name__ == "__main__":
    ingest_books()