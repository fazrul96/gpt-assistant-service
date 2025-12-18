import time

from app.assistant import Assistant
from app.llm import LocalLLM
from app.memory import ShortTermMemory
from app.store import KnowledgeStore, NoteStore

MODEL_PATH = r"C:\Users\ICAM\AppData\Local\nomic.ai\GPT4All\Meta-Llama-3-8B-Instruct.Q4_0.gguf"

note_store = NoteStore(notes_folder="notes", chroma_dir="chroma_db")
note_store.ingest_notes_once()

store = KnowledgeStore(note_store.collection)
memory = ShortTermMemory(max_items=5)

llm = LocalLLM(MODEL_PATH)
print("[INFO] Preloading LLM...")
llm._load_model()
print("[INFO] Model ready")

assistant = Assistant(llm, store, memory)

print("Mini GPT Assistant ready. Type 'exit'.")

total = 0
count = 0

while True:
    q = input("You: ")
    if q == "exit":
        break

    start = time.perf_counter()
    answer = assistant.handle(q)
    elapsed = time.perf_counter() - start

    total += elapsed
    count += 1

    print("AI:", answer)
    print(f"[STATS] avg response: {total / count:.2f}s\n")

