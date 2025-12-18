import time
from collections import OrderedDict

from app.prompts import BASE_PROMPT


class Assistant:
    def __init__(self, llm, store, memory, cache_size=100, max_context_docs=5, max_memory_chars=1000):
        self.llm = llm
        self.store = store
        self.memory = memory
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.max_context_docs = max_context_docs
        self.max_memory_chars = max_memory_chars

    def _add_cache(self, key: str, value: str):
        """Add item to cache, evict oldest if size exceeded"""
        self.cache[key] = value
        self.cache.move_to_end(key)
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def handle(self, query: str) -> str:
        start = time.perf_counter()
        try:
            # 1️⃣ Return cached response immediately
            if query in self.cache:
                return self.cache[query]

            # 2️⃣ Handle special commands
            if query.startswith("remember:"):
                text = query[len("remember:"):].strip()
                self.store.remember(text)
                self.memory.add(f"Q: {query}\nA: Saved to long-term memory.")
                return "Saved to long-term memory."

            # 3️⃣ Fetch top-K relevant context from the knowledge store
            context_docs = self.store.search(query) or []
            context = "\n".join(context_docs[-self.max_context_docs:]) if context_docs else "No relevant context."

            # 4️⃣ Take only last N characters of short-term memory
            memory_text = self.memory.render()
            if len(memory_text) > self.max_memory_chars:
                memory_text = memory_text[-self.max_memory_chars:]

            # 5️⃣ Build prompt
            prompt = BASE_PROMPT.format(
                context=context,
                memory=memory_text,
                question=query
            )

            # 6️⃣ Generate response (non-blocking placeholder if model supports streaming)
            response = self.llm.generate(prompt)

            # 7️⃣ Update memory and cache
            self.memory.add(f"Q: {query}\nA: {response}")
            self._add_cache(query, response)

            return response

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            return f"[ERROR] {type(e).__name__}: {e}"

        finally:
            elapsed = time.perf_counter() - start
            print(f"[DEBUG] handled in {elapsed:.2f}s")
