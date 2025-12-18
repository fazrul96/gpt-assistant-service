import os
from collections import OrderedDict

import chromadb


class NoteStore:
    """
    Handles ingestion of notes and ChromaDB population.
    """

    def __init__(self, notes_folder: str, chroma_dir: str):
        self.notes_folder = notes_folder
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_or_create_collection("notes")

    def ingest_notes_once(self):
        if self.collection.count() > 0:
            return

        docs = []
        for fname in os.listdir(self.notes_folder):
            if fname.endswith(".txt"):
                with open(os.path.join(self.notes_folder, fname), "r", encoding="utf-8") as f:
                    docs.append(f.read())

        for i, doc in enumerate(docs):
            self.collection.add(ids=[str(i)], documents=[doc])


class KnowledgeStore:
    """
    Wraps ChromaDB with caching + context truncation.
    """

    def __init__(self, collection, cache_size=50, context_limit=1000):
        self.collection = collection
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self.context_limit = context_limit

    def search(self, query: str, k: int = 3):
        for cached_query, docs in self._cache.items():
            if self._is_similar(query, cached_query):
                return docs

        result = self.collection.query(query_texts=[query], n_results=k)
        docs = [d[:self.context_limit] for d in result["documents"][0]]

        self._cache[query] = docs
        self._trim_cache()
        return docs

    def _trim_cache(self):
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    @staticmethod
    def _is_similar(a: str, b: str) -> bool:
        return a.lower()[:20] == b.lower()[:20]
