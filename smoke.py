"""Print example results for each retrieval condition."""
from retrieve import CONDITIONS, Retriever


query = "Kada vyko Žalgirio mūšis?"
for condition in CONDITIONS:
    print(f"\n{condition}: {query}")
    retriever = Retriever(condition)
    hits = retriever.search(query, k=5)
    print("  ", [(hit["title"], round(hit["score"], 4)) for hit in hits])
