"""
Mostra lado a lado o que cada algoritmo recupera para uma pergunta
Serve para ver POR QUE o LLM responde "Não encontrei informações"
Exemplo de uso:
    python diagnose_retrieval.py "O que é algoritmo? Dê um exemplo"
    python diagnose_retrieval.py "O que é recursão?" --algos sbert_hnsw w2v_cosine -k 5
"""
import argparse

from search_engine import RAGSearchEngine
from semantic_algorithms import ALGORITHMS

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--algos", nargs="+", default=["sbert_hnsw", "w2v_cosine", "w2v_hnsw"], choices=ALGORITHMS)
ap.add_argument("-k", type=int, default=3)
ap.add_argument("--chars", type=int, default=250)
a = ap.parse_args()

for name in a.algos:
    engine = RAGSearchEngine(algorithm=name)
    engine.load_data_and_build_index()
    print(f"\n{'=' * 78}\n{engine.algo.label}\n{'=' * 78}")
    for i, r in enumerate(engine.search(a.query, a.k), 1):
        print(f"{i}. [{r['similaridade']}%] {r['fonte']}\n   {r['texto'][:a.chars].replace(chr(10), ' ')}...")