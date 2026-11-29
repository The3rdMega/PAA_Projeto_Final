import json
import os
import time

import numpy as np

from semantic_algorithms import ALGORITHMS, make_algorithm

# Caminhos dos arquivos processados
EMBEDDINGS_FILE = "data/processed/embeddings.npy"
CHUNKS_FILE = "data/processed/chunks.jsonl"
W2V_MODEL_FILE = "data/processed/word2vec.model"
W2V_EMBEDDINGS_FILE = "data/processed/embeddings_w2v.npy"  # gerado por embedder_w2v.py


class RAGSearchEngine:
    """
    Motor de busca semântica com algoritmo selecionável:
        'sbert_hnsw'   (padrão)  Sentence Embeddings + HNSW
        'sbert_cosine'           Sentence Embeddings + cosseno exato
        'w2v_cosine'             Word2Vec Average    + cosseno exato
        'w2v_hnsw'               Word2Vec Average    + HNSW
    Para comparar desempenho/complexidade de todos, rode: python benchmark.py
    """

    def __init__(self, algorithm="sbert_hnsw"):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Algoritmo inválido: {algorithm}. Opções: {ALGORITHMS}")
        self.algorithm_name = algorithm
        self.algo = None
        self.chunks_data = []

    def load_data_and_build_index(self):
        print(f"\nCarregando matriz vetorial de {EMBEDDINGS_FILE}...")
        start_time = time.time()

        embeddings = np.load(EMBEDDINGS_FILE)

        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.chunks_data.append({
                    "texto": data["text"],
                    "fonte": data.get("source", "Documento desconhecido"),
                })

        print(f"Dados carregados. Construindo '{self.algorithm_name}' "
              f"para {embeddings.shape[0]} vetores...")

        self.algo = make_algorithm(
            self.algorithm_name, embeddings=embeddings, w2v_path=W2V_MODEL_FILE
        )
        texts = [c["texto"] for c in self.chunks_data]
        # Cada representação usa a sua matriz offline: embeddings.npy (embedder.py)
        # ou embeddings_w2v.npy (embedder_w2v.py)
        if self.algorithm_name.startswith("sbert"):
            vectors = embeddings
        elif os.path.exists(W2V_EMBEDDINGS_FILE):
            vectors = np.load(W2V_EMBEDDINGS_FILE)
            if vectors.shape[0] != len(texts):
                raise RuntimeError(
                    f"{W2V_EMBEDDINGS_FILE} tem {vectors.shape[0]} linhas mas há {len(texts)} chunks. "
                    "Rode embedder_w2v.py de novo.")
        else:
            print("AVISO: embeddings_w2v.npy não encontrado; vetorizando agora. "
                  "Rode embedder_w2v.py para gerar o arquivo offline.")
            vectors = None
        timings = self.algo.build(texts, vectors=vectors)

        elapsed = time.time() - start_time
        print(f"{self.algo.label} pronto em {elapsed:.2f} segundos "
              f"(índice: {timings['index_build_s']:.2f} s).")

    def search(self, query, k=3):
        """Transforma a pergunta em vetor e busca os 'k' trechos mais próximos."""
        print(f"\nBuscando por: '{query}' [{self.algo.label}]")
        start_time = time.time()

        labels, sims = self.algo.search(query, k)

        elapsed = time.time() - start_time
        print(f"Busca concluída em {elapsed:.4f} segundos.")

        results = []
        for idx, similarity in zip(labels, sims):
            results.append({
                "texto": self.chunks_data[int(idx)]["texto"],
                "fonte": self.chunks_data[int(idx)]["fonte"],
                "similaridade": round(float(similarity) * 100, 2),
            })
        return results