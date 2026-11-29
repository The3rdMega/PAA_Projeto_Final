"""
Equivalente ao embedder.py para Sentence Embeddings

Le o mesmochunks.jsonl gerado pelo embedder.py
Grava o resultado em:
    data/processed/word2vec.model  -- > modelo Word2Vec treinado
    data/processed/word2vec_idf.json  -- > IDF por palavra + tipo de ponderação
    data/processed/embeddings_w2v.npy  -- > matriz (N, 384), uma linha por chunk

*** Rode DEPOIS do embedder.py ***
"""

import argparse
import os
import time

import numpy as np

from semantic_algorithms import JsonlTexts, Word2VecAverageRepresentation #, record_offline_timing

CHUNKS_FILE = "data/processed/chunks.jsonl"
W2V_MODEL_FILE = "data/processed/word2vec.model"
W2V_EMBEDDINGS_FILE = "data/processed/embeddings_w2v.npy"


def run_embedder_w2v(weighting="idf", epochs=5, min_count=3, window=5, remove_pc=True):
    os.makedirs(os.path.dirname(W2V_EMBEDDINGS_FILE), exist_ok=True)
    texts = JsonlTexts(CHUNKS_FILE)

    rep = Word2VecAverageRepresentation(
        model_path=W2V_MODEL_FILE, weighting=weighting,
        epochs=epochs, min_count=min_count, window=window, remove_pc=remove_pc,
    )

    print(f"Treinando Word2Vec em {CHUNKS_FILE} (ponderação: {weighting})...")
    start = time.time()
    rep.train(texts)
    print(f"Treino concluído em {rep.train_time:.2f} s | vocabulário: {len(rep.w2v.wv.key_to_index)} palavras")

    print("Gerando vetor médio de cada chunk...")
    t0 = time.time()
    matrix = rep.encode_corpus(texts)  
    rep.save()                          # salva modelo + IDF + componente comum
    np.save(W2V_EMBEDDINGS_FILE, matrix)

    # record_offline_timing("w2v_train", rep.train_time, n_chunks=int(matrix.shape[0]))
    # record_offline_timing("w2v_vectorize", time.time() - t0, n_chunks=int(matrix.shape[0]))

    empty = int((np.linalg.norm(matrix, axis=1) == 0).sum())
    print(f"Matriz {matrix.shape} salva em {W2V_EMBEDDINGS_FILE} "
          f"({time.time() - t0:.2f} s para vetorizar; {empty} chunks sem nenhuma palavra no vocabulário).")
    print(f"Total: {time.time() - start:.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weighting", choices=["idf", "mean"], default="idf")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--no-remove-pc", action="store_true", help="desliga a remoção da componente comum (SIF)")
    a = ap.parse_args()
    run_embedder_w2v(a.weighting, a.epochs, a.min_count, a.window, not a.no_remove_pc)