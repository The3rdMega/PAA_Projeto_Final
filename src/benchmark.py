"""
Compara os algoritmos de busca semântica (Word2Vec Average / Sentence Embeddings,
cosseno exato / HNSW) em tempo, qualidade e complexidade

Gera em results/: latency_breakdown.png e scaling.png
"""

import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semantic_algorithms import (
    ALGORITHMS, COMPLEXITY, ExactCosineIndex, HNSWIndex, SentenceEmbeddingRepresentation,
    make_algorithm,
)

EMBEDDINGS_FILE = "data/processed/embeddings.npy"
CHUNKS_FILE = "data/processed/chunks.jsonl"
W2V_MODEL_FILE = "data/processed/word2vec.model"
W2V_EMBEDDINGS_FILE = "data/processed/embeddings_w2v.npy"
OUT_DIR = "results"

N_QUERIES = 100
K = 5
WARMUP = 30     # consultas de aquecimento (não entram na medição)
REPEATS = 3     # passadas de medição


def load_texts(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def make_queries(texts, n, seed=42, length=250):
    """Consulta = trecho do MEIO de um chunk sorteado"""
    rng = np.random.default_rng(seed)
    cand = [i for i, t in enumerate(texts) if len(t) >= 600]
    ids = [int(i) for i in rng.choice(cand, size=min(n, len(cand)), replace=False)]
    queries = []
    for i in ids:
        t = texts[i]
        start = max(0, len(t) // 2 - length // 2)
        sp = t.find(" ", start)
        start = sp + 1 if sp != -1 else start
        queries.append(t[start:start + length].strip())
    return queries, ids


def prewarm_model():
    """Carrega o MiniLM antes de cronometrar, para o 1º algoritmo SBERT não pagar a carga."""
    try:
        rep = SentenceEmbeddingRepresentation()
        rep.fit([])
        rep.encode_query("aquecimento")
    except ImportError:
        pass


def evaluate(algo, queries, truth_ids):
    pc = time.perf_counter
    for i in range(WARMUP):
        algo.search_vector(algo.encode_query(queries[i % len(queries)]), K)

    # passada só de vetorização 
    enc_times, qvecs = [], None
    for _ in range(REPEATS):
        cur = []
        for q in queries:
            t0 = pc()
            cur.append(algo.encode_query(q))
            enc_times.append(pc() - t0)
        qvecs = qvecs or cur

    # Passada só de busca no indice
    srch_times, retrieved = [], []
    for r in range(REPEATS):
        for qv in qvecs:
            t0 = pc()
            idx, _ = algo.search_vector(qv, K)
            srch_times.append(pc() - t0)
            if r == 0:
                retrieved.append([int(i) for i in idx])

    # Qualidade:verifica se o chunk de origem da consulta esta nos k resultados
    hit1 = hitk = mrr = 0.0
    for ret, gt in zip(retrieved, truth_ids):
        hit1 += ret[0] == gt
        if gt in ret:
            hitk += 1
            mrr += 1.0 / (ret.index(gt) + 1)
    n = len(truth_ids)

    # recall@k de aproximação
    recall = 1.0
    if isinstance(algo.index, HNSWIndex):
        exact = ExactCosineIndex()
        exact.build(algo.vectors)
        recall = float(np.mean([len(set(ret) & set(int(i) for i in exact.query(qv, K)[0])) / K
                                for qv, ret in zip(qvecs, retrieved)]))

    return {
        "enc_ms": float(np.median(enc_times) * 1000),
        "search_ms": float(np.median(srch_times) * 1000),
        "hit1": hit1 / n, "hitk": hitk / n, "mrr": mrr / n, "recall": recall,
    }, np.vstack(qvecs)


def scaling(algos, qvecs_by_algo, sizes):
    curves = {}
    for key, algo in algos.items():
        pts = []
        for n in sizes:
            idx = algo.index.fresh()
            idx.build(algo.vectors[:n])
            for qv in qvecs_by_algo[key][:WARMUP]:
                idx.query(qv, K)
            times = []
            for _ in range(REPEATS):
                for qv in qvecs_by_algo[key]:
                    t0 = time.perf_counter()
                    idx.query(qv, K)
                    times.append(time.perf_counter() - t0)
            pts.append((n, float(np.median(times) * 1000)))
        curves[key] = pts
    return curves


def _plot_graph(rows, curves, out_dir=OUT_DIR):
    # Gráfico 1: decomposição da latência
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(rows))
    enc = [r["enc_ms"] for r in rows]
    srch = [r["search_ms"] for r in rows]
    ax.bar(x, enc, label="Vetorização da Query (Encode)")
    ax.bar(x, srch, bottom=enc, label="Busca no Índice")
    for i in range(len(rows)):
        ax.annotate(f"enc {enc[i]:.2f} ms\nbusca {srch[i]:.3f} ms", (x[i], enc[i] + srch[i]),
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"].replace(" + ", "\n+ ") for r in rows], fontsize=8)
    ax.set_ylabel("Tempo mediano por consulta (ms)")
    ax.set_title("Custo Computacional por Consulta (Encode vs. Busca)")
    ax.set_ylim(0, max(e + s for e, s in zip(enc, srch)) * 1.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "latency_breakdown.png"), dpi=150)
    plt.close(fig)

    # Gráfico 2: escalabilidade log-log
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        ns, ts = zip(*curves[r["key"]])
        b, _ = np.polyfit(np.log(ns), np.log(np.maximum(ts, 1e-9)), 1)
        ax.plot(ns, ts, marker="o", label=f"{r['label']} (inclinação b={b:.2f})")
        print(f"  {r['label']:<32} b = {b:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tamanho da Base (N chunks)")
    ax.set_ylabel("Tempo mediano de Busca no Índice (ms)")
    ax.set_title("Escalabilidade Empírica: Linear O(N) vs. Sublinear O(log N)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scaling.png"), dpi=150)
    plt.close(fig)

    print(f"\nGráficos salvos em '{out_dir}/latency_breakdown.png' e '{out_dir}/scaling.png'.")


def run_benchmark():
    os.makedirs(OUT_DIR, exist_ok=True)
    texts = load_texts(CHUNKS_FILE)
    embeddings = np.load(EMBEDDINGS_FILE).astype(np.float32)
    n_total = len(texts)
    queries, truth = make_queries(texts, N_QUERIES)
    print(f"Benchmark: {n_total} chunks, {len(queries)} consultas, k={K}\n")

    prewarm_model()
    algos, qvecs_by_algo, rows = {}, {}, []
    for key in ALGORITHMS:
        try:
            algo = make_algorithm(key, embeddings=embeddings, w2v_path=W2V_MODEL_FILE)
            if key.startswith("sbert"):
                vecs = embeddings
            elif os.path.exists(W2V_EMBEDDINGS_FILE):
                vecs = np.load(W2V_EMBEDDINGS_FILE).astype(np.float32)
            else:
                print(f"[{key}] AVISO: embeddings_w2v.npy ausente; rode embedder_w2v.py.")
                vecs = None
            b = algo.build(texts, vectors=vecs)
        except ImportError as e:
            print(f"[{key}] Pulado (dependência ausente): {e}")
            continue

        res, qvecs = evaluate(algo, queries, truth)
        res.update(key=key, label=algo.label,
                   repr_s=b["representation_fit_s"] + b["corpus_encoding_s"],
                   index_s=b["index_build_s"], mem_mb=algo.index.memory_bytes() / 1e6)
        algos[key], qvecs_by_algo[key] = algo, qvecs
        rows.append(res)

    if not rows:
        raise SystemExit("Nenhum algoritmo pôde ser executado.")

    print(f"{'Algoritmo':<32} | {'Repr(s)':>7} | {'Índice(s)':>9} | {'RAM(MB)*':>8} | {'Enc(ms)':>8} | "
          f"{'Busca(ms)':>9} | {'Hit@1':>5} | {'Hit@' + str(K):>5} | {'MRR':>5} | {'Recall':>6}")
    print("-" * 122)
    for r in rows:
        print(f"{r['label']:<32} | {r['repr_s']:>7.2f} | {r['index_s']:>9.2f} | {r['mem_mb']:>8.1f} | "
              f"{r['enc_ms']:>8.3f} | {r['search_ms']:>9.4f} | {r['hit1']:>5.2f} | {r['hitk']:>5.2f} | "
              f"{r['mrr']:>5.2f} | {r['recall']:>6.3f}")
    print("* memória do índice = estimativa analítica; latências = mediana\n")

    print("Complexidade teórica (N=trechos, d=dimensão, L=tokens do texto, M/ef=parâmetros do HNSW):")
    for r in rows:
        c = COMPLEXITY[r["key"]]
        print(f"  {r['label']:<32} consulta: {c['consulta']:<40} memória: {c['memoria']}")

    sizes = sorted({max(K, n_total // 10), n_total // 4, n_total // 2, n_total})
    sizes = [s for s in sizes if K <= s <= n_total]
    print(f"\nMedindo escalabilidade para N = {sizes}...")
    curves = scaling(algos, qvecs_by_algo, sizes)

    _plot_graph(rows, curves, OUT_DIR)


if __name__ == "__main__":
    run_benchmark()