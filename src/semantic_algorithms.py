"""
Algoritmos de busca semântica

A busca é realizada através da composição de duas decisões independentes:
    1. REPRESENTAÇÃO (texto -> vetor)               
        Word2Vec Average (gensim)               
        Sentence Embeddings (MiniLM)            
    2. ÍNDICE (vetor -> vizinhos)
        Cosseno exato (força bruta, O(N·d))
        HNSW (aproximado, ~O(log N))

Combinações disponíveis:
    w2v_cosine   Word2Vec Average  + cosseno exato
    sbert_cosine Sentence Embedd.  + cosseno exato
    sbert_hnsw   Sentence Embedd.  + HNSW  (DEFAULT)
    w2v_hnsw     Word2Vec Average  + HNSW            
"""

import json
import math
import os
import re
import time
from collections import Counter

import numpy as np

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIMENSIONALITY = 384

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def l2_normalize(mat, eps=1e-12):
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, eps)


# Representações: texto -> vetor
class SentenceEmbeddingRepresentation:
    """Sentence Embeddings (Transformer MiniLM multilíngue, 384 dimensões)."""

    _model_cache = {}

    def __init__(self, model_name=MODEL_NAME, precomputed=None, batch_size=64):
        self.model_name = model_name
        self.precomputed = precomputed  # embeddings.npy gerado pelo embedder.py
        self.batch_size = batch_size
        self.dim = DIMENSIONALITY

    @property
    def model(self):
        if self.model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer
            self._model_cache[self.model_name] = SentenceTransformer(self.model_name)
        return self._model_cache[self.model_name]

    def fit(self, texts):
        _ = self.model  # carrega o modelo agora (falha cedo se faltar a lib)

    def encode_corpus(self, texts):
        if self.precomputed is not None:
            return self.precomputed
        return self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True)

    def encode_query(self, text):
        return self.model.encode([text], convert_to_numpy=True)[0]


class JsonlTexts:
    """Iterável RE-INICIÁVEL sobre o campo "text" do chunks.jsonl (não carrega tudo na RAM)"""

    def __init__(self, path):
        self.path = path

    def __iter__(self):
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


class _TokenizedCorpus:
    def __init__(self, texts):
        self.texts = texts

    def __iter__(self):
        for t in self.texts:
            yield tokenize(t)


class Word2VecAverageRepresentation:
    """
    Word2Vec Average: treina Word2Vec (skip-gram) no próprio corpus e representa
    cada trecho como a MÉDIA dos vetores das suas palavras

    weighting="idf" (padrão): média PONDERADA por IDF. Sem isso, palavras muito
    frequentes dominam o vetor e a busca falha
    weighting="mean": média simples (Word2Vec Average "puro")

    Artefatos offline (gerados por embedder_w2v.py):
        word2vec.model, idf.json (idf + tipo de ponderação) e embeddings_w2v.npy
    """

    def __init__(self, vector_size=DIMENSIONALITY, window=5, min_count=3,
                 epochs=5, workers=None, model_path=None, idf_path=None,
                 weighting="idf", remove_pc=True, seed=42):
        self.vector_size = vector_size
        self.dim = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.model_path = model_path
        self.idf_path = idf_path or (os.path.splitext(model_path)[0] + "_idf.json" if model_path else None)
        self.weighting = weighting
        self.remove_pc = remove_pc   # SIF: remove a componente comum a todos os documentos
        self.pc = None
        self.seed = seed
        self.w2v = None
        self.idf = {}
        self.train_time = 0.0


    def artifacts_exist(self):
        return bool(self.model_path and self.idf_path
                    and os.path.exists(self.model_path) and os.path.exists(self.idf_path))

    def load(self):
        from gensim.models import Word2Vec

        self.w2v = Word2Vec.load(self.model_path)
        with open(self.idf_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.idf = meta["idf"]
        self.weighting = meta["weighting"]  # a consulta DEVE usar a mesma ponderação do corpus
        pc = meta.get("pc")
        self.pc = np.asarray(pc, dtype=np.float32) if pc else None
        self.remove_pc = self.pc is not None
        self.vector_size = self.dim = self.w2v.wv.vector_size

    def save(self):
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        self.w2v.save(self.model_path)
        with open(self.idf_path, "w", encoding="utf-8") as f:
            json.dump({"weighting": self.weighting, "idf": self.idf,
                       "pc": self.pc.tolist() if self.pc is not None else None},
                      f, ensure_ascii=False)

    #treino 
    def train(self, texts):
        """`texts`: iterável re-iniciável (lista ou JsonlTexts); lido em streaming."""
        from gensim.models import Word2Vec

        start = time.perf_counter()
        corpus = _TokenizedCorpus(texts)

        df, n_docs = Counter(), 0           # 1 passada: frequência de documentos (IDF)
        for tokens in corpus:
            n_docs += 1
            df.update(set(tokens))

        self.w2v = Word2Vec(                # demais passadas: treino skip-gram
            sentences=corpus, vector_size=self.vector_size, window=self.window,
            min_count=self.min_count, sg=1, epochs=self.epochs,
            workers=self.workers, seed=self.seed,
        )
        self.idf = {w: math.log((1 + n_docs) / (1 + df[w])) + 1.0
                    for w in self.w2v.wv.key_to_index}
        self.train_time = time.perf_counter() - start

    def fit(self, texts):
        """Usa os artefatos offline se existirem; senão treina agora (e salva)."""
        if self.artifacts_exist():
            self.load()
            return
        print("  [Word2Vec] artefatos offline não encontrados; treinando agora "
              "(prefira rodar embedder_w2v.py antes).")
        self.train(texts)
        if self.remove_pc:
            self.encode_corpus(texts)  # justa a componente principal antes de salvar
        if self.model_path:
            self.save()

    # vetorização
    def _fit_pc(self, raw, max_rows=20000):
        """1ª componente principal (sem centralizar, como no SIF) dos vetores médios."""
        sample = raw if len(raw) <= max_rows else raw[np.random.default_rng(self.seed).choice(len(raw), max_rows, replace=False)]
        _, _, vt = np.linalg.svd(sample, full_matrices=False)
        self.pc = vt[0].astype(np.float32)

    def _remove_component(self, mat):
        if self.pc is None:
            return mat
        return mat - np.outer(mat @ self.pc, self.pc)

    def _average(self, tokens):
        kv = self.w2v.wv
        vecs, weights = [], []
        for t in tokens:
            if t in kv.key_to_index:
                vecs.append(kv[t])
                weights.append(self.idf.get(t, 1.0) if self.weighting == "idf" else 1.0)
        if not vecs:
            return np.zeros(self.vector_size, dtype=np.float32)
        return np.average(np.asarray(vecs), axis=0, weights=weights).astype(np.float32)

    def encode_corpus(self, texts):
        raw = np.vstack([self._average(tokenize(t)) for t in texts])
        if self.remove_pc and self.pc is None:
            self._fit_pc(raw)
        return self._remove_component(raw)

    def encode_query(self, text):
        return self._remove_component(self._average(tokenize(text))[None, :])[0]



# Indices: vetor -> vizinhos
class ExactCosineIndex:
    """Cosseno exato por força bruta: um produto matriz-vetor, O(N·d) por consulta."""

    name = "Cosseno exato"

    def build(self, vectors):
        self.matrix = l2_normalize(vectors)  # com vetores unitários, cosseno = produto interno

    def fresh(self):
        return ExactCosineIndex()

    def query(self, qvec, k):
        k = min(k, self.matrix.shape[0])
        scores = self.matrix @ l2_normalize(qvec)
        # argpartition: seleção dos k maiores em O(N), depois ordena só os k (O(k log k))
        part = np.argpartition(-scores, k - 1)[:k]
        order = part[np.argsort(-scores[part])]
        return order, scores[order]

    def memory_bytes(self):
        return int(self.matrix.nbytes)


class HNSWIndex:
    """HNSW (hnswlib): grafo hierárquico navegável, busca aproximada ~O(log N)."""

    name = "HNSW"

    def __init__(self, M=16, ef_construction=200, ef_search=50):
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.index = None
        self.n = 0
        self.dim = 0

    def build(self, vectors):
        import hnswlib

        vectors = np.asarray(vectors, dtype=np.float32)
        self.n, self.dim = vectors.shape
        self.index = hnswlib.Index(space="cosine", dim=self.dim)
        self.index.init_index(max_elements=self.n, ef_construction=self.ef_construction, M=self.M)
        self.index.add_items(vectors, np.arange(self.n))
        self.index.set_ef(self.ef_search)

    def fresh(self):
        return HNSWIndex(self.M, self.ef_construction, self.ef_search)

    def query(self, qvec, k):
        k = min(k, self.n)
        self.index.set_ef(max(self.ef_search, k))
        labels, dists = self.index.knn_query(np.asarray(qvec, dtype=np.float32).reshape(1, -1), k=k)
        return labels[0], 1.0 - dists[0]

    def memory_bytes(self):
        # Estimativa do layout do hnswlib: vetor float32 + 2M links na camada 0
        # + contador de links + label (8 B); camadas superiores são desprezíveis.
        per_node = self.dim * 4 + 2 * self.M * 4 + 4 + 8
        return int(self.n * per_node)



# Algoritmo de busca = representação + índice
class SemanticSearchAlgorithm:
    def __init__(self, key, label, representation, index, complexity):
        self.key = key
        self.label = label
        self.representation = representation
        self.index = index
        self.complexity = complexity
        self.vectors = None

    def build(self, texts, vectors=None):
        """Constrói o algoritmo. Retorna os tempos de cada etapa (segundos)."""
        t0 = time.perf_counter()
        self.representation.fit(texts)
        t1 = time.perf_counter()
        self.vectors = vectors if vectors is not None else self.representation.encode_corpus(texts)
        t2 = time.perf_counter()
        self.index.build(self.vectors)
        t3 = time.perf_counter()
        return {
            "representation_fit_s": t1 - t0,
            "corpus_encoding_s": t2 - t1,
            "index_build_s": t3 - t2,
            "total_build_s": t3 - t0,
        }

    def encode_query(self, query):
        return self.representation.encode_query(query)

    def search_vector(self, qvec, k=3):
        return self.index.query(qvec, k)

    def search(self, query, k=3):
        return self.search_vector(self.encode_query(query), k)


# Complexidades teóricas. N = num de trechos, d = dimensão, L = tamanho (tokens) do
# texto, V = vocabulário, E = épocas, T = tokens do corpus, w = janela, neg = amostras negativas,
# M = conexões por nó do HNSW, ef = tamanho da fila de busca.
COMPLEXITY = {
    "w2v_cosine": {
        "treino": "O(E·T·w·neg·d)",
        "vetor_doc": "O(L·d) por trecho",
        "consulta": "O(L·d + N·d)",
        "memoria": "O(N·d + V·d)",
    },
    "sbert_cosine": {
        "treino": "pré-treinado (inferência por trecho: O(L²·d + L·d²) x camadas)",
        "vetor_doc": "O(L²·d + L·d²) x camadas, por trecho",
        "consulta": "O(custo do encoder + N·d)",
        "memoria": "O(N·d)",
    },
    "sbert_hnsw": {
        "treino": "pré-treinado (inferência por trecho: O(L²·d + L·d²) x camadas)",
        "vetor_doc": "O(L²·d + L·d²) x camadas, por trecho; índice: O(N·log N·M·ef_c·d)",
        "consulta": "O(custo do encoder + ef·M·log N·d)",
        "memoria": "O(N·(d + M))",
    },
    "w2v_hnsw": {
        "treino": "O(E·T·w·neg·d)",
        "vetor_doc": "O(L·d) por trecho; índice: O(N·log N·M·ef_c·d)",
        "consulta": "O(L·d + ef·M·log N·d)",
        "memoria": "O(N·(d + M) + V·d)",
    },
}

LABELS = {
    "w2v_cosine": "Word2Vec Average + Cosseno",
    "sbert_cosine": "Sentence Embeddings + Cosseno",
    "sbert_hnsw": "Sentence Embeddings + HNSW",
    "w2v_hnsw": "Word2Vec Average + HNSW",
}

ALGORITHMS = list(LABELS)


def make_algorithm(key, embeddings=None, w2v_path=None, w2v_weighting="idf", hnsw_M=16,
                   hnsw_ef_construction=200, hnsw_ef_search=50):
    """
    Constroi o algoritmo de busca (representação + indices) 
    `embeddings` = matriz do embedder.py
    """
    if key not in LABELS:
        raise ValueError(f"Algoritmo desconhecido: {key}. Opções: {ALGORITHMS}")

    if key.startswith("sbert"):
        rep = SentenceEmbeddingRepresentation(precomputed=embeddings)
    else:
        rep = Word2VecAverageRepresentation(model_path=w2v_path, weighting=w2v_weighting)

    if key.endswith("hnsw"):
        idx = HNSWIndex(M=hnsw_M, ef_construction=hnsw_ef_construction, ef_search=hnsw_ef_search)
    else:
        idx = ExactCosineIndex()

    return SemanticSearchAlgorithm(key, LABELS[key], rep, idx, COMPLEXITY[key])

