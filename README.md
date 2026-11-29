```markdown
# Requisitos

1. Python 3.12+ (testado em 3.12 e 3.13)
2. Dependências do projeto: `pip install -r requirements.txt`
3. Ollama: https://ollama.com/download/linux
4. Streamlit: https://docs.streamlit.io/get-started/installation

# Como rodar

Execute todos os comandos a partir da **raiz do repositório**:

1. Inicie o Ollama (no Windows, abra o aplicativo; no Linux/WSL, execute `ollama serve` em um terminal). Em outro terminal, verifique com `ollama ps`; se necessário, baixe o modelo com `ollama pull qwen3.5:2b`.
2. Faça o download dos dados:
   ```bash
   python src/download_data.py

```

3. Gere os embeddings (Sentence Embeddings e Word2Vec):
```bash
python src/embedder.py
python src/embedder_w2v.py

```


4. Execute a interface escolhendo o algoritmo de busca (`sbert_hnsw` é o padrão):
```bash
RAG_ALGORITHM=sbert_hnsw streamlit run src/main.py

```


Opções disponíveis para `RAG_ALGORITHM`: `sbert_hnsw`, `sbert_cosine`, `w2v_cosine`, `w2v_hnsw`.

# Benchmark dos Algoritmos de Busca

Para comparar desempenho, latência (encode vs. busca), memória e escalabilidade ($O(N)$ vs. $O(\log N)$) das 4 combinações de busca semântica:

```bash
python src/benchmark.py

```

Os gráficos comparativos são salvos automaticamente em `results/latency_breakdown.png` e `results/scaling.png`.

# Avaliar o RAG (RAGAS)

O avaliador usa `gpt-4o-mini` como juiz e `text-embedding-3-small` para métricas baseadas em embeddings. As chamadas à API da OpenAI podem gerar custos.

1. Configure a chave da API no terminal:
```bash
export OPENAI_API_KEY="sua-chave-aqui"

```

2. Execute o avaliador a partir da **raiz do projeto**, definindo o algoritmo desejado via `RAG_ALGORITHM`:
```bash
RAG_ALGORITHM=sbert_hnsw python src/evaluator.py
RAG_ALGORITHM=w2v_hnsw python src/evaluator.py

```

Os resultados são salvos separadamente por algoritmo em `data/processed/evaluation_results_<algoritmo>.csv` e `data/processed/eval_dataset_complete_<algoritmo>.csv`.