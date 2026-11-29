# Requesitos
1. Python 3.13.x (necessário para instalar o gensim)
2. Ollama: https://ollama.com/download/linux
3. Streamlit: https://docs.streamlit.io/get-started/installation


# Como rodar
1. Inicie o Ollama (no Windows, abra o aplicativo ou execute `ollama serve` em um terminal). Em outro terminal, verifique com `ollama ps`; se necessário, baixe o modelo com `ollama pull qwen3.5:2b`.
2. Faça o download dos dados: `python src/download_data.py`
3. Gere os embeddings: `python src/embedder.py` e `python src/embedder_w2v.py`
4. Execute `[RAG_ALGORITHM=sbert_hnsw | sbert_cosine | w2v_cosine | w2v_hnsw] streamlit run src/main.py`

# Avaliar o RAG
O avaliador usa `gpt-4o-mini` como juiz e `text-embedding-3-small` para métricas que precisam de embeddings. Configure `OPENAI_API_KEY`, entre na pasta `src` e execute `python evaluator.py`. As chamadas à API da OpenAI podem gerar custos; os resultados são salvos em `data/processed/ragas_results.csv`.