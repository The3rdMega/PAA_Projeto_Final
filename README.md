# Requesitos
1. Ollama: https://ollama.com/download/linux
2. Streamlit: https://docs.streamlit.io/get-started/installation


# Como rodar
1. Inicie o Ollama (no Windows, abra o aplicativo ou execute `ollama serve` em um terminal). Em outro terminal, verifique com `ollama ps`; se necessário, baixe o modelo com `ollama pull qwen3.5:2b`.
2. Execute `streamlit run src/search_engine_front.py`

# Avaliar o RAG
O avaliador usa `gpt-4o-mini` como juiz e `text-embedding-3-small` para métricas que precisam de embeddings. Configure `OPENAI_API_KEY`, entre na pasta `src` e execute `python evaluator.py`. As chamadas à API da OpenAI podem gerar custos; os resultados são salvos em `data/processed/ragas_results.csv`.