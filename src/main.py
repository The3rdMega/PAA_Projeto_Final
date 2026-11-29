import os
import streamlit as st
from search_engine import RAGSearchEngine, EMBEDDINGS_FILE, W2V_EMBEDDINGS_FILE
from llm_generator import RAGLLM

# Algoritmo de busca: sbert_hnsw | sbert_cosine | w2v_cosine | w2v_hnsw
ALGORITHM = os.environ.get("RAG_ALGORITHM", "sbert_hnsw")


def _data_version() -> float:
    """Chave de cache: muda quando qualquer matriz de embeddings é regenerada."""
    files = [EMBEDDINGS_FILE, W2V_EMBEDDINGS_FILE]
    return max(os.path.getmtime(f) for f in files if os.path.exists(f))


@st.cache_resource(show_spinner="Carregando indice...")
def load_resources(algorithm: str, data_version: float):
    # algorithm e data_version só servem como chave do cache
    engine = RAGSearchEngine(algorithm=algorithm)
    engine.load_data_and_build_index()

    return RAGLLM(engine)


def build_resources():
     # inicializa historico
    if "messages" not in st.session_state: 
        st.session_state.messages = []
    
    # registra historico
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def awnser_stream(llm: RAGLLM, pergunta: str, chunks: list[dict]):
    for chunk in llm.generate_awnser(pergunta, chunks):
        content = chunk.message.content
        if content:
            yield content


def main():
    try:
        llm = load_resources(ALGORITHM, _data_version())
    except (FileNotFoundError, ValueError):
        st.error("Arquivos de dados não encontrados. Execute o embedder.py "
                 "(e o embedder_w2v.py, se for usar Word2Vec) primeiro!")
        st.stop()

    st.caption(f"Algoritmo de busca: {llm.search_engine.algo.label}")
    build_resources()

    if prompt := st.chat_input("Como posso ajuda-lo hoje ?"):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.status("Pensando...", expanded=True) as status:
                contexto_chunks = llm.fetch_context(prompt)
                st.write("Trechos Encontrandos. Gerando resposta...")
                
            resposta = st.write_stream(awnser_stream(llm, prompt, contexto_chunks))
            status.update(label="Resposta gerada",  state="complete", expanded=False)
            with st.expander("Fontes consultadas"):
                for c in contexto_chunks:
                    st.markdown(f"- **{c['fonte']}** *(similaridade: {c['similaridade']}%)*")

        st.session_state.messages.append({"role": "assistant", "content": resposta})

if __name__ == "__main__":
    main()