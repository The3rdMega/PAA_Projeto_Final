import os
import time
import pandas as pd
import asyncio
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.evaluation import evaluate
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, AnswerCorrectness, ContextPrecision, ContextRecall
from openai import AsyncOpenAI
from datasets import Dataset
from main import load_resources, awnser_stream, _data_version

ALGORITHM = os.environ.get("RAG_ALGORITHM", "sbert_hnsw")
EMBEDDINGS_FILE = "data/processed/embeddings.npy"
EVAL_DATASET_FILE = "src/data/evaluation_data/eval_sets/eval_dataset.csv"
RESULTS_FILE = f"src/data/evaluation_data/eval_results/evaluation_results_{ALGORITHM}.csv"
COMPLETE_DATASET_FILE = f"src/data/evaluation_data/eval_results/eval_dataset_complete_{ALGORITHM}.csv"


# llm = load_resources("sbert_hnsw",os.path.getmtime(EMBEDDINGS_FILE))
# dataset = pd.read_csv("./data/processed/eval_dataset.csv")

# Geração de respostas individuais com RAG para avaliação
def answer_eval_question(llm, pergunta: str):
    inicio = time.perf_counter()
    contexto = llm.fetch_context(pergunta)
    tempo = time.perf_counter() - inicio
    resposta = "".join(awnser_stream(llm, pergunta, contexto))

    return contexto, resposta, tempo

# Roda stream de perguntas, coleta as respostas e popula dataset
def populate_eval_dict(llm, dataset):
    contextos, perguntas, respostas, ground_truth, tempos_consulta = [], [], [], [], []

    for _, linha in dataset.iterrows():
        pergunta = linha["perguntas"]
        referencia = linha["ground_truth"]
        contexto, resposta, tempo = answer_eval_question(llm, pergunta)

        perguntas.append(pergunta)
        contextos.append([chunk["texto"] for chunk in contexto])
        respostas.append(resposta)
        tempos_consulta.append(tempo)
        ground_truth.append(referencia)

    

    dataset_dict = {
        "user_input": perguntas,
        "response": respostas, 
        "retrieved_contexts": contextos, 
        "reference": ground_truth
    }

    # Salva o dataset em um arquivo pra análises posteriores
    dict_df = pd.DataFrame.from_dict(dataset_dict)
    dict_df["tempo_consulta"] = tempos_consulta
    dict_df.reset_index(inplace=True, drop=True)
    dict_df.to_csv(COMPLETE_DATASET_FILE, index=False)
    
    return dataset_dict

def create_ragas_dataset(dataset_dict: dict):
    return Dataset.from_dict(dataset_dict)

def build_judge():
    if os.getenv("USE_LOCAL_JUDGE") == "1":
        client = AsyncOpenAI(
            base_url="http://127.0.0.1:11434/v1",
            api_key="ollama",
            timeout=300,
            max_retries=2,
        )
        judge_llm = llm_factory(
            model="qwen3.5:2b",
            client=client,
            temperature=0,
            max_tokens=2048,
        )
        judge_embeddings = embedding_factory(
            provider="openai",
            model="nomic-embed-text",
            client=client,
        )
        return judge_llm, judge_embeddings
    
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "Defina a variável de ambiente OPENAI_API_KEY antes de executar a avaliação."
        )

    client = AsyncOpenAI(timeout=120, max_retries=3)

    judge_llm = llm_factory(
        model="gpt-4o-mini", 
        client=client,
        temperature=0,
        max_tokens=4096
    )
    judge_embeddings = embedding_factory(
        provider="openai",
        model="text-embedding-3-small",
        client=client
    )
    return judge_llm, judge_embeddings

async def run_evaluation_async():
    judge_llm, judge_embeddings = build_judge()
    rag_llm = load_resources(ALGORITHM, _data_version())
    source_dataset = pd.read_csv(EVAL_DATASET_FILE)

    if os.getenv("USE_LOCAL_JUDGE") == "1":
        source_dataset = source_dataset.head(2)

    rows = create_ragas_dataset(populate_eval_dict(rag_llm, source_dataset)).to_list()

    faithfulness = Faithfulness(llm=judge_llm)
    answer_relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
    answer_correctness = AnswerCorrectness(llm=judge_llm, embeddings=judge_embeddings)
    context_precision = ContextPrecision(llm=judge_llm)
    context_recall = ContextRecall(llm=judge_llm)

    f_scores = await faithfulness.abatch_score([
        {
            "user_input": r["user_input"],
            "response": r["response"],
            "retrieved_contexts": r["retrieved_contexts"],
        }
        for r in rows
    ])

    ar_scores = await answer_relevancy.abatch_score([
        {
            "user_input": r["user_input"],
            "response": r["response"],
        }
        for r in rows
    ])

    ac_scores = await answer_correctness.abatch_score([
        {
            "user_input": r["user_input"],
            "response": r["response"],
            "reference": r["reference"],
        }
        for r in rows
    ])

    cp_scores = await context_precision.abatch_score([
        {
            "user_input": r["user_input"],
            "reference": r["reference"],
            "retrieved_contexts": r["retrieved_contexts"],
        }
        for r in rows
    ])

    cr_scores = await context_recall.abatch_score([
        {
            "user_input": r["user_input"],
            "reference": r["reference"],
            "retrieved_contexts": r["retrieved_contexts"],
        }
        for r in rows
    ])
    
    
    df_results = pd.DataFrame({
        "user_input": source_dataset["perguntas"],
        "faithfulness": [r.value for r in f_scores],
        "answer_relevancy": [r.value for r in ar_scores],
        "answer_correctness": [r.value for r in ac_scores],
        "context_precision": [r.value for r in cp_scores],
        "context_recall": [r.value for r in cr_scores],
    })
    df_results.to_csv(RESULTS_FILE, index=False)
    print(df_results.mean(numeric_only=True))
    return df_results

def run_evaluation():
    return asyncio.run(run_evaluation_async())

if __name__ == "__main__":
    run_evaluation()