import os
import re
from datasets import load_dataset

OUTPUT_FILE = "data/raw/corpus_programacao.txt"
TARGET_SIZE_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB

# Palavras-chave para filtrar textos de Programação/Computação
KEYWORDS = {
    "algoritmo", "algoritmos", "programação", "código", "compilador", "estrutura de dados",
    "complexidade", "grafo", "grafos", "árvore binária", "recursão", "ponteiro", "memória",
    "python", "java", "c++", "javascript", "sql", "linux", "sistema operacional", "rede neural",
    "banco de dados", "api", "framework", "orientação a objetos", "assintótica", "big-o",
    "algorithm", "programming", "compiler", "data structure", "function", "variable",
    "array", "pointer", "database", "debugging", "recursion", "runtime", "syntax", "git", 
    "docker", "kubernetes", "html", "css", "typescript", "react", "node",
    "c#", "rust", "golang", "php", "ruby", "bash", "shell", "regex", "json", "xml",
    "http", "rest", "graphql", "class", "object", "string", "integer", "boolean",
    "loop", "thread", "async", "exception", "error", "bug", "compile", "server"
}

# Regex pré-compilada para performance (muito mais rápido que loop de 'in')
KEYWORD_PATTERN = re.compile(r'\b(' + '|'.join(re.escape(k) for k in KEYWORDS) + r')\b', re.IGNORECASE)

def is_programming_related(text: str, min_matches: int = 3) -> bool:
    """Retorna True se o texto tiver alta densidade de termos de programação."""
    if not text or len(text) < 200:
        return False
    matches = KEYWORD_PATTERN.findall(text)
    # Exige pelo menos 'min_matches' ocorrências (ou termos distintos) para evitar falsos positivos
    return len(set(m.lower() for m in matches)) >= min_matches

def download_filtered_corpus():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    current_bytes = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        # --- FASE 1: Wikipedia PT filtrada (Teoria em Português) ---
        print("Fase 1: Filtrando Wikipedia PT para Programação/Computação...")
        wiki = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
        
        wiki_docs = 0
        for item in wiki:
            text = item.get("text", "")
            if is_programming_related(text, min_matches=3):
                entry = f"{item.get('title', '')}\n{text}\n\n"
                encoded = entry.encode("utf-8")
                f.write(entry)
                current_bytes += len(encoded)
                wiki_docs += 1
                
                if wiki_docs % 500 == 0:
                    print(f"[Wiki PT] {wiki_docs} artigos salvos | Total: {current_bytes / (1024**3):.3f} GB")
                if current_bytes >= TARGET_SIZE_BYTES:
                    break

        # --- FASE 2: Stack Exchange (Volume massivo até bater 10 GB) ---
        if current_bytes < TARGET_SIZE_BYTES:
            print("\nFase 2: Completando até 10 GB com Q&A técnico (Stack Exchange)...")
            se = load_dataset("HuggingFaceH4/stack-exchange-preferences", split="train", streaming=True)
            
            se_docs = 0
            for item in se:
                question = item.get("question", "")
                answers = item.get("answers", [])
                best_answer = answers[0].get("text", "") if answers else ""
                combined = f"Pergunta: {question}\nResposta: {best_answer}\n\n"

                if is_programming_related(combined, min_matches=2):
                    encoded = combined.encode("utf-8")
                    f.write(combined)
                    current_bytes += len(encoded)
                    se_docs += 1

                    if se_docs % 2000 == 0:
                        print(f"[StackExchange] {se_docs} tópicos | Total: {current_bytes / (1024**3):.3f} GB")
                    if current_bytes >= TARGET_SIZE_BYTES:
                        break

    print(f"\nConcluído! Corpus filtrado salvo em {OUTPUT_FILE} ({current_bytes / (1024**3):.2f} GB).")

if __name__ == "__main__":
    download_filtered_corpus()