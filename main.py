"""CLI-приложение для вопросов-ответов по PDF (RAG: LangChain + Ollama)."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.llms import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = Path(os.getenv("PDF_PATH", "new.pdf"))
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama2")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "4"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
EXIT_COMMANDS = {"exit", "quit", "выход", "выйти"}


def setup_qa_system(file_path: Path = PDF_PATH) -> RetrievalQA:
    """Собирает цепочку вопрос-ответ по PDF: загрузка -> чанки -> FAISS -> LLM."""
    if not file_path.exists():
        raise FileNotFoundError(f"PDF не найден: {file_path}")

    docs = PyPDFLoader(str(file_path)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    ).split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    llm = OllamaLLM(model=LLM_MODEL, temperature=TEMPERATURE)

    return RetrievalQA.from_chain_type(llm, retriever=retriever)


def main() -> None:
    qa_chain = setup_qa_system()
    print(f"Документ {PDF_PATH.name} загружен. Введите вопрос или 'exit' для выхода.\n")

    while True:
        try:
            question = input("Ваш вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in EXIT_COMMANDS:
            break
        if not question:
            continue

        try:
            answer = qa_chain.invoke(question)
        except Exception as exc:  # noqa: BLE001 - не роняем CLI на одной ошибке
            print(f"Ошибка при обработке вопроса: {exc}\n")
            continue

        print("\nОтвет:")
        print(answer["result"], "\n")


if __name__ == "__main__":
    main()
