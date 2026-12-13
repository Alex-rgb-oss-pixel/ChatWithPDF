# ChatWithPDF

CLI-приложение для вопросов-ответов по PDF-документу на базе RAG:
LangChain + FAISS в качестве векторного хранилища и локальная модель Ollama
для генерации ответа.

## Требования

- Python 3.13
- [Ollama](https://ollama.com/) с локальными моделями:
  - `nomic-embed-text` — эмбеддинги
  - `llama2` — генерация ответа

```bash
ollama pull nomic-embed-text
ollama pull llama2
```

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Запуск

Положите свой PDF в корень проекта (файлы `*.pdf` не коммитятся в репозиторий)
или укажите путь через переменную `PDF_PATH`.

```bash
python main.py
```

```
Документ new.pdf загружен. Введите вопрос или 'exit' для выхода.

Ваш вопрос: What is the document title?

Ответ:
The document title is "KPMG Global tech report 2026: Technology".
```

## Настройки

Переменные окружения (в `.env` или в окружении):

| Переменная             | По умолчанию        | Назначение                    |
|------------------------|---------------------|-------------------------------|
| `PDF_PATH`             | `new.pdf`           | путь к документу              |
| `OLLAMA_LLM_MODEL`     | `llama2`            | модель генерации ответа       |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | модель эмбеддингов            |
| `CHUNK_SIZE`           | `1000`              | размер чанка текста           |
| `CHUNK_OVERLAP`        | `200`               | перекрытие чанков             |
| `TOP_K`                | `4`                 | сколько чанков уходит в LLM   |
| `TEMPERATURE`          | `0`                 | температура генерации         |

## Как это работает

1. `PyPDFLoader` читает страницы PDF.
2. `RecursiveCharacterTextSplitter` режет текст на чанки (1000 символов, перекрытие 200).
3. `OllamaEmbeddings` превращает чанки в векторы, `FAISS` строит индекс.
4. `RetrievalQA` находит релевантные чанки по вопросу и передаёт их в `OllamaLLM`.
