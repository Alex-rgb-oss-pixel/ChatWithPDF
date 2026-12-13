import os
from dotenv import load_dotenv
from langchain_classic import text_splitter

from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.llms import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()



def setup_qa_system(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load_and_split()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model='nomic-embed-text')
    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever()
    llm = OllamaLLM(model='llama2', temperature=0)

    qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever)

    return qa_chain


if __name__ == '__main__':
    qa_chain = setup_qa_system("new.pdf")

    while True:
        question = input("What is your question? ")
        if question.lower() == "exit":
            break

        answer = qa_chain.invoke(question)

        print("Answer: ")
        print(answer['result'])
