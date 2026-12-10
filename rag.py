"""Retrieval-augmented generation (RAG) helpers shared by documentQA.py and flask_documentQA.py."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import OPENAI_EMBEDDING_MODEL, OPENAI_MODEL

# Embeddings are saved here, so the documents are only embedded (and paid for) once.
# Delete this folder to rebuild after changing the documents.
PERSIST_DIRECTORY = "chroma_db"


# The title is sent to the LLM with every chunk. Without it the LLM can't tell what a chunk is from:
# the speech, for example, never says who gave it or when.

def load_text(path, title):
    return [Document(page_content=Path(path).read_text(encoding="utf-8"),
                     metadata={"source": path, "title": title})]


def load_pdf(path, title):
    # One Document per page, so an answer can be traced back to its page
    return [
        Document(page_content=page.extract_text() or "",
                 metadata={"source": path, "title": title, "page": number})
        for number, page in enumerate(PdfReader(path).pages, start=1)
    ]


def build_store(documents, collection_name):
    """Return a Chroma vector store holding the documents, embedding them only if not done before."""
    store = Chroma(
        collection_name=collection_name,
        embedding_function=OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL),
        persist_directory=PERSIST_DIRECTORY,
    )
    if not store.get(limit=1)["ids"]:
        # Split into overlapping chunks small enough to drop into a prompt. Smaller chunks give
        # sharper search: a fact buried in a big chunk about something else is easy to miss.
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        store.add_documents(splitter.split_documents(documents))
    return store


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using only the context below. "
     "If the answer is not in the context, say that you don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def format_docs(docs):
    # Label each chunk with the document it came from
    return "\n\n".join(f"[From: {doc.metadata.get('title', doc.metadata.get('source'))}]\n{doc.page_content}"
                       for doc in docs)


def build_qa_chain(store):
    """question -> retrieve relevant chunks -> stuff them into the prompt -> LLM -> answer text"""
    retriever = store.as_retriever(search_kwargs={"k": 6})
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
