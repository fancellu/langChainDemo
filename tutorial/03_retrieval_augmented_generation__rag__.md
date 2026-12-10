# Chapter 3: Retrieval-Augmented Generation (RAG)

In [Chapter 2: Chains](02_chains_.md), we learned to build powerful assembly lines that connect different language model tasks. Our LLM could generate creative text and even follow a sequence of instructions. However, it was still limited by its own internal knowledge—the vast but generic information it was trained on.

What if you want to ask questions about something the LLM has never seen before, like your company's private documents or a new PDF report? Trying to ask about this information would be like asking a history professor about the plot of a brand-new movie. They simply don't have the information.

This is the problem that **Retrieval-Augmented Generation (RAG)** solves. It's a powerful way to give your LLM "open-book access" to your own data.

### The Open-Book Exam vs. The Closed-Book Exam

Imagine a brilliant student taking an exam.

-   **A Closed-Book Exam:** The student must answer questions relying only on what they have memorized. This is how LLMs work by default. Their knowledge is vast but fixed.
-   **An Open-Book Exam:** The student can bring the textbook to the exam. When asked a question, they don't just guess; they first *look up* the relevant chapter in the book and then formulate an answer based on what they find. The answer is more accurate and grounded in the provided source material.

RAG turns a "closed-book" LLM into an "open-book" one. It retrieves relevant information from your documents *first* and then uses that information to generate a well-informed answer.

### The RAG Pipeline: A Step-by-Step Guide

To give our LLM this open-book capability, we need to build a small pipeline. Let's imagine our goal is to build a Q&A bot for the 2020 State of the Union address. The process has four main steps:

1.  **Load:** First, we need to load the document into our program.
2.  **Split:** LLMs can't process very long documents at once. So, we'll split our long document into smaller, bite-sized chunks.
3.  **Store:** We need an efficient way to find the most relevant chunks later. We do this by turning each chunk into a mathematical representation (an "embedding") and storing them in a special kind of database called a **Vector Store**. Think of this as creating a super-detailed index for our open book.
4.  **Retrieve & Generate:** When a user asks a question, we first search the Vector Store for the most relevant chunks. Then, we pass these chunks, along with the user's question, to the LLM to generate the final answer.

Let's build this step-by-step in code.

#### Step 1: Loading Documents

LangChain represents every piece of text it works with as a `Document`: the text itself (`page_content`) plus some `metadata`, such as which file it came from. Loading a plain text file is just a matter of reading it into a `Document`.

```python
# rag.py
from pathlib import Path
from langchain_core.documents import Document

# Load the text from the file
path = "2020_state_of_the_union.txt"
documents = [Document(page_content=Path(path).read_text(encoding="utf-8"),
                      metadata={"source": path, "title": "Donald Trump's 2020 State of the Union address"})]
```
Here, `documents` is a list containing the content of our text file. It's as if we've opened the book.

The `title` matters more than it looks. The speech itself never says who gave it or when: it just starts "THE PRESIDENT: Thank you very much". Later we'll send each chunk to the LLM labelled with its title. Without that label, asking "What did Trump say?" gets the answer "I don't know", because nothing the LLM sees mentions Trump.

> For a PDF, `rag.py` uses the `pypdf` library to make one `Document` per page, so an answer can be traced back to a page number. The Flask version of the app loads a PDF about cats this way.

#### Step 2: Splitting the Document into Chunks

Now, we need to break our long document into smaller pieces. A `RecursiveCharacterTextSplitter` is great for this. It tries to split text by paragraphs, then sentences, and so on, to keep related pieces of text together.

```python
# rag.py
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Create the splitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

# Split the document into chunks
texts = text_splitter.split_documents(documents)
```
We've set `chunk_size` to 500 characters and added a small `chunk_overlap` to ensure we don't lose context between chunks. We've just torn our book into neatly organized index cards.

Chunk size is a trade-off. Each chunk is searched by its overall meaning, so a one-line fact inside a big chunk about something else can get lost. With 1000-character chunks, "What is a Maine Coon?" missed the one sentence in the cats PDF that mentions them; with 500, it's found easily. Chunks that are too small lose their surrounding context instead.

#### Step 3: Storing Chunks in a Vector Store

This is the most magical part. We need a way to search our text chunks based on *meaning*, not just keywords. To do this, we use two components:

*   **Embeddings:** An embedding model turns a piece of text into a list of numbers (a "vector") that captures its semantic meaning. Similar texts will have similar vectors.
*   **Vector Store:** This is a special database that is highly efficient at finding vectors that are similar to each other. We will use `Chroma` as our vector store.

Let's create the embeddings and store our chunks in Chroma.

```python
# rag.py
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# Create the embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# A Chroma vector store, saved in the chroma_db folder
store = Chroma(collection_name="2020_state_of_the_union",
               embedding_function=embeddings,
               persist_directory="chroma_db")

# Embed the chunks and store them
store.add_documents(texts)
```
`add_documents` does a lot of work! It takes each text chunk, uses `OpenAIEmbeddings` to turn it into a vector, and then stores that vector in the `Chroma` database. Our searchable index is now complete!

Embedding costs money (a little), so `rag.py` only does this step when the collection is empty. The next time you run the program, the vectors are already saved in the `chroma_db` folder. Delete that folder if you change the documents.

#### Step 4: Building the Q&A Chain

Finally, we assemble everything into a chain, using the same `|` pipes we met in [Chapter 2](02_chains_.md). First, a prompt with two blanks: one for the retrieved text and one for the question.

```python
# rag.py
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using only the context below. "
               "If the answer is not in the context, say that you don't know.\n\n"
               "Context:\n{context}"),
    ("human", "{question}"),
])
```

Then the chain itself:

```python
# rag.py
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

# The LLM to generate the answer
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

# A retriever searches the vector store for the chunks most similar to the question
retriever = store.as_retriever(search_kwargs={"k": 6})

def format_docs(docs):
    # Label each chunk with the document it came from
    return "\n\n".join(f"[From: {doc.metadata['title']}]\n{doc.page_content}" for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```
The first step is a dictionary that fills both blanks from the one question you pass in. `context` sends the question to the retriever and joins the chunks it finds into one block of text, each labelled with its document's title. `question` uses `RunnablePassthrough()`, which just passes the question through unchanged.

Now, we can ask questions!

```python
# documentQA.py
question = "What did the president say about healthcare?"
response = chain.invoke(question)

print(response)
```
**Example Output:**
```text
The president said that he has made a commitment to Americans with pre-existing conditions that they will always be protected, and that he will always protect patients with pre-existing conditions. He also mentioned a plan that would reduce the cost of health insurance and prescription drugs.
```
The answer is specific and based directly on the content of the State of the Union address, not on the LLM's general knowledge. We've successfully built an open-book Q&A bot!

### How RAG Works Under the Hood

Let's visualize what happens when you call `chain.invoke(question)`.

```mermaid
sequenceDiagram
    participant You as Your Code
    participant RAGChain as RAG Chain
    participant VStore as Vector Store (Chroma)
    participant LLM as LLM Wrapper (OpenAI)

    You->>RAGChain: .invoke("What about healthcare?")
    RAGChain->>VStore: Finds relevant documents for<br>"What about healthcare?"
    VStore-->>RAGChain: Returns top 6 most similar chunks
    RAGChain->>LLM: Sends prompt:<br>"Context: [Chunk 1, Chunk 2, ...]<br>Question: What about healthcare?"
    LLM-->>RAGChain: Returns answer based on context
    RAGChain-->>You: Returns final answer string
```
1.  **You Call `.invoke()`**: You ask your question.
2.  **Chain Queries the Vector Store**: The chain sends your question to the retriever. The retriever first converts your question into an embedding (a vector).
3.  **Vector Store Finds Relevant Chunks**: The vector store searches its database for the text chunks whose vectors are most similar to your question's vector, and returns them.
4.  **Chain Builds a New Prompt**: This is the "Augmented" part of RAG. The chain combines the retrieved chunks with your original question into a single, large prompt. It's essentially saying to the LLM, "Using only the following information `[...chunks...]`, please answer this question: `What about healthcare?`"
5.  **Chain Sends Prompt to LLM**: The chain sends this new, context-rich prompt to the LLM.
6.  **LLM Generates Answer**: The LLM generates an answer based on the context it was given, which keeps the answer grounded in your document.
7.  **Chain Returns the Result**: You get a clean, final answer back.

### What We've Learned and What's Next

In this chapter, you've unlocked one of the most practical and powerful patterns in AI today:

-   **Retrieval-Augmented Generation (RAG)** allows an LLM to answer questions about your private data.
-   The process involves **Loading** documents, **Splitting** them into chunks, **Storing** them in a Vector Store, and finally **Retrieving** them to answer questions.
-   A chain built with `|` assembles all these components: retriever, prompt, LLM and output parser.

Our Q&A bot is incredibly powerful, but it has one major limitation: it's forgetful. If you ask a follow-up question, it has no idea what you talked about before. Each question is treated as a completely new conversation.

How can we give our application a short-term memory, so it can have a real, back-and-forth conversation? That's the perfect challenge for our next chapter.

Ready to give your bot a memory? Let's dive into [Memory](04_memory_.md).

---

