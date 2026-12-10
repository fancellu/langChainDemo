# Chapter 4: Memory

In [Chapter 3: Retrieval-Augmented Generation (RAG)](03_retrieval_augmented_generation__rag__.md), we built a powerful Q&A bot that could answer questions about a specific document. It was smart, but it was also forgetful. If you asked, "Who is the main character?" and then followed up with "What is their goal?", the bot would have no idea who "they" were. Each question was a brand-new interaction.

This is because, by default, Large Language Models are **stateless**. They have no memory of past conversations. It’s like talking to a person who has no short-term memory—you have to start from scratch every single time you speak.

This is the problem that **Memory** solves. It gives your LLM application the ability to remember what was said before, creating a continuous and natural conversation.

### The Friend Who Remembers

Imagine you're having a conversation with a friend.

-   **A Forgetful Friend (No Memory):**
    -   You: "I'm thinking of visiting Paris."
    -   Friend: "Paris is a great city!"
    -   You: "What's the best thing to see there?"
    -   Friend: "Where are you talking about?"

-   **A Remembering Friend (With Memory):**
    -   You: "I'm thinking of visiting Paris."
    -   Friend: "Paris is a great city!"
    -   You: "What's the best thing to see there?"
    -   Friend: "In Paris? You absolutely have to see the Eiffel Tower."

The second conversation feels natural because your friend remembers the context ("Paris"). LangChain's Memory component gives your LLM this exact ability. It acts like a little notebook, automatically recording the conversation and showing it to the LLM before it answers your next question.

### Building a Chatbot That Remembers

Let's build a simple chatbot that can hold a conversation. Our goal is to ask it a question and then ask a follow-up that relies on the first question's context.

The idea is simple: we keep a list of everything said so far, and send it to the LLM along with each new question.

First, let's set up our LLM and a prompt with a slot for the conversation history.

```python
# chat.py
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

# Our trusted "universal remote" for the OpenAI LLM
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly, concise assistant."),
    MessagesPlaceholder("history"),   # the conversation so far goes here
    ("human", "{input}"),
])

chain = prompt | llm | StrOutputParser()
```
`MessagesPlaceholder("history")` is a blank in the prompt that takes a whole list of messages rather than a single string.

Next, the memory itself: a running list of chat messages.

```python
# chat.py
from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()
```

Each turn of the conversation follows the same three steps: **load** the history into the prompt, **predict** a reply, then **save** both sides of the exchange.

```python
# chat.py
def ask(question):
    # Load + predict: send the history along with the new question
    reply = chain.invoke({"history": history.messages, "input": question})
    # Save: record both sides, so the next turn can see them
    history.add_user_message(question)
    history.add_ai_message(reply)
    return reply
```

Now, let's have a conversation with it.

#### First Turn

Let's tell our chatbot our name.

```python
# chat.py
# First turn
print(ask("Hi, my name is Alex."))
```
**Example Output:**
```text
Hi Alex! It's nice to meet you. How can I help you today?
```

So far, so good. Now for the real test. Will it remember our name in the next turn?

#### Second Turn

Let's ask a follow-up question.

```python
# chat.py
# Second turn
print(ask("What is my name?"))
```

**Example Output:**
```text
Your name is Alex.
```

It worked! Because the first exchange was sent along with the second question, the LLM could use it to answer. We've successfully created a stateful chatbot.

> In the real `chat.py` these steps sit inside a loop that reads what you type. Type `dumpchat` to print the history, or `exit` to quit.

### How Memory Works Under the Hood

The magic of Memory seems complex, but the core idea is surprisingly simple. We keep a running transcript of the conversation and stuff it into the prompt each time.

Let's visualize the step-by-step process of our two-turn conversation.

```mermaid
sequenceDiagram
    participant You as Your Code
    participant Memory as Chat History
    participant Chain as Chain (prompt | llm)

    You->>Memory: Load conversation history
    Memory-->>You: [] (history is empty)
    You->>Chain: .invoke(history=[], input="Hi, my name is Alex.")
    Chain-->>You: "Hi Alex!..."
    You->>Memory: Save both messages

    %% --- Second Turn --- %%

    You->>Memory: Load conversation history
    Memory-->>You: [Human: "Hi, my name is Alex.", AI: "Hi Alex!..."]
    You->>Chain: .invoke(history=[...], input="What is my name?")
    Chain-->>You: "Your name is Alex."
    You->>Memory: Save both messages
```

Here's the breakdown:

1.  **First Call ("My name is Alex"):**
    *   We load the history. It's empty.
    *   The prompt contains just the system message and the new input: `"Hi, my name is Alex."`
    *   The LLM responds.
    *   Crucially, we then **save** both the user's input and the AI's output to the history.

2.  **Second Call ("What is my name?"):**
    *   We load the history again. This time it holds the first turn of the conversation.
    *   The `MessagesPlaceholder` **inserts the history** before the new input, so the LLM sees the whole conversation: `Human: Hi, my name is Alex. / AI: Hi Alex!... / Human: What is my name?`
    *   The LLM now has all the information it needs to know that "my name" refers to "Alex".
    *   We save this second turn too, and the process repeats.

This "load, predict, save" cycle is the fundamental pattern behind all memory in LangChain. By managing the conversation history, memory turns a stateless LLM into a stateful conversational partner.

The catch is that the history grows with every turn, and so does the prompt (and the cost). Real applications often keep only the last few messages, or ask the LLM to summarize older ones.

### What We've Learned and What's Next

In this chapter, you learned how to overcome one of the biggest limitations of LLMs:
-   **LLMs are stateless**, meaning they don't remember past interactions by default.
-   **Memory** solves this by storing the conversation history and passing it to the LLM as context on every turn.
-   A **`MessagesPlaceholder`** in the prompt and an **`InMemoryChatMessageHistory`** are all it takes to build a chatbot that holds a coherent, multi-turn conversation.

So far, we've built applications that can generate text, use our private data, and remember conversations. But our LLM is still just a "brain in a jar." It can't interact with the outside world. It can't search the web, run code, or use a calculator.

What if we could give our LLM a set of tools and the intelligence to decide which tool to use and when? That would transform it from a simple chatbot into an autonomous problem-solver.

Ready to give your LLM hands and feet? Let's dive into [Agents and Tools](05_agents_and_tools_.md).

---

