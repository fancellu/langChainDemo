# Chapter 5: Agents and Tools

In [Chapter 4: Memory](04_memory_.md), we gave our chatbot a memory, allowing it to hold a natural, back-and-forth conversation. Our applications are getting smarter, but they are still living in a bubble. They can't do things we take for granted, like check the current weather, solve a math problem, or look up information on the web. They are a "brain in a jar," powerful in thought but unable to act.

This is where **Agents and Tools** come in. This concept transforms your LLM from a simple conversationalist into an autonomous worker that can use tools to actively solve problems.

### From a Smart Friend to a Resourceful Assistant

Imagine you have a very smart personal assistant. You don't just ask them for their opinion; you give them tasks to complete in the real world.

-   **You:** "What's the capital of France, and can you book me a flight there?"
-   **A "Brain in a Jar" LLM:** "The capital of France is Paris. I am a large language model and cannot book flights."
-   **A Resourceful Assistant (An Agent):** "The capital is Paris. Okay, I'll use the 'Flight Booker' app to search for flights. What dates are you thinking of?"

An agent is like this resourceful assistant. It uses the LLM's reasoning ability not just to *answer* a question, but to decide what *actions* to take. You give it a toolbox, and it figures out which tool to use, in what order, to accomplish your goal.

### Our Use Case: A Two-Step Problem

Let's give our application a task that a standard LLM would likely fail at:

**"When was the 3rd president of the USA born? What is that year cubed?"**

This is tricky because:
1.  **Fact-finding:** The LLM needs to know who the 3rd president was and their birth year. It might know this, but it could also be wrong (this is called "hallucination").
2.  **Math:** LLMs are notoriously bad at precise arithmetic. They are language predictors, not calculators.

To solve this reliably, our application needs two tools: a way to look up facts (like Wikipedia) and a calculator. An Agent is what will intelligently use both.

### Building an Agent

Let's build an agent that can tackle our problem. This involves three main steps:
1.  **Get an LLM:** The "brain" of our agent.
2.  **Get Tools:** The set of abilities we'll give our agent (e.g., Search, Calculator).
3.  **Create the Agent:** Combine the LLM and the tools into a single, autonomous agent.

#### Step 1: The LLM Brain

First, we need our LLM. We'll use OpenAI and set `temperature=0` because we want our agent to be as logical and predictable as possible in its reasoning.

```python
# action.py
from langchain_openai import ChatOpenAI

# The "brain" of our agent.
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
```
This is the same [LLM Wrapper](01_llm_wrappers_.md) we've been using all along. It will power the agent's decision-making process.

#### Step 2: The Toolbox

Next, we need to give our agent its tools. A tool is just a Python function with the `@tool` decorator. The agent reads the function's name, its arguments and its docstring to decide when to use it, so a clear docstring matters.

Here is a simplified version of the Wikipedia tool from [`tools.py`](../tools.py):

```python
# tools.py
import wikipedia
from langchain_core.tools import tool

@tool
def wikipedia_search(query: str) -> str:
    """Look up a person, place or topic on Wikipedia and return a summary of the best match."""
    title = wikipedia.search(query, results=1)[0]
    return wikipedia.page(title, auto_suggest=False).summary
```

`tools.py` also has a `calculator` tool. LLMs are notoriously bad at arithmetic, so instead of letting the LLM guess, the calculator works the answer out exactly in Python.

```python
# action.py
from tools import calculator, wikipedia_search

# The agent's "toolbox"
tools = [wikipedia_search, calculator]
```

#### Step 3: Assembling the Agent

Now we combine the brain and the toolbox using `create_agent`.

```python
# action.py
from langchain.agents import create_agent

# Assembling the agent from its components
agent = create_agent(llm, tools=tools)
```
-   `llm`: Our reasoning engine.
-   `tools`: Our list of tools.

#### Running the Agent

Now, let's give the agent our difficult prompt and see how it does. An agent works with a list of chat messages, so we pass the question as a user message. The result holds every message from the run, and printing them all shows the agent's work step by step.

```python
# action.py
prompt = "When was the 3rd president of the USA born? What is that year cubed?"

result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})

for message in result["messages"]:
    message.pretty_print()
```

**Example Output (you'll see something like this):**
```text
================================ Human Message =================================
When was the 3rd president of the USA born? What is that year cubed?
================================== Ai Message ==================================
Tool Calls:
  wikipedia_search
  Args:
    query: 3rd president of the USA
================================= Tool Message =================================
Name: wikipedia_search
Thomas Jefferson (April 13, 1743 – July 4, 1826) was an American statesman...
================================== Ai Message ==================================
Tool Calls:
  calculator
  Args:
    expression: 1743**3
================================= Tool Message =================================
Name: calculator
5295319407
================================== Ai Message ==================================
The 3rd president of the USA, Thomas Jefferson, was born in 1743. That year cubed is 5,295,319,407.
```

Success! The agent correctly identified the two sub-problems, used the right tool for each one, and combined the results into a correct final answer.

### How an Agent "Thinks": The ReAct Loop

What you just saw is the agent's thought process. It follows a pattern called **ReAct**, which stands for **Reason + Act**.

It's a loop that mimics how a human would solve a problem:

1.  **Reason:** The LLM looks at the problem and everything learned so far, and decides what to do next.
2.  **Act:** If it needs more information, it replies with a *tool call*: which tool to use and what input to give it. (This is the "Ai Message" with "Tool Calls" above.)
3.  **Observe:** LangChain runs the tool and sends the result back to the LLM. (The "Tool Message".)

The agent repeats this loop until the LLM replies with a plain answer instead of a tool call.

Let's visualize this loop for our example:

```mermaid
sequenceDiagram
    participant User
    participant Agent as Agent (LLM)
    participant Wiki as Wikipedia Tool
    participant Calc as Calculator Tool

    User->>Agent: "When was 3rd president born? What is that year cubed?"
    Agent->>Agent: **Reason:** I need the birth year first.
    Agent->>Wiki: **Act:** Search for "3rd president of the USA"
    Wiki-->>Agent: **Observe:** "Thomas Jefferson was born in 1743..."
    Agent->>Agent: **Reason:** Great, I have 1743. Now I need to cube it.
    Agent->>Calc: **Act:** Calculate "1743**3"
    Calc-->>Agent: **Observe:** "5295319407"
    Agent->>Agent: **Reason:** I have all the pieces. I can give the final answer.
    Agent-->>User: **Final Answer:** "Thomas Jefferson was born in 1743. That year cubed is 5,295,319,407."
```

This simple loop allows the agent to break down complex, multi-step problems into a series of smaller, manageable tasks.

### Planning for More Complex Tasks

The ReAct loop is great for simple, sequential problems. But what about a task like, "Plan a 3-day trip to Paris and create a budget"? This requires more than just reacting; it requires a high-level *plan*.

One answer is the **Plan and Execute** pattern. As the name suggests, it works in two phases:
1.  **Planner:** First, an LLM creates a step-by-step plan to solve the problem (e.g., "1. Search for popular attractions. 2. Group them by location. 3. Estimate travel and food costs.").
2.  **Executor:** Then, an agent carries out each step in the plan, using its tools as needed.

[`plan.py`](../plan.py) builds this from pieces you already know. The planner uses `with_structured_output`, which makes the LLM reply with a Python object (here a list of steps) instead of free text:

```python
# plan.py
class Plan(BaseModel):
    steps: list[str] = Field(description="The steps to take, in order. Each step is a single action.")

planner = llm.with_structured_output(Plan)
plan = planner.invoke(f"Make a short step-by-step plan to answer this question. Do not answer it yet.\n\nQuestion: {prompt}")

executor = create_agent(llm, tools=[web_search, wikipedia_search, calculator])
for step in plan.steps:
    ...  # give the executor the step, plus the results of the steps before it
```
You don't need to master this right away. The key takeaway is that agents can be combined with other building blocks for different kinds of problems, from simple reactive tasks to complex, planned-out projects.

### What We've Learned and a Look Back

In this chapter, we've given our LLM hands and feet, turning it into a true problem-solver:
-   **Agents** use an LLM's reasoning to decide what actions to take.
-   **Tools** are the functions an agent can call, allowing it to interact with the world (search, calculate, etc.).
-   The **ReAct** loop (Reason, Act, Observe) is how agents decide which tool to use next.
-   For more complex problems, there are advanced agents that can create and execute multi-step **plans**.

Congratulations! You've made it through the core concepts of the LangChain framework. From the basic [LLM Wrappers](01_llm_wrappers_.md) to the complex reasoning of Agents, you've seen the fundamental building blocks for creating powerful and intelligent applications.

You've learned to:
-   Connect to any LLM with a unified interface.
-   Build dynamic and reusable logic with [Chains](02_chains_.md).
-   Ground your LLM with your own private data using [RAG](03_retrieval_augmented_generation__rag__.md).
-   Give your applications conversational abilities with [Memory](04_memory_.md).
-   Empower your LLM to act autonomously with **Agents and Tools**.

You now have the foundational knowledge to go out and build the next generation of LLM-powered applications. The journey doesn't end here; it's just beginning. Happy building

---

