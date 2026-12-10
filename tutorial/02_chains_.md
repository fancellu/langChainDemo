# Chapter 2: Chains

In [Chapter 1: LLM Wrappers](01_llm_wrappers_.md), we learned how to use LangChain as a "universal remote" to talk to any Large Language Model. It was powerful, but also a bit simple. We could only send a single, fixed prompt at a time.

What if you want to build something more dynamic? What if you want to use variables in your prompts, or connect multiple LLM calls together to perform a more complex task?

This is where **Chains** come in.

### From a Single Worker to an Assembly Line

Imagine you're running a factory. The LLM Wrapper we used in the last chapter is like having a single, talented worker. You can give this worker one task, and they'll do it well.

But what if you need to build something complex, like a car? One worker can't do it all. You need an **assembly line**.

1.  **Station 1:** Shapes the metal for the car body.
2.  **Station 2:** Takes the car body and paints it.
3.  **Station 3:** Takes the painted body and adds the wheels.

The car moves from one station to the next, with each station adding something new until the final product is ready.

**Chains in LangChain are exactly like this assembly line.** They let you connect different components (like prompt templates, LLMs, or other chains) in a sequence. Data flows from one step to the next, getting processed and built upon until you have your final result.

### Your First, Simplest Chain

Let's build the simplest possible assembly line. It will have three stations:

1.  A **Prompt Template** to create the instructions for our LLM.
2.  An **LLM** to follow those instructions.
3.  An **Output Parser** to turn the LLM's reply into plain text.

In LangChain you connect stations with the `|` (pipe) symbol, a bit like pipes in a Unix shell: the output of each station flows into the next.

#### Station 1: The Prompt Template

A Prompt Template is like a letter with blank spaces. You can use it over and over again, just filling in the blanks with different information each time. In Python, it's very similar to an f-string.

Let's create a template for our company naming task. Notice the `{product}` part—that's our blank space, or "variable."

```python
# template_and_chain.py
from langchain_core.prompts import PromptTemplate

template = "What is a good name for a company that makes {product}? Reply with just the name."

prompt_template = PromptTemplate.from_template(template)
```
This `prompt_template` object now holds our reusable recipe for creating prompts.

#### Station 2: The LLM

This is the same LLM Wrapper we created in the last chapter. It's our worker, ready to receive instructions.

```python
# template_and_chain.py
from langchain_openai import ChatOpenAI

# Our "universal remote" for the OpenAI model
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.9)
```

#### Station 3: The Output Parser

As we saw in Chapter 1, a chat model replies with a message object. `StrOutputParser` pulls out just the text, so the end of our assembly line is a plain string.

```python
# template_and_chain.py
from langchain_core.output_parsers import StrOutputParser
```

#### Assembling the Chain

Now, let's connect our stations together with `|`. This creates our mini-assembly line.

```python
# template_and_chain.py
# Create the chain: prompt template -> LLM -> output parser
name_generation_chain = prompt_template | llm | StrOutputParser()
```

And that's it! Our chain is ready to go.

#### Running the Chain

To run our assembly line, we call `.invoke()`, the same method we used on the LLM itself. We give it a dictionary with a value for each blank in our template.

```python
# template_and_chain.py
# Run the chain with the product "colorful socks"
response = name_generation_chain.invoke({"product": "colorful socks"})

print(response)
```

**Example Output:**

```text
Sole Mates
```
The magic is that we can reuse this chain with any product!

```python
# Run the same chain with a different product
print(name_generation_chain.invoke({"product": "eco-friendly water bottles"}))
```

**Example Output:**

```text
AquaPure
```

We've created a reusable, dynamic tool instead of just a one-off prompt.

### How a Simple Chain Works Under the Hood

When you call `chain.invoke({"product": "colorful socks"})`, what's actually happening?

```mermaid
sequenceDiagram
    participant You as Your Code
    participant Prompt as Prompt Template
    participant LLM as LLM Wrapper
    participant Parser as Output Parser

    You->>Prompt: .invoke({"product": "colorful socks"})
    Prompt->>LLM: Formatted prompt<br>"What is a good name... for colorful socks?"
    LLM->>Parser: Reply message<br>AIMessage(content="Sole Mates")
    Parser-->>You: Plain text<br>"Sole Mates"
```
1.  **You Call `.invoke()`**: You start the assembly line by providing the input, `{"product": "colorful socks"}`.
2.  **Template Formats the Prompt**: The `PromptTemplate` fills in the `{product}` blank, creating the final, complete prompt.
3.  **LLM Generates Response**: The prompt flows into the LLM, which generates a company name and returns it as a message.
4.  **Parser Extracts the Text**: The `StrOutputParser` takes the message and returns just its text, which is what you get back.

Every piece—template, LLM, parser, or a whole chain—has the same `.invoke()` method. That's what lets them snap together with `|`.

### Linking Chains Together

Now for the really cool part. What if one assembly line isn't enough? Let's build a bigger one by connecting two chains together.

Our goal:
1.  **Chain 1**: Generate a company name for a product.
2.  **Chain 2**: Take that company name and write a slogan for it.

The first chain is the `name_generation_chain` we already built. Now let's build the second one, for the slogan.

```python
# simple_sequential_chain.py

# Slogan-generating chain
prompt_slogan = PromptTemplate.from_template("Write a catch phrase for the following company: {company_name}")
slogan_chain = prompt_slogan | llm | StrOutputParser()
```

This chain expects a variable called `{company_name}`.

Now, let's link them. Since chains connect with `|` just like their stations do, we can pipe one chain into the other. The only catch is that the first chain outputs a plain string (the name), while the second expects a dictionary with a `company_name` key. A small function in between does the conversion:

```python
# simple_sequential_chain.py

# The master chain that connects our two smaller chains
overall_chain = name_generation_chain | (lambda name: {"company_name": name}) | slogan_chain
```

Let's run our master chain!

```python
# simple_sequential_chain.py

# Run the master chain with our product
slogan = overall_chain.invoke({"product": "gaming mice"})

print(slogan)
```

**Example Output:**
```text
"Precision in the Palm of Your Hand."
```

It worked! The company name from the first chain flowed straight into the second one.

### What We've Learned and What's Next

In this chapter, we've moved from single LLM calls to building intelligent systems:

-   **Chains** are the core of LangChain, acting like assembly lines to perform complex tasks.
-   **`PromptTemplate`** allows you to create reusable, dynamic prompts with variables.
-   The **`|`** operator joins a prompt template, an LLM and an output parser into a chain.
-   Chains join together with `|` too, so the output of one becomes the input for the next.

So far, our LLM is working with the general knowledge it was trained on. But what if we want to ask questions about our *own* private data? How can we make the LLM an expert on a specific PDF document or a company's internal wiki?

To do that, we need to give the LLM access to new information. That's a job for our next topic.

Ready to give your LLM a library card? Let's dive into [Retrieval-Augmented Generation (RAG)](03_retrieval_augmented_generation__rag__.md).

---

