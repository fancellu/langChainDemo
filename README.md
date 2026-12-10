# LangChain demo project

## To install requirements

Needs Python 3.11 or later (tested with 3.12 and 3.14).

```
python -m venv venv
venv\Scripts\activate        # Windows; on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Tutorial

[Tutorial](tutorial/index.md)

## To run

Set these API keys as environment variables, or copy [.env.example](.env.example) to `.env` and fill them in there:

| Keyname                  | Used by                                     |
|--------------------------|---------------------------------------------|
| OPENAI_API_KEY           | everything except `hf.py`                   |
| HUGGINGFACEHUB_API_TOKEN | `hf.py` (needs "Inference Providers" access) |

The model names are in [config.py](config.py). Change them there (or override them in `.env`) when a provider retires a model.

Shared code lives in [tools.py](tools.py) (the agents' tools) and [rag.py](rag.py) (loading, splitting and storing documents for Q&A).

### [main.py](main.py)

A simple OpenAI prompt example. e.g.
```
> What would be a good company name for a company that makes colorful socks?
Chromasox
BrightSteps
```

### [hf.py](hf.py)

A Hugging Face prompt example, using an open model (Qwen3-30B-A3B-Instruct-2507) hosted by Hugging Face
```
> Translate English to German: How old are you? Reply with only the translation.
Wie alt bist du?
```

### [template_and_chain.py](template_and_chain.py)
Example of prompt templating and prompt chaining
```
> You are a naming consultant for new companies. What is a good name for a company that makes {product}?
> colorful socks
SockSpectrum
> Digital pianos
KeyVerse
```
```
> You are a naming consultant for new companies. What is a good name for a {company} that makes {product}?
> {"company": "AI Startup", "product": "large language models"}
LexiCore AI
```

### [simple_sequential_chain.py](simple_sequential_chain.py)
Another way to do simple chaining
```
> What is a good name for a company that makes {product}?
> Write a catch phrase for the following company: {company_name}
> Gaming mice
PixelStrike: Precision in Every Pixel.
```

### [action.py](action.py)
How to give an agent tools (here Wikipedia and a calculator) so it can look things up and do exact maths
```
> When was the 3rd president of the USA born? What is that year cubed?
The 3rd president of the USA, Thomas Jefferson, was born in the year 1743. The cube of that year (1743^3) is 5,295,319,407.
```

### [duckduckgo_wikipedia.py](duckduckgo_wikipedia.py)
Another agent example, with web search (DuckDuckGo) and Wikipedia.
DuckDuckGo sometimes blocks automated searches; the agent is then told the search failed and falls back to Wikipedia.
```
> Where are the next summer olympics going to be hosted? What is the population of that country?
The next Summer Olympics will be hosted in Los Angeles, United States, in 2028. The estimated population of the United States was approximately 341,784,857 as of July 1, 2025.
```
 

### [plan.py](plan.py)
Plan-and-execute: one LLM call makes a step-by-step plan, then an agent carries out each step
```
> Where are the next summer olympics going to be hosted? What is the population of that country, squared?
The next Summer Olympics will be hosted in Los Angeles, United States. The population of the United States squared is approximately 1.16 × 10^17.
```

### [chat.py](chat.py)
A simple chat REPL with memory. Type `dumpchat` to see the conversation history, `exit` to quit
```
>  Why do dogs have black lips?
Dogs have black lips to help protect their skin from the sun's UV rays. The black pigment in their lips helps to absorb the sun's rays and prevent sunburn.
> And how many legs do they generally have?
Dogs generally have four legs

```

### [documentQA.py](documentQA.py)
Loads a text document (the 2020 State of the Union address) into Chroma, and lets you ask an LLM questions about it.
The embeddings are saved in `chroma_db/`, so they are only created (and paid for) on the first run; delete that folder to rebuild them.
```
> Summarize what Trump says
President Trump states that since he took office, the U.S. economy has improved, with 7 million new jobs created, and the country is thriving and highly respected again. He has taken action to combat human trafficking and secure the southern border, ending the practice of catch and release.
> Make a list of all his talking points
- Reviving the US economy
- Slashing job-killing regulations
- Enacting historic and record-setting tax cuts
- Fighting for fair and reciprocal trade agreements
- Creating 7 million new jobs
- Putting America first
- Protecting patients with pre-existing conditions
- Protecting Medicare and Social Security
- Requiring price transparency
- Replacing the disastrous NAFTA trade deal
```

### [flask_documentQA.py](flask_documentQA.py)
As above, but with a web UI at http://127.0.0.1:5000. I also added in a PDF about cats, so you can ask about cats too

![Screenshot](2023-08-17_17-59-46.png "Screenshot")
