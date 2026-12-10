from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL
from tools import calculator, wikipedia_search

if __name__ == '__main__':
    # LLMs are bad at maths, and would probably get this wrong; even the 3rd president or their DOB can be
    # wrong due to hallucinations. So we give the agent tools to look facts up and to do the sums.
    prompt = "When was the 3rd president of the USA born? What is that year cubed?"

    # We don't want it to get creative!
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

    # The agent loops: the LLM picks a tool, we run it, the result goes back to the LLM,
    # until the LLM has enough to answer
    agent = create_agent(llm, tools=[wikipedia_search, calculator])

    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})

    # Print every step: the question, each tool call and its result, then the final answer
    for message in result["messages"]:
        message.pretty_print()
