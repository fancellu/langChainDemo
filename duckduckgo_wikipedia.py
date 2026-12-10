from datetime import date

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL
from tools import web_search, wikipedia_search

if __name__ == '__main__':
    prompt = "Where are the next summer olympics going to be hosted? What is the population of that country?"

    # We don't want it to get creative!
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

    # Two tools: web search for current events, Wikipedia for background facts
    # The model only knows what was true when it was trained, so tell it today's date;
    # otherwise it may answer "next" with an event that has already happened
    agent = create_agent(llm, tools=[web_search, wikipedia_search],
                         system_prompt=f"Today's date is {date.today():%d %B %Y}.")

    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})

    for message in result["messages"]:
        message.pretty_print()
