from datetime import date

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config import OPENAI_MODEL
from tools import calculator, web_search, wikipedia_search


class Plan(BaseModel):
    steps: list[str] = Field(description="The steps to take, in order. Each step is a single action.")


if __name__ == '__main__':
    # Plan-and-execute: first make a plan, then have an agent carry out the steps one at a time.
    # This helps with multi-part questions, where a single agent tends to lose track.
    prompt = "Where are the next summer olympics going to be hosted? What is the population of that country, squared?"

    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

    # 1. The planner: with_structured_output makes the LLM reply with a Plan object, not free text
    planner = llm.with_structured_output(Plan)
    plan = planner.invoke(f"Make a short step-by-step plan to answer this question. "
                          f"Do not answer it yet.\n\nQuestion: {prompt}")
    print("Plan:")
    for number, step in enumerate(plan.steps, start=1):
        print(f"  {number}. {step}")

    # 2. The executor: an agent with tools, given one step at a time plus the results so far
    executor = create_agent(llm, tools=[web_search, wikipedia_search, calculator],
                            system_prompt=f"Today's date is {date.today():%d %B %Y}.")
    done = ""
    for number, step in enumerate(plan.steps, start=1):
        task = (f"Overall question: {prompt}\n\nSteps done so far:\n{done or 'none'}\n\n"
                f"Now do only this step and report the result: {step}")
        result = executor.invoke({"messages": [{"role": "user", "content": task}]})
        answer = result["messages"][-1].content
        print(f"\nStep {number}: {step}\n{answer}")
        done += f"Step {number}: {step}\nResult: {answer}\n"

    # 3. Combine the step results into the final answer
    final = llm.invoke(f"Question: {prompt}\n\nWork done:\n{done}\nGive a short final answer to the question.")
    print(f"\nFinal answer: {final.content}")
