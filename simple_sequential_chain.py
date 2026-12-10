from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL

if __name__ == '__main__':
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.9)

    name_prompt = PromptTemplate.from_template(
        "What is a good name for a company that makes {product}? Reply with just the name.")
    name_chain = name_prompt | llm | StrOutputParser()

    slogan_prompt = PromptTemplate.from_template(
        "Write a catch phrase for the following company: {company_name}. Reply with just the catch phrase.")
    slogan_chain = slogan_prompt | llm | StrOutputParser()

    # Chains join together like anything else: the first chain's output (a name) becomes
    # the {company_name} input of the second chain
    chain = name_chain | (lambda name: {"company_name": name}) | slogan_chain

    print(chain.invoke({"product": "Gaming mice"}))
