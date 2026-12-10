from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL

if __name__ == '__main__':
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.9)

    # A chain = prompt template -> LLM -> output parser, joined together with |
    template = ("You are a naming consultant for new companies. "
                "What is a good name for a company that makes {product}? Reply with just the name.")
    prompt = PromptTemplate.from_template(template)

    # StrOutputParser turns the chat model's reply message into a plain string
    chain = prompt | llm | StrOutputParser()

    print(chain.invoke({"product": "colorful socks"}))

    print(chain.invoke({"product": "Digital pianos"}))

    # A template can have several variables
    template2 = ("You are a naming consultant for new companies. "
                 "What is a good name for a {company} that makes {product}? Reply with just the name.")
    prompt2 = PromptTemplate.from_template(template2)

    chain2 = prompt2 | llm | StrOutputParser()

    print(chain2.invoke({"company": "AI Startup", "product": "large language models"}))
