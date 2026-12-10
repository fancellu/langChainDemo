from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL

if __name__ == '__main__':
    # A high temperature makes the answers more varied (more "creative")
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.9)
    prompt = "What would be a good company name for a company that makes colorful socks? Reply with just the name."

    # batch() sends several prompts at once; here the same prompt twice, to show the variety
    for reply in llm.batch([prompt] * 2):
        print(reply.content)
