from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from config import HF_MODEL

if __name__ == '__main__':
    # Runs the model on Hugging Face's servers (Inference Providers), using HUGGINGFACEHUB_API_TOKEN.
    # Any chat model that Hugging Face serves will do, e.g. https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
    endpoint = HuggingFaceEndpoint(repo_id=HF_MODEL, temperature=0.1, max_new_tokens=128)
    llm = ChatHuggingFace(llm=endpoint)

    prompt = "Translate English to German: How old are you? Reply with only the translation."

    # Same call as with OpenAI: the wrapper hides the differences between providers
    print(llm.invoke(prompt).content)
