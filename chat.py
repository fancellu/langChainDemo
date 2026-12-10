from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from config import OPENAI_MODEL

if __name__ == '__main__':
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)

    # The model itself remembers nothing between calls, so the prompt has a slot
    # where the conversation so far gets inserted on every turn
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a friendly, concise assistant."),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])
    chain = prompt | llm | StrOutputParser()

    # The memory: a running list of everything said so far
    history = InMemoryChatMessageHistory()

    print('Type "exit" to quit, or "dumpchat" to see the conversation history.')
    while True:
        my_input = input("Human: ")
        if my_input == "exit":
            break
        if my_input == "dumpchat":
            for m in history.messages:
                print(m.pretty_repr())
            continue
        # Load: send the history along with the new question
        ai_reply = chain.invoke({"history": history.messages, "input": my_input})
        # Save: record both sides, so the next turn can see them
        history.add_user_message(my_input)
        history.add_ai_message(ai_reply)
        print(f"AI: {ai_reply}")
