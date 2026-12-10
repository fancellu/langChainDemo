from rag import build_qa_chain, build_store, load_text

if __name__ == '__main__':
    documents = load_text("2020_state_of_the_union.txt", title="Donald Trump's 2020 State of the Union address")

    # Splits the document into chunks, embeds them and stores them in Chroma (first run only)
    store = build_store(documents, collection_name="2020_state_of_the_union")

    chain = build_qa_chain(store)

    print('Ask about the 2020 State of the Union address. Type "exit" to quit.')
    while True:
        my_input = input("> ")
        if my_input == "exit":
            break
        print(chain.invoke(my_input))
