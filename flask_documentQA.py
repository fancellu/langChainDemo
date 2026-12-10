from functools import cache

from flask import Flask, jsonify, render_template, request

from rag import build_qa_chain, build_store, load_pdf, load_text

app = Flask(__name__)


@cache
def get_chain():
    # Built on the first request, so this works with both "python flask_documentQA.py" and "flask run"
    documents = (load_text("2020_state_of_the_union.txt", title="Donald Trump's 2020 State of the Union address")
                 + load_pdf("cats.pdf", title="'The Domestic Cat', a scientific book chapter"))
    store = build_store(documents, collection_name="2020_state_of_the_union_cats")
    return build_qa_chain(store)


@app.route("/")
def index():
    return render_template("index.html")


@app.route('/get_response', methods=['POST'])
def get_response():
    data = request.get_json(silent=True) or {}
    user_input = str(data.get('input', '')).strip()
    if not user_input:
        return jsonify({'error': 'Please type a question.'}), 400

    try:
        bot_response = get_chain().invoke(user_input)
    except Exception as e:
        app.logger.exception("Failed to answer %r", user_input)
        return jsonify({'error': f'Something went wrong: {e}'}), 500

    return jsonify({'reply': bot_response})


if __name__ == "__main__":
    get_chain()  # build the vector store up front, rather than on the first question
    app.run()
