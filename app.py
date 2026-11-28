from flask import Flask, jsonify, request

from lib.model_client import ModelClientError
from lib.rag_service import answer_question
from lib.response_formatter import format_error_response
from lib.retrieval import RetrievalError
from lib.validation import validate_question_payload


def create_app():
    """Create the Flask RAG API application."""

    app = Flask(__name__)

    @app.post("/api/ask")
    def ask():
        payload = request.get_json(silent=True)

        question, error = validate_question_payload(payload)

        if error is not None:
            return jsonify(error), 400

        try:
            result = answer_question(question)

        except ModelClientError as exc:
            return jsonify(
                format_error_response(
                    "model_service_error",
                    str(exc)
                )
            ), 502

        except RetrievalError as exc:
            return jsonify(
                format_error_response(
                    "retrieval_service_error",
                    str(exc)
                )
            ), 503

        return jsonify(result), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False)
