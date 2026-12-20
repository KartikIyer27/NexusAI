import requests


API_BASE_URL = "http://127.0.0.1:8000"


class APIError(Exception):

    def __init__(self, message, status_code=None):

        super().__init__(message)
        self.status_code = status_code


def request(method, endpoint, timeout=30, **kwargs):

    try:

        response = requests.request(
            method=method,
            url=f"{API_BASE_URL}{endpoint}",
            timeout=timeout,
            **kwargs,
        )

    except requests.exceptions.ConnectionError as exc:

        raise APIError(
            "Cannot connect to the FastAPI backend."
        ) from exc

    except requests.exceptions.Timeout as exc:

        raise APIError(
            "The request timed out. Check the backend "
            "before submitting again."
        ) from exc

    except requests.exceptions.RequestException as exc:

        raise APIError(str(exc)) from exc

    if not response.ok:

        try:

            detail = response.json().get(
                "detail",
                response.text,
            )

        except ValueError:

            detail = response.text

        raise APIError(
            str(detail),
            response.status_code,
        )

    return response.json()


def list_documents():

    result = request(
        "GET",
        "/documents/",
    )

    return result["documents"]


def upload_document(uploaded_file):

    return request(
        "POST",
        "/documents/upload",
        timeout=300,
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
                or "application/octet-stream",
            )
        },
    )


def get_conversation(document_id):

    result = request(
        "GET",
        f"/documents/{document_id}/conversation",
    )

    return result["messages"]


def clear_conversation(document_id):

    return request(
        "DELETE",
        f"/documents/{document_id}/conversation",
    )


def delete_document(document_id):

    return request(
        "DELETE",
        f"/documents/{document_id}",
    )


def get_suggestions(document_id):

    try:

        return request(
            "GET",
            f"/documents/{document_id}/suggestions",
        )

    except APIError as exc:

        if exc.status_code == 404:
            return None

        raise


def generate_suggestions(document_id):

    return request(
        "POST",
        f"/documents/{document_id}/suggestions",
    )


def ask_question(
    document_id,
    query,
    top_k=5,
):

    return request(
        "POST",
        "/generation/answer",
        timeout=180,
        json={
            "document_id": document_id,
            "query": query,
            "top_k": top_k,
            "persist_history": True,
        },
    )


def execute_agent(
    query,
    document_ids,
    intent=None,
    top_k=5,
    history=None,
    persist_history=True,
):

    return request(
        "POST",
        "/generation/agent",
        timeout=180,
        json={
            "query": query,
            "document_ids": document_ids,
            "intent": intent,
            "top_k": top_k,
            "history": history or [],
            "persist_history": persist_history,
        },
    )