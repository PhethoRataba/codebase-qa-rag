"""
Golden evaluation set for retrieval testing against the psf/requests library.

Each entry contains:
- question: Natural language question a developer might ask
- expected_file: The file path (relative to requests/) that should be retrieved
- expected_symbol: The function or class name that should appear in top results
- description: Brief note on what the correct answer covers

Used to evaluate whether the RAG pipeline retrieves the right code chunks.
"""

GOLDEN_SET = [
    {
        "question": "How does session handling work?",
        "expected_file": "requests/sessions.py",
        "expected_symbol": "Session",
        "description": "The Session class manages cookies, auth, and connection pooling across requests.",
    },
    {
        "question": "How are HTTP redirects followed?",
        "expected_file": "requests/sessions.py",
        "expected_symbol": "resolve_redirects",
        "description": "Generator that follows redirect chains, handling status codes 301/302/303/307/308.",
    },
    {
        "question": "How is SSL certificate verification handled?",
        "expected_file": "requests/adapters.py",
        "expected_symbol": "send",
        "description": "The HTTPAdapter.send() method passes verify param to urllib3 for cert validation.",
    },
    {
        "question": "How are request bodies prepared and encoded?",
        "expected_file": "requests/models.py",
        "expected_symbol": "PreparedRequest.prepare_body",
        "description": "Handles encoding of data, files, and JSON into the request body.",
    },
    {
        "question": "How does the library handle cookies between requests?",
        "expected_file": "requests/cookies.py",
        "expected_symbol": "RequestsCookieJar",
        "description": "A cookielib.CookieJar wrapper that provides a dict-like interface for cookies.",
    },
    {
        "question": "How are response objects created from urllib3 responses?",
        "expected_file": "requests/models.py",
        "expected_symbol": "Response",
        "description": "The Response class wraps urllib3 responses with content decoding, JSON parsing, etc.",
    },
    {
        "question": "How does authentication work in requests?",
        "expected_file": "requests/auth.py",
        "expected_symbol": "HTTPBasicAuth",
        "description": "Auth handlers implement __call__ to modify requests with credentials.",
    },
    {
        "question": "How are HTTP exceptions and error codes raised?",
        "expected_file": "requests/exceptions.py",
        "expected_symbol": "HTTPError",
        "description": "Exception hierarchy for connection errors, timeouts, and HTTP error responses.",
    },
    {
        "question": "How does the library determine response text encoding?",
        "expected_file": "requests/utils.py",
        "expected_symbol": "get_encoding_from_headers",
        "description": "Parses Content-Type header to extract charset, falls back to chardet detection.",
    },
    {
        "question": "How are URL parameters merged and encoded?",
        "expected_file": "requests/models.py",
        "expected_symbol": "PreparedRequest.prepare_url",
        "description": "Merges params dict into the URL query string with proper encoding.",
    },
    {
        "question": "How does connection pooling and adapter mounting work?",
        "expected_file": "requests/adapters.py",
        "expected_symbol": "HTTPAdapter",
        "description": "HTTPAdapter wraps urllib3 PoolManager for connection reuse and retry logic.",
    },
    {
        "question": "How are multipart file uploads encoded?",
        "expected_file": "requests/utils.py",
        "expected_symbol": "to_key_val_list",
        "description": "Files are prepared via urllib3's encode_multipart_formdata with proper MIME types.",
    },
    {
        "question": "How does requests handle proxy configuration?",
        "expected_file": "requests/utils.py",
        "expected_symbol": "get_environ_proxies",
        "description": "Reads proxy settings from environment variables and merges with explicit config.",
    },
    {
        "question": "What happens when response.raise_for_status() is called?",
        "expected_file": "requests/models.py",
        "expected_symbol": "Response.raise_for_status",
        "description": "Raises HTTPError if the response status code indicates a client/server error.",
    },
    {
        "question": "How are request hooks implemented and dispatched?",
        "expected_file": "requests/hooks.py",
        "expected_symbol": "dispatch_hook",
        "description": "Hooks are callbacks registered on events (e.g. 'response') and called after the request.",
    },
]


def get_golden_set():
    """Return the golden evaluation set."""
    return GOLDEN_SET


if __name__ == "__main__":
    print(f"Golden set contains {len(GOLDEN_SET)} evaluation entries.\n")
    for i, entry in enumerate(GOLDEN_SET, 1):
        print(f"{i:2d}. Q: {entry['question']}")
        print(f"    Expected: {entry['expected_file']} -> {entry['expected_symbol']}")
        print()
