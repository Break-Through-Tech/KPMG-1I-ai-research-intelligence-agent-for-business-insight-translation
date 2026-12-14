"""Serve the local recording demo without a Firebase session."""

import uvicorn

from api.auth import require_kpmg_user
from api.main import app


def demo_user() -> dict[str, str]:
    return {"uid": "local-demo"}


if __name__ == "__main__":
    app.dependency_overrides[require_kpmg_user] = demo_user
    uvicorn.run(app, host="127.0.0.1", port=8000, proxy_headers=False)
