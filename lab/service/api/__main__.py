"""Start the local service: python -m service.api  (from the lab directory). Binds to 127.0.0.1 unless FOULPRAISAL_HOST says otherwise."""
import uvicorn

from .app import create_app
from .store import load_settings

if __name__ == "__main__":
    s = load_settings()
    uvicorn.run(create_app(s), host=s.host, port=s.port, log_level="info")
