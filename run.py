import os
import uvicorn


def main():

    host = os.getenv("MORPHOTRIAD_HOST", "127.0.0.1")
    port = int(os.getenv("MORPHOTRIAD_PORT", "8000"))

    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        reload=False,
        workers=1,
        log_level="info"
    )


if __name__ == "__main__":
    main()
