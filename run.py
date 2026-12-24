import os
import platform


def configure_tensorflow_runtime():

    if platform.system() == "Windows":

        os.environ.setdefault(
            "TF_ENABLE_ONEDNN_OPTS",
            "0"
        )

        os.environ.setdefault(
            "TF_NUM_INTRAOP_THREADS",
            str(min(8, os.cpu_count() or 1))
        )

        os.environ.setdefault(
            "TF_NUM_INTEROP_THREADS",
            "1"
        )


def main():

    configure_tensorflow_runtime()

    import uvicorn

    host = os.getenv(
        "MORPHOTRIAD_HOST",
        "127.0.0.1"
    )

    port = int(
        os.getenv("MORPHOTRIAD_PORT", "8000")
    )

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