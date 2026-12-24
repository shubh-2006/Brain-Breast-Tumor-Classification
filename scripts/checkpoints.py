"""Manage the exact evaluated-v1 checkpoint bundle without loading TensorFlow.

Run from the repository root: python -m scripts.checkpoints --help
Hugging Face operations use the active local login; no tokens are accepted
as command-line arguments or stored in the project.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from hashlib import file_digest
from pathlib import Path

from backend.models.registry import EVALUATED_REGISTRY, MANIFEST_PATH

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "Artifacts" / "evaluated-v1"
SUMMARY_PATH = ROOT / "backend" / "research-summary.json"
CARD_PATH = ROOT / "docs" / "model-card.md"
METADATA = {
    "deployment-manifest.json": MANIFEST_PATH,
    "research-summary.json": SUMMARY_PATH,
}


def check_revision(revision: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Use a full 40-character Hugging Face commit SHA.")
    return revision.lower()


def verify_checkpoint(path: Path, spec) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != spec.size_bytes:
        raise ValueError(f"Checkpoint size mismatch: {path.name}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != spec.sha256:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path.name}")


def read_metadata(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_metadata() -> None:
    manifest = read_metadata(MANIFEST_PATH)
    summary = read_metadata(SUMMARY_PATH)
    if summary["deployment"] != manifest:
        raise ValueError("Tracked research evidence and deployment manifest disagree.")
    if summary["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Tracked split manifest fingerprints disagree.")


def verify_local(directory: Path = DEFAULT_DIR) -> None:
    verify_metadata()
    for spec in EVALUATED_REGISTRY.values():
        verify_checkpoint(directory / spec.filename, spec)
        print(f"[VERIFIED] {spec.filename}")
    print(f"All {len(EVALUATED_REGISTRY)} evaluated checkpoints match the tracked manifest.")


def remote_paths(repo_id: str, revision: str, *, force=False, downloader=None):
    """Verify remote metadata and all five checkpoint bytes before installation."""
    revision = check_revision(revision)
    verify_metadata()
    if downloader is None:
        from huggingface_hub import hf_hub_download

        downloader = hf_hub_download

    def fetch(filename):
        return Path(downloader(
            repo_id=repo_id,
            repo_type="model",
            filename=filename,
            revision=revision,
            force_download=force,
        ))

    for name, local_path in METADATA.items():
        remote = fetch(name)
        if read_metadata(remote) != read_metadata(local_path):
            raise ValueError(f"Remote metadata does not match tracked {name}.")

    paths = {}
    for spec in EVALUATED_REGISTRY.values():
        path = fetch(spec.filename)
        verify_checkpoint(path, spec)
        paths[spec.filename] = path
        print(f"[REMOTE VERIFIED] {spec.filename}")
    return paths


def copy_new_checkpoint(source: Path, target: Path, spec) -> None:
    """Never overwrite an existing path; clean up only a partial file we created."""
    created = False
    try:
        with source.open("rb") as src, target.open("xb") as dst:
            created = True
            shutil.copyfileobj(src, dst)
        verify_checkpoint(target, spec)
    except BaseException:
        if created:
            target.unlink(missing_ok=True)
        raise


def download_release(repo_id, revision, directory=DEFAULT_DIR, *, downloader=None):
    directory = Path(directory)
    check_revision(revision)
    # Reject invalid existing files rather than silently overwriting them.
    for spec in EVALUATED_REGISTRY.values():
        target = directory / spec.filename
        if target.exists() or target.is_symlink():
            verify_checkpoint(target, spec)

    paths = remote_paths(repo_id, revision, downloader=downloader)
    directory.mkdir(parents=True, exist_ok=True)
    for spec in EVALUATED_REGISTRY.values():
        target = directory / spec.filename
        if target.exists() or target.is_symlink():
            verify_checkpoint(target, spec)
            print(f"[KEPT] {spec.filename}")
            continue
        copy_new_checkpoint(paths[spec.filename], target, spec)
        print(f"[INSTALLED] {spec.filename}")

    verify_local(directory)


def upload_release(repo_id, directory=DEFAULT_DIR, *, api=None, operation=None,
                   downloader=None):
    """Upload only the release allowlist to an explicitly chosen empty private repo."""
    directory = Path(directory)
    verify_local(directory)
    if not CARD_PATH.is_file():
        raise FileNotFoundError(CARD_PATH)
    if api is None or operation is None:
        from huggingface_hub import HfApi, CommitOperationAdd

        api = api if api is not None else HfApi()
        operation = operation if operation is not None else CommitOperationAdd

    info = api.repo_info(repo_id=repo_id, repo_type="model", revision="main", token=True)
    if not info.private:
        raise ValueError("Upload requires a dedicated private model repository.")
    parent = check_revision(info.sha)
    files = set(api.list_repo_files(
        repo_id=repo_id, repo_type="model", revision=parent, token=True
    ))
    if files - {".gitattributes", "README.md"}:
        raise ValueError("Repository is not empty; refusing to overwrite existing artifacts.")

    # No wildcard/directory upload: no scans, masks, notebooks, logs or credentials.
    sources = {spec.filename: directory / spec.filename
               for spec in EVALUATED_REGISTRY.values()}
    sources.update(METADATA)
    sources["README.md"] = CARD_PATH
    operations = [operation(path_in_repo=name, path_or_fileobj=str(path))
                  for name, path in sources.items()]
    result = api.create_commit(
        repo_id=repo_id, repo_type="model", revision="main",
        parent_commit=parent, operations=operations, token=True,
        commit_message="Publish verified MorphoTriad evaluated-v1 checkpoints",
    )
    revision = check_revision(result.oid)
    print(f"[UPLOADED] {repo_id}\nHF_REVISION={revision}", flush=True)
    # Force a download to validate actual hosted bytes, not the source files.
    remote_paths(repo_id, revision, force=True, downloader=downloader)
    print("Remote round-trip verification passed.")
    return revision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("verify", help="Verify locally installed weights.")
    local.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    upload = commands.add_parser("upload", help="Upload to an empty private model repo.")
    upload.add_argument("--repo-id", required=True)
    upload.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    for name, help_text in (
        ("download", "Fetch a pinned release without overwriting weights."),
        ("verify-remote", "Download and verify a pinned Hub release without installing."),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--repo-id", required=True)
        sub.add_argument("--revision", required=True)
        if name == "download":
            sub.add_argument("--directory", type=Path, default=DEFAULT_DIR)

    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            verify_local(args.directory)
        elif args.command == "upload":
            upload_release(args.repo_id, args.directory)
        elif args.command == "download":
            download_release(args.repo_id, args.revision, args.directory)
        else:
            remote_paths(args.repo_id, args.revision, force=True)
            print("Remote verification passed.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Checkpoint operation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Hub exceptions can include request details: avoid dumping a traceback/token.
        print(f"Checkpoint operation failed ({type(exc).__name__}). "
              "Check the repository ID, login, permissions, connection and revision.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
