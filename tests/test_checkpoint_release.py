"""Offline release-management tests; no model weights, TensorFlow or Hub needed."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import checkpoints as cp

REVISION = "a" * 40
PARENT = "b" * 40
REPO = "owner/new-release"


class CheckpointReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.dest = self.root / "destination"
        self.remote = self.root / "remote"
        self.remote.mkdir()
        self.specs = {}
        for name, data in (("one", b"model-one"), ("two", b"model-two")):
            filename = name + ".keras"
            self.specs[name] = SimpleNamespace(
                filename=filename, size_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest()
            )
            (self.source / filename).write_bytes(data)
            (self.remote / filename).write_bytes(data)
        manifest = {"manifest_sha256": "split-fingerprint"}
        summary = {"manifest_sha256": "split-fingerprint", "deployment": manifest}
        self.metadata = {}
        for filename, obj in (("deployment-manifest.json", manifest),
                              ("research-summary.json", summary)):
            path = self.source / filename
            path.write_text(json.dumps(obj), encoding="utf-8")
            (self.remote / filename).write_bytes(path.read_bytes())
            self.metadata[filename] = path
        card = self.root / "model-card.md"
        card.write_text("# Model card\n", encoding="utf-8")
        patcher = patch.multiple(
            cp, EVALUATED_REGISTRY=self.specs,
            METADATA=self.metadata, MANIFEST_PATH=self.metadata["deployment-manifest.json"],
            SUMMARY_PATH=self.metadata["research-summary.json"], CARD_PATH=card
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fetch = Mock(side_effect=lambda **kw: str(self.remote / kw["filename"]))
        self.api = Mock()
        self.api.repo_info.return_value = SimpleNamespace(private=True, sha=PARENT)
        self.api.list_repo_files.return_value = [".gitattributes", "README.md"]
        self.api.create_commit.return_value = SimpleNamespace(oid=REVISION)
        self.operation = Mock(side_effect=lambda **kw: kw)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_full_revision_required(self):
        for invalid in ("main", "a" * 7, "z" * 40, "a" * 41):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    cp.check_revision(invalid)
        self.assertEqual(cp.check_revision("A" * 40), REVISION)

    def test_valid_local_bundle(self):
        cp.verify_local(self.source)

    def test_bad_local_size(self):
        (self.source / "one.keras").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            cp.verify_local(self.source)

    def test_bad_local_hash(self):
        (self.source / "one.keras").write_bytes(b"model-BAD")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            cp.verify_local(self.source)

    def test_download_pins_every_request(self):
        cp.download_release(REPO, REVISION, self.dest, downloader=self.fetch)
        cp.verify_local(self.dest)
        self.assertEqual(self.fetch.call_count, 4)
        for call in self.fetch.call_args_list:
            self.assertEqual(call.kwargs["revision"], REVISION)
            self.assertEqual(call.kwargs["repo_type"], "model")
            self.assertEqual(call.kwargs["repo_id"], REPO)

    def test_invalid_existing_file_never_overwritten(self):
        self.dest.mkdir()
        path = self.dest / "one.keras"
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            cp.download_release(REPO, REVISION, self.dest, downloader=self.fetch)
        self.assertEqual(path.read_bytes(), b"bad")
        self.fetch.assert_not_called()

    def test_matching_file_is_kept(self):
        self.dest.mkdir()
        path = self.dest / "one.keras"
        path.write_bytes((self.source / "one.keras").read_bytes())
        before = path.stat().st_mtime_ns
        cp.download_release(REPO, REVISION, self.dest, downloader=self.fetch)
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_remote_metadata_mismatch_stops_install(self):
        (self.remote / "research-summary.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Remote metadata"):
            cp.download_release(REPO, REVISION, self.dest, downloader=self.fetch)
        self.assertFalse(self.dest.exists())

    def test_corrupt_remote_weights_stop_install(self):
        (self.remote / "two.keras").write_bytes(b"model-BAD")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            cp.download_release(REPO, REVISION, self.dest, downloader=self.fetch)
        self.assertFalse(self.dest.exists())

    def test_upload_refuses_public_repo(self):
        self.api.repo_info.return_value.private = False
        with self.assertRaisesRegex(ValueError, "private"):
            cp.upload_release(REPO, self.source, api=self.api,
                              operation=self.operation, downloader=self.fetch)
        self.api.create_commit.assert_not_called()

    def test_upload_refuses_nonempty_repo(self):
        self.api.list_repo_files.return_value.append("old-model.keras")
        with self.assertRaisesRegex(ValueError, "not empty"):
            cp.upload_release(REPO, self.source, api=self.api,
                              operation=self.operation, downloader=self.fetch)
        self.api.create_commit.assert_not_called()

    def test_upload_allowlist_parent_and_round_trip(self):
        (self.source / "unrelated.txt").write_text("never upload")
        result = cp.upload_release(REPO, self.source, api=self.api,
                                   operation=self.operation, downloader=self.fetch)
        self.assertEqual(result, REVISION)
        kwargs = self.api.create_commit.call_args.kwargs
        self.assertEqual(kwargs["parent_commit"], PARENT)
        self.assertTrue(kwargs["token"])
        self.assertEqual({op["path_in_repo"] for op in kwargs["operations"]},
                         {"one.keras", "two.keras", "deployment-manifest.json",
                          "research-summary.json", "README.md"})
        for call in self.fetch.call_args_list:
            self.assertEqual(call.kwargs["revision"], REVISION)
            self.assertTrue(call.kwargs["force_download"])
