import errno
import os

import pytest

from radgraph.allennlp.common import file_utils
from radgraph.allennlp.data import Vocabulary


@pytest.fixture
def vocab_dir(tmp_path):
    vocab = Vocabulary()
    vocab.add_tokens_to_namespace(["pleural", "effusion"], "tokens")
    vocab.add_token_to_namespace("OBS-DP", "ner_labels")
    directory = tmp_path / "vocabulary"
    vocab.save_to_files(str(directory))
    (directory / ".lock").unlink(missing_ok=True)
    return directory


def fail_to_lock_with(monkeypatch, code):
    def acquire(self, *args, **kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(file_utils.FileLock, "acquire", acquire)


def assert_loads(directory):
    vocab = Vocabulary.from_files(str(directory))
    assert vocab.get_token_index("effusion", "tokens") == 3
    assert vocab.get_token_index("OBS-DP", "ner_labels") == 0


def test_load_from_writable_directory(vocab_dir):
    assert_loads(vocab_dir)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs directory permissions to be enforced",
)
def test_load_from_directory_without_write_permission(vocab_dir):
    vocab_dir.chmod(0o555)
    try:
        assert_loads(vocab_dir)
    finally:
        vocab_dir.chmod(0o755)


@pytest.mark.parametrize("code", [errno.EROFS, errno.EACCES, errno.EPERM])
def test_load_when_lock_is_not_writable(vocab_dir, monkeypatch, code):
    fail_to_lock_with(monkeypatch, code)
    assert_loads(vocab_dir)


def test_unrelated_lock_errors_are_raised(vocab_dir, monkeypatch):
    fail_to_lock_with(monkeypatch, errno.ENOSPC)
    with pytest.raises(OSError) as exc_info:
        Vocabulary.from_files(str(vocab_dir))
    assert exc_info.value.errno == errno.ENOSPC


def test_save_still_requires_the_lock(tmp_path, monkeypatch):
    fail_to_lock_with(monkeypatch, errno.EROFS)
    with pytest.raises(OSError):
        Vocabulary().save_to_files(str(tmp_path / "vocabulary"))
