from policy_rag.shared.adapters.runtime import device_description, file_sha, tree_sha


def test_file_sha_changes_with_content(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"one")
    first = file_sha(path)
    path.write_bytes(b"two")
    assert file_sha(path) != first and len(first) == 12


def test_tree_sha_tracks_python_files_only(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("x = 1", encoding="utf-8")
    first = tree_sha(tmp_path)
    (tmp_path / "pkg" / "notes.txt").write_text("무시", encoding="utf-8")
    assert tree_sha(tmp_path) == first
    (tmp_path / "pkg" / "m.py").write_text("x = 2", encoding="utf-8")
    assert tree_sha(tmp_path) != first


def test_device_description_names_device_and_precision():
    description = device_description()
    assert description.startswith(("cuda", "cpu")) and ("fp16" in description or "fp32" in description)
