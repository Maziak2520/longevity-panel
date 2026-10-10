import json
import threading
import pytest
from pathlib import Path
from pipeline.scout.state import StateManager, PendingItem


def test_mark_downloaded_and_check(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.mark_downloaded("yt-abc123", "brian-johnson", "youtube", "https://yt.com/watch?v=abc")
    assert sm.is_downloaded("yt-abc123")
    assert not sm.is_downloaded("yt-xyz999")


def test_add_pending_and_pop(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.add_pending(PendingItem(
        source_id="yt-abc123",
        expert_id="brian-johnson",
        source_type="youtube",
        url="https://yt.com/watch?v=abc",
        title="Sleep Episode",
        published_date="2023-01-15",
    ))
    items = sm.pop_pending()
    assert len(items) == 1
    assert items[0].source_id == "yt-abc123"
    # Taking work is not an acknowledgment; interruption must leave it retryable.
    assert StateManager(tmp_path / "Index").pop_pending() == items
    sm.mark_downloaded("yt-abc123", "brian-johnson", "youtube", "https://yt.com/watch?v=abc")
    assert sm.pop_pending() == []
    assert StateManager(tmp_path / "Index").pop_pending() == []


def test_download_ack_interruption_does_not_duplicate_work(tmp_path, monkeypatch):
    index = tmp_path / "Index"
    state = StateManager(index)
    state.add_pending(make_item("yt-a"))
    state.add_pending(make_item("yt-b"))
    write = state._write_json
    def interrupt(path, data):
        if path.name == "pending.json":
            raise RuntimeError("synthetic interruption after durable download acknowledgment")
        write(path, data)
    monkeypatch.setattr(state, "_write_json", interrupt)
    with pytest.raises(RuntimeError):
        state.mark_downloaded("yt-a", "synthetic", "youtube", "https://invalid.example/a")
    resumed = StateManager(index)
    assert resumed.is_downloaded("yt-a")
    assert [item.source_id for item in resumed.pop_pending()] == ["yt-b"]


def test_add_failed(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.add_failed("yt-abc123", "network_error", "Connection timeout")
    failed = sm.load_failed()
    assert "yt-abc123" in failed
    assert failed["yt-abc123"]["reason"] == "network_error"


def test_state_persists_across_instances(tmp_path):
    idx = tmp_path / "Index"
    sm1 = StateManager(idx)
    sm1.mark_downloaded("yt-abc123", "brian-johnson", "youtube", "https://yt.com/watch?v=abc")
    sm2 = StateManager(idx)
    assert sm2.is_downloaded("yt-abc123")


def make_item(source_id: str) -> PendingItem:
    return PendingItem(
        source_id=source_id,
        expert_id="brian-johnson",
        source_type="youtube",
        url=f"https://yt.com/watch?v={source_id}",
        title="Episode",
        published_date="2023-01-15",
    )


def test_pop_pending_dedupes_duplicate_source_ids(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.add_pending(make_item("yt-a"))
    sm.add_pending(make_item("yt-a"))
    sm.add_pending(make_item("yt-b"))
    items = sm.pop_pending()
    assert [i.source_id for i in items] == ["yt-a", "yt-b"]
    assert len(json.loads((tmp_path / "Index/pending.json").read_text())) == 2


def test_pop_pending_skips_already_downloaded(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.mark_downloaded("yt-a", "brian-johnson", "youtube", "https://yt.com/watch?v=a")
    sm.add_pending(make_item("yt-a"))
    sm.add_pending(make_item("yt-b"))
    items = sm.pop_pending()
    assert [i.source_id for i in items] == ["yt-b"]


def test_known_source_ids_covers_all_states(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.mark_downloaded("yt-down", "brian-johnson", "youtube", "https://yt.com/watch?v=d")
    sm.add_pending(make_item("yt-pend"))
    sm.add_failed("yt-fail", "ingest_error", "no captions")
    assert sm.known_source_ids() == {"yt-down", "yt-pend", "yt-fail"}


def test_clear_failed_single_and_all(tmp_path):
    sm = StateManager(tmp_path / "Index")
    sm.add_failed("yt-a", "ingest_error", "x")
    sm.add_failed("yt-b", "ingest_error", "y")
    assert sm.clear_failed("yt-a") == 1
    assert sm.clear_failed("yt-missing") == 0
    assert list(sm.load_failed()) == ["yt-b"]
    assert sm.clear_failed() == 1
    assert sm.load_failed() == {}


@pytest.mark.parametrize("operation", ["download", "pending", "failed", "extract", "clear"])
def test_interleaved_transactions_preserve_completed_updates(tmp_path, monkeypatch, operation):
    a, b = StateManager(tmp_path / "Index"), StateManager(tmp_path / "Index")
    if operation == "extract":
        for sid in ("a", "b"):
            a.mark_downloaded(sid, "synthetic", "youtube", "https://invalid.example")
    if operation == "clear":
        for sid in ("a", "b"):
            a.add_failed(sid, "synthetic", "fixture")
    def update(state, sid):
        if operation == "download":
            state.mark_downloaded(sid, "synthetic", "youtube", "https://invalid.example")
        elif operation == "pending":
            state.add_pending(make_item(sid))
        elif operation == "failed":
            state.add_failed(sid, "synthetic", "fixture")
        elif operation == "extract":
            state.mark_extracted(sid)
        else:
            state.clear_failed(sid)
    loaded, done = threading.Event(), threading.Event()
    original = a._load_json
    first = True
    errors = []
    def interleave(path, default):
        nonlocal first
        value = original(path, default)
        if first:
            first = False
            loaded.set()
            done.wait(0.5)
        return value
    def writer_b():
        try:
            assert loaded.wait(2)
            update(b, "b")
        except Exception as exc:
            errors.append(type(exc).__name__)
        finally:
            done.set()
    monkeypatch.setattr(a, "_load_json", interleave)
    thread = threading.Thread(target=writer_b, daemon=True)
    thread.start()
    update(a, "a")
    thread.join(3)
    assert not thread.is_alive()
    assert errors == []
    if operation == "extract":
        assert a.unextracted_source_ids() == []
    elif operation == "clear":
        assert a.load_failed() == {}
    else:
        assert a.known_source_ids() == {"a", "b"}
