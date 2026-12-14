import pytest

from youtube_listen_mcp import server


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?feature=share&v=dQw4w9WgXcQ&t=42",
    "https://youtu.be/dQw4w9WgXcQ?si=abc",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/live/dQw4w9WgXcQ",
    "  dQw4w9WgXcQ  ",
])
def test_video_id(url):
    assert server.video_id(url) == "dQw4w9WgXcQ"


def test_video_id_rejects_garbage():
    with pytest.raises(ValueError):
        server.video_id("https://example.com/not-a-video")


@pytest.mark.parametrize("raw, expected", [
    (None, None), ("", None),
    (90, 90.0), (1.5, 1.5), ("90", 90.0), ("90.5", 90.5),
    ("1:30", 90.0), ("01:02:03", 3723.0),
    ("1h2m3s", 3723.0), ("2m", 120.0), ("45s", 45.0), ("1H", 3600.0),
])
def test_parse_time(raw, expected):
    assert server.parse_time(raw) == expected


@pytest.mark.parametrize("bad", ["soon", "1x", "h"])
def test_parse_time_rejects_garbage(bad):
    with pytest.raises(ValueError):
        server.parse_time(bad)


def test_fmt():
    assert server.fmt(5) == "00:05"
    assert server.fmt(754.9) == "12:34"
    assert server.fmt(3723) == "1:02:03"


def test_lines_filters_to_time_window_and_squashes_whitespace():
    segs = [(0, 5, "intro"), (5, 10, "  hello\n  world "), (10, 15, "   "), (15, 20, "after")]
    assert server._lines(segs, 6, 12) == "[00:05] hello world"
    assert server._lines(segs, None, None).splitlines()[0] == "[00:00] intro"


def test_ydl_opts_enables_js_runtimes(monkeypatch):
    monkeypatch.delenv("YT_JS_RUNTIMES", raising=False)
    assert set(server.ydl_opts()["js_runtimes"]) == {"deno", "node"}
    monkeypatch.setenv("YT_JS_RUNTIMES", " quickjs , ")
    opts = server.ydl_opts(skip_download=True)
    assert opts["js_runtimes"] == {"quickjs": {}}
    assert opts["skip_download"] is True


def test_cache_key_depends_on_everything_that_changes_output():
    base = server.cache_key("abc", 10.0, 20.0, "small", None)
    assert base == server.cache_key("abc", 10.0, 20.0, "small", "")
    for other in [
        server.cache_key("abd", 10.0, 20.0, "small", None),
        server.cache_key("abc", 11.0, 20.0, "small", None),
        server.cache_key("abc", 10.0, None, "small", None),
        server.cache_key("abc", 10.0, 20.0, "large-v3", None),
        server.cache_key("abc", 10.0, 20.0, "small", "fi"),
    ]:
        assert other != base


def test_cache_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("YT_LISTEN_CACHE", str(tmp_path / "c"))
    assert server.cache_get("k") is None
    server.cache_put("k", {"text": "hi"})
    assert server.cache_get("k") == {"text": "hi"}
    assert not list((tmp_path / "c").glob("*.tmp"))


def test_cache_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("YT_LISTEN_CACHE", "off")
    assert server.cache_dir() is None
    server.cache_put("k", {"text": "hi"})
    assert server.cache_get("k") is None


def test_cache_ignores_corrupt_files(monkeypatch, tmp_path):
    monkeypatch.setenv("YT_LISTEN_CACHE", str(tmp_path))
    (tmp_path / "k.json").write_text("{not json")
    assert server.cache_get("k") is None


def test_transcribe_cache_hit_skips_download(monkeypatch, tmp_path):
    monkeypatch.setenv("YT_LISTEN_CACHE", str(tmp_path))
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    key = server.cache_key("dQw4w9WgXcQ", 60.0, None, "small", None)
    server.cache_put(key, {"text": "cached!"})

    def boom(*a, **k):
        raise AssertionError("should not download on a cache hit")
    monkeypatch.setattr(server, "_preload_cuda_libs", boom)
    assert server.transcribe("https://youtu.be/dQw4w9WgXcQ", start="1:00") == "cached!"


def test_whisper_model_is_loaded_once(monkeypatch):
    import sys, types

    loads = []

    class FakeModel:
        def __init__(self, name, device, compute_type):
            loads.append(name)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(server, "_models", {})
    a = server.whisper_model("tiny", "cpu", "int8")
    b = server.whisper_model("tiny", "cpu", "int8")
    c = server.whisper_model("base", "cpu", "int8")
    assert a is b and a is not c
    assert loads == ["tiny", "base"]


def test_all_tools_are_annotated_read_only():
    import asyncio

    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == {
        "video_info", "list_transcripts", "get_transcript", "transcribe", "screenshots"}
    for t in tools:
        assert t.annotations and t.annotations.read_only_hint, t.name
