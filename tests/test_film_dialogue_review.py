import json
import subprocess

import httpx
import pytest

from realizer import film_dialogue_review as dialogue


@pytest.mark.parametrize(
    "votes,expected",
    [
        (["A", "B"], "baseline"),
        (["B", "A"], "candidate"),
        (["A", "A"], "manual_review"),
        (["tie", "tie"], "manual_review"),
        (["neither", "neither"], "neither"),
        (["uncertain", "B"], "manual_review"),
    ],
)
def test_order(monkeypatch, tmp_path, votes, expected):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    files = [tmp_path / f"{i}.mp4" for i in range(2)]
    for f in files:
        f.touch()
    monkeypatch.setattr(
        dialogue, "proxy", lambda p: ({"text": p.stem, "videoMetadata": {"fps": 24}}, 2)
    )
    calls = []

    def send(request):
        parts = json.loads(request.content)["contents"][0]["parts"]
        calls.append([p["text"] for p in parts[:4]])
        vote = {
            "choice": votes[len(calls) - 1],
            "transcript": "一路平安",
            "evidence": "0.5秒",
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": json.dumps(vote)}]},
                    }
                ]
            },
        )

    result = dialogue.compare(*files, transport=httpx.MockTransport(send))
    assert result["decision"] == expected
    assert calls == [["A", "0", "B", "1"], ["A", "1", "B", "0"]]


@pytest.mark.parametrize("rate", [24, 25])
def test_proxy_has_audio_and_rejects_silent(tmp_path, rate):
    pytest.importorskip("cv2")
    source = tmp_path / "input.mp4"
    silent = tmp_path / "silent.mp4"
    exe = dialogue.ffmpeg_path()
    subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=128x128:rate={rate}",
            "-f",
            "lavfi",
            "-i",
            "sine",
            "-t",
            "1.0",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    part, duration = dialogue.proxy(source)
    assert duration == 1 and part["videoMetadata"] == {"fps": rate}
    import base64

    data = base64.b64decode(part["inlineData"]["data"])
    frames = subprocess.run(
        [exe, "-v", "error", "-i", "pipe:0", "-map", "0:v:0", "-f", "framemd5", "-"],
        input=data,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    assert len([row for row in frames if not row.startswith(b"#")]) == rate
    subprocess.run(
        [exe, "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-f", "null", "-"],
        input=data,
        check=True,
    )
    subprocess.run(
        [exe, "-v", "error", "-i", str(source), "-an", "-c:v", "copy", str(silent)],
        check=True,
    )
    with pytest.raises(ValueError):
        dialogue.proxy(silent)


@pytest.mark.parametrize("incomplete", [True, False])
def test_review_requires_complete_votes_and_same_line(
    monkeypatch, tmp_path, incomplete
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    a, b = tmp_path / "first.mp4", tmp_path / "second.mp4"
    a.touch()
    b.touch()
    monkeypatch.setattr(
        dialogue, "proxy", lambda p: ({"text": p.stem, "videoMetadata": {"fps": 24}}, 2)
    )

    def send(request):
        parts = json.loads(request.content)["contents"][0]["parts"]
        reverse = parts[1]["text"] == "second"
        vote = {
            "choice": "A" if reverse else "B",
            "transcript": "一路" if reverse else "一路平安",
            "evidence": "0.4秒",
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS"
                        if reverse and incomplete
                        else "STOP",
                        "content": {"parts": [{"text": json.dumps(vote)}]},
                    }
                ]
            },
        )

    transport = httpx.MockTransport(send)
    if incomplete:
        with pytest.raises(ValueError, match="Incomplete"):
            dialogue.compare(a, b, transport=transport)
    else:
        assert (
            dialogue.compare(a, b, transport=transport)["decision"] == "manual_review"
        )
