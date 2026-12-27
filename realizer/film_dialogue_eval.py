"""Offline English line check for a solo speaker, separate from lip timing."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .media import MediaError, ffmpeg_path


def recognizer(folder):
    import sherpa_onnx as so

    files = {
        "tokens": "tokens.txt",
        "encoder": "encoder-epoch-99-avg-1.int8.onnx",
        "decoder": "decoder-epoch-99-avg-1.onnx",
        "joiner": "joiner-epoch-99-avg-1.int8.onnx",
    }
    for name in files.values():
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    return so.OfflineRecognizer.from_transducer(
        **{k: str(folder / v) for k, v in files.items()}, num_threads=2
    )


def compare_words(expected, heard):
    def words(text):
        return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'"))

    a, b = words(expected), words(heard)
    if not a or re.search(r"[^a-zA-Z\s.,!?;:'’\"\-]", expected):
        raise ValueError("provide the exact English words, spelling out numbers")
    previous = list(range(len(b) + 1))
    for i, target in enumerate(a, 1):
        current = [i]
        for j, word in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1, current[-1] + 1, previous[j - 1] + (target != word)
                )
            )
        previous = current
    return {
        "expected": expected,
        "heard": heard,
        "word_error_rate": round(previous[-1] / len(a), 4),
        "status": "matched" if not previous[-1] else "review",
    }


def check(video, expected, reader):
    result = subprocess.run(
        [
            ffmpeg_path(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode or not result.stdout:
        raise MediaError("cannot decode dialogue")
    stream = reader.create_stream()
    stream.accept_waveform(16000, np.frombuffer(result.stdout, dtype="<f4"))
    reader.decode_stream(stream)
    return compare_words(expected, stream.result.text.strip())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("videos", nargs="+", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--line", required=True)
    args = cli.parse_args()
    reader = recognizer(args.model)
    print(
        json.dumps({str(v): check(v, args.line, reader) for v in args.videos}, indent=2)
    )


if __name__ == "__main__":
    main()
