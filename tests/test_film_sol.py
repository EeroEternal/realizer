import shutil
import subprocess as sp

import pytest

from realizer.film_sol import framing, probe, refine


def test_sol_preserves_shot_framing():
    assert framing((640, 384), "768p") == (
        (672, 384),
        (640, 384),
        (1344, 768),
        (1280, 768),
        (1280, 768),
    )
    assert framing((640, 384), "2k")[-1] == (2400, 1440)
    assert framing((1280, 720), "2k")[-1] == (2560, 1440)
    assert framing((1344, 768), "2k")[-1] == (2520, 1440)
    with pytest.raises(ValueError):
        framing((640, 384), "4k")


def test_sol_rejects_invalid_cp_before_launch(tmp_path):
    for devices in ("0,0", "0,1,2", "0,01,1,3", "-1", ""):
        with pytest.raises(ValueError, match="GPU"):
            refine(
                tmp_path / "missing.mp4",
                tmp_path / "out.mp4",
                tmp_path,
                tmp_path,
                devices,
            )


requires_tools = pytest.mark.skipif(
    not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")), reason="needs FFmpeg"
)


def make_shot(path, count=124, rate=24, audio=None):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=160x96:r={rate}:duration={count / rate:.8f}",
    ]
    if audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=48000:cl=stereo:d={audio}",
            "-c:a",
            "aac",
        ]
    sp.run(
        [
            *cmd,
            "-frames:v",
            str(count),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(path),
        ],
        check=True,
    )


@requires_tools
@pytest.mark.parametrize("audio,count", [(None, 113), (2, 124)])
def test_sol_mux_preserves_all_frames(tmp_path, audio, count):
    source = tmp_path / "input shot.mp4"
    make_shot(source, count=count, audio=audio)
    (tmp_path / "config.json").write_text("{}")
    # Test double for the upstream CLI. Only scale the silent draft.
    (tmp_path / "infer.py").write_text("""
import subprocess as sp, sys
args = sys.argv
def arg(name):
    return args[args.index(name)+1]
assert arg("--sampler")=="up3" and arg("--lq")=="384"
assert arg("--attention")=="native"
if "--save-latent" in args:
    from pathlib import Path
    assert arg("--vae-engine")=="ref" and arg("--vae")=="fast"
    Path(arg("--output")).with_suffix(".latent.pt").write_bytes(b"IC")
else:
    assert "--vae-engine" not in args
assert not sp.check_output(["ffprobe","-v","error","-select_streams","a","-show_streams",arg("--input")])
sp.run(["ffmpeg","-v","error","-i",arg("--input"),"-vf","scale=1344:768","-c:v","libx264","-preset","ultrafast",arg("--output")],check=True)
""")
    out = tmp_path / "result.mp4"
    options = {"save_latent": True, "vae": "fast", "vae_engine": "ref"} if audio else {}
    report = refine(source, out, tmp_path, tmp_path, resolution="768p", **options)
    latent = out.with_suffix(".latent.pt")
    if audio:
        assert report["latent"] == str(latent) and latent.read_bytes() == b"IC"
    else:
        assert "latent" not in report and not latent.exists()
    assert report["frames"] == count
    assert report["audio"] == bool(audio)
    size, n, _, track = probe(out)
    assert size == (1280, 768) and n == count
    if audio:
        assert float(track["duration"]) == pytest.approx(count / 24, abs=1 / 24)
    with pytest.raises(FileExistsError):
        refine(source, out, tmp_path, tmp_path)


@requires_tools
@pytest.mark.parametrize("count,rate", [(111, 24), (125, 24), (120, 25)])
def test_sol_refuses_implicit_temporal_truncation(tmp_path, count, rate):
    p = tmp_path / "bad.mp4"
    make_shot(p, count, rate)
    with pytest.raises(ValueError, match="shot|fps"):
        probe(p)


@requires_tools
def test_sol_single_node_launcher_uses_loopback(tmp_path, monkeypatch):
    from realizer import film_sol

    source = tmp_path / "input.mp4"
    make_shot(source)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "infer.py").touch()
    original = sp.run

    def intercept(cmd, **kwargs):
        if "torch.distributed.run" in cmd:
            assert "--nproc-per-node=2" in cmd
            assert "--rdzv-endpoint=127.0.0.1:0" in cmd
            assert "--local-addr=127.0.0.1" in cmd
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "2,4"
            raise RuntimeError("worker failed")
        return original(cmd, **kwargs)

    monkeypatch.setattr(film_sol.sp, "run", intercept)
    dest = tmp_path / "test.mp4"
    with pytest.raises(RuntimeError, match="worker failed"):
        refine(source, dest, tmp_path, tmp_path, devices="2,4", resolution="768p")
    assert not dest.exists()
    assert not list(tmp_path.rglob("draft.mkv"))


def test_sol_decoder_options_and_overwrite(tmp_path):
    out = tmp_path / "result.mp4"
    latent = out.with_suffix(".latent.pt")
    latent.write_bytes(b"prior run")
    with pytest.raises(FileExistsError):
        refine(out, out, tmp_path, tmp_path, save_latent=True)
    assert latent.read_bytes() == b"prior run"
    with pytest.raises(ValueError, match="vae-engine"):
        refine(out, out, tmp_path, tmp_path, vae_engine="ref")


def test_sol_latent_validation(tmp_path):
    torch = pytest.importorskip("torch")
    from realizer.film_sol_decode import load_latent

    path = tmp_path / "shot.pt"
    z = torch.zeros((24, 37, 48, 84), dtype=torch.bfloat16)
    torch.save({"video_latents": z}, path)
    assert load_latent(path)[1] == "768p"
    z[0, 0, 0, 0] = float("nan")
    for invalid in (z, z[:1]):
        torch.save({"video_latents": invalid}, path)
        with pytest.raises(ValueError, match="normalized"):
            load_latent(path)


def test_sol_chunk_preserves_mlp_and_registers():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from realizer.film_sol_decode import chunk_feed_forward

    ff = torch.nn.Sequential(
        torch.nn.Linear(8, 32), torch.nn.SiLU(), torch.nn.Linear(32, 8)
    )
    block = SimpleNamespace(ff=ff)
    chunk_feed_forward(SimpleNamespace(blocks=[block]), 2)
    for shape in [(1, 5, 4, 3, 8), (1, 8, 5, 8)]:
        x = torch.randn(shape)
        torch.testing.assert_close(block.ff(x), ff(x))


def test_chunked_worker_keeps_upstream_cli(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from realizer import film_sol_worker

    class FakeVAE:
        def __init__(self):
            self.engine = "ref"
            self.model = SimpleNamespace(blocks=[])

    module = SimpleNamespace(fast_vae=SimpleNamespace(FastVAE=FakeVAE))
    monkeypatch.setitem(sys.modules, "ref2va_ic", module)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (75 * 2**30, 0))
    script = tmp_path / "infer.py"
    script.write_text("""
import sys
from types import SimpleNamespace
from ref2va_ic import fast_vae
assert sys.argv[1:]==["--vae-engine","ref"]
assert fast_vae.FastVAE().fits(SimpleNamespace(shape=(24,37,90,160)))
""")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["worker", str(script), "--vae-engine", "ref"])
    film_sol_worker.main()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (20 * 2**30, 0))
    with pytest.raises(MemoryError):
        module.fast_vae.FastVAE().fits(SimpleNamespace(shape=(24, 37, 90, 160)))
