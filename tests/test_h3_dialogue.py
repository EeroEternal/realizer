from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from engine.h3_dialogue import encode_dialogue, guide_dialogue


class AudioVAE:
    config = SimpleNamespace(sampling_rate=32000, latents_mean=[1], latents_std=[2])
    device = "cpu"
    hop_length = 800

    def encode(self, signal, return_dict):
        assert not return_dict
        self.signal = signal
        return (SimpleNamespace(mode=lambda: signal[:, :, ::800]),)


def test_stereo_order_normalization_and_silent_tail():
    vae = AudioVAE()
    pcm = torch.tensor([[1.0], [-1.0]])
    rows = encode_dialogue(vae, pcm, 124)
    assert rows.shape == (414, 1)
    assert rows[[0, 1, 207, 208], 0].tolist() == [0, -0.5, -1, -0.5]
    mono = encode_dialogue(vae, pcm[:1], 124)
    assert torch.equal(mono[:207], mono[207:])
    assert pcm.tolist() == [[1.0], [-1.0]]


def test_fractional_hop_and_bad_inputs():
    vae = AudioVAE()
    signal = torch.ones(1, round(158 / 24 * 32000))
    assert encode_dialogue(vae, signal, 158).shape == (526, 1)
    for bad in [
        torch.zeros(3, 10),
        torch.ones(1, 180000),
        torch.tensor([[float("nan")]]),
    ]:
        with pytest.raises(ValueError):
            encode_dialogue(vae, bad, 124)
    with pytest.raises(ValueError):
        encode_dialogue(vae, signal, 123)


class Model(torch.nn.Module):
    def forward(self, **kwargs):
        return kwargs


def sample():
    return {
        "audio_hidden_states": torch.zeros(1, 2, 1),
        "audio_indices": torch.tensor([1, 3]),
        "timestep": torch.tensor([0.0, 0.5]),
        "timestep_indices": torch.tensor([0, 0, 1, 1]),
    }


def test_clean_does_not_retime_video_or_mutate_scheduler_state():
    model = Model()
    inputs = sample()
    with guide_dialogue(model, torch.ones(2, 1)):
        result = model(**inputs)
    assert result["timestep"][result["timestep_indices"]].tolist() == [0, 1, 0.5, 1]
    assert result["audio_hidden_states"].sum() == 2
    assert inputs["timestep_indices"].tolist() == [0, 0, 1, 1]
    assert model(**inputs)["audio_hidden_states"].sum() == 0


def test_flow_reuses_initial_noise_and_removes_hook_on_error():
    model = Model()
    inputs = sample()
    with (
        pytest.raises(ValueError, match="reference audio"),
        guide_dialogue(model, torch.ones(2, 1), mode="flow"),
    ):
        assert model(**inputs)["audio_hidden_states"].flatten().tolist() == [0, 0.5]
        inputs["audio_hidden_states"].fill_(9)
        inputs["timestep"] = torch.tensor([0.25, 1.0])
        assert model(**inputs)["audio_hidden_states"].flatten().tolist() == [
            0.25,
            1,
        ]
        model(**dict(inputs, audio_hidden_states=torch.zeros(1, 3, 1)))
    assert model(**inputs)["audio_hidden_states"].sum() == 18
