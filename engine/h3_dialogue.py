"""Experimental dialogue conditioning for one local FL2VA generation at a time."""

from contextlib import contextmanager

import torch


@torch.no_grad()
def encode_dialogue(vae, pcm, frames, *, sample_rate=32000):
    """Encode mono/stereo PCM as normalized channel-major H3 audio rows at 24 fps."""
    if sample_rate != 32000 or vae.config.sampling_rate != sample_rate:
        raise ValueError("expected 32 kHz audio")
    if type(frames) is not int or not 120 <= frames <= 360 or frames % 17 != 5:
        raise ValueError("expected an aligned H3 frame count")
    if pcm.ndim != 2 or pcm.size(0) not in (1, 2) or not pcm.is_floating_point():
        raise ValueError("expected floating point PCM [channels, samples]")
    if vae.hop_length != 800:
        raise ValueError("expected 40 audio latents per second")
    length = round(frames / 24 * 40) * vae.hop_length
    if (
        not 0 < pcm.size(1) <= max(length, round(frames / 24 * sample_rate))
        or not pcm.isfinite().all()
    ):
        raise ValueError("expected finite dialogue fitting the clip")
    # Round only the guide to a whole hop. Keep the original PCM for muxing.
    signal = torch.nn.functional.pad(pcm, (0, length - pcm.size(1)))
    signal = signal.expand(2, -1).contiguous().to(vae.device, torch.float32)
    posterior = vae.encode(signal[:, None], return_dict=False)[0]
    latent = posterior.mode().float().transpose(1, 2)
    mean = latent.new_tensor(vae.config.latents_mean)
    std = latent.new_tensor(vae.config.latents_std)
    rows = ((latent - mean) / std).flatten(0, 1)
    if len(rows) != 2 * (length // vae.hop_length) or not rows.isfinite().all():
        raise ValueError("invalid audio VAE output")
    return rows


@contextmanager
def guide_dialogue(transformer, rows, *, mode="clean"):
    """Condition only the DiT input. Mux the original dialogue separately."""
    if mode not in ("clean", "flow"):
        raise ValueError("expected clean or flow")
    if (
        rows.ndim != 2
        or not rows.numel()
        or not rows.is_floating_point()
        or not rows.isfinite().all()
    ):
        raise ValueError("expected finite dialogue rows")
    noise = None

    def guide(module, args, kw):
        nonlocal noise
        audio = kw["audio_hidden_states"]
        indices = kw["audio_indices"].long()
        if audio.shape != (1, *rows.shape) or len(indices) != len(rows):
            raise ValueError("expected one FL2VA clip without reference audio")
        clean = rows.to(audio)[None]
        times = kw["timestep"]
        mapping = kw["timestep_indices"]
        if mode == "clean":
            # Never retime video or prompt tokens sharing an audio timestep.
            remap = mapping.clone()
            remap[indices] = len(times)
            kw["timestep"] = torch.cat((times, times.new_ones(1)))
            kw["timestep_indices"] = remap
            kw["audio_hidden_states"] = clean
        else:
            if noise is None:
                noise = audio.clone()
            t = times[mapping[indices].long()].to(audio)
            kw["audio_hidden_states"] = torch.lerp(noise, clean, t[None, :, None])
        return args, kw

    handle = transformer.register_forward_pre_hook(guide, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
