"""Experimental layer placement for the 40-layer MAGI-2 NVFP4 wrapper.

Use four visible GPUs in an isolated benchmark process. Pass session=FourGpuSession()
to backend.sampler.sample. Adapters stay on GPU 0. Cache lifetime is one sample.
"""

from contextlib import closing
from copy import copy


def layer_device(index):
    if not 0 <= index < 40:
        raise ValueError("Expected layer index in [0, 40)")
    return min(3, max(0, (index - 2) // 9))


class FourGpuSession:
    """A per-sample cache compatible with the wrapper sampler."""

    def open(self, *args, **kwargs):
        return closing(_transformer_class()(*args, **kwargs))


def _transformer_class():
    import torch
    from backend import stream

    if torch.cuda.device_count() != 4:
        raise RuntimeError("Expose exactly four GPUs with CUDA_VISIBLE_DEVICES")

    class ShardedTransformer(stream.StreamingTransformer):
        def _run_layers(self, hidden, rope, ctx):
            if len(self.files) != 41 or hidden.device.index != 0:
                raise ValueError("Expected 40 layers and adapters on cuda:0")
            if not hasattr(self, "banks"):
                self.banks = [
                    stream.HostCache(0, 70, torch.device("cuda", i)) for i in range(4)
                ]
            warm = (
                self.options.prefetch
                and not self.banks[0].frozen
                and stream.supports_readahead()
            )
            workers = stream.readahead_workers(hidden.device, self.cache) if warm else 1
            with stream.ShardWarmer(warm, workers=workers) as warmer:
                self._forward_shards(hidden, rope, ctx, warmer)

        def _forward_shards(self, hidden, rope, ctx, warmer):
            state = hidden
            files = self.files[1:]
            ranges = (
                [stream.uncached_file_ranges(f) for f in files]
                if warmer.enabled
                else []
            )
            if ranges:
                warmer.schedule(files[0], ranges[0])
            for i, path in enumerate(files):
                if ranges:
                    size = sum(end - begin for begin, end in ranges[i])
                    warmer.set_current(path, size)
                    if i + 1 < len(files):
                        warmer.schedule(files[i + 1], ranges[i + 1], current_bytes=size)
                rank = layer_device(i)
                with torch.cuda.device(rank):
                    if i == 0 or rank != state.device.index:
                        device = torch.device("cuda", rank)
                        state = state.to(device)
                        local_rope = rope.to(device)
                        local_ctx = copy(ctx)
                        local_ctx.perm = ctx.perm.to(device)
                        local_ctx.inv_perm = ctx.inv_perm.to(device)
                    stream.run_layer(
                        path,
                        i,
                        state,
                        local_rope,
                        local_ctx,
                        self.cfg,
                        self.options,
                        self.interrupt,
                        self.banks[rank],
                    )
                    if i == 39:
                        hidden.copy_(state)
                    warmer.finish_layer(path)
                    self.on_layer()
            if not self.banks[0].frozen:
                for bank in self.banks:
                    bank.frozen = True
                print(
                    "Packed GiB by GPU",
                    [round(b.used_gib()[1], 3) for b in self.banks],
                    flush=True,
                )

    return ShardedTransformer
