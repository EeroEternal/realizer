"""Process-local adapter for the pinned SoL IC CLI's 24-layer reference VAE."""

import runpy
import sys
from pathlib import Path


def chunk_feed_forward(model, chunk):
    """Limit the gated MLP expansion. Attention still sees the complete shot."""
    import torch

    class ChunkedFF(torch.nn.Module):
        def __init__(self, ff):
            super().__init__()
            self.ff = ff

        def forward(self, x):
            # Leave the small register-token branch alone.
            if x.ndim != 5 or x.shape[1] <= chunk:
                return self.ff(x)
            return torch.cat([self.ff(part) for part in x.split(chunk, dim=1)], dim=1)

    for block in model.blocks:
        block.ff = ChunkedFF(block.ff)


def main():
    # Each torchrun worker runs the original script in its own interpreter.
    import torch

    script = Path(sys.argv.pop(1))
    sys.path.insert(0, str(script.parent))
    from ref2va_ic import fast_vae

    class ChunkedVAE(fast_vae.FastVAE):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.engine != "ref":
                raise ValueError("chunked decoder needs the reference engine")
            chunk_feed_forward(self.model, 2)

        def fits(self, latents):
            # The upstream estimate assumes an unchunked MLP. Fail explicitly
            # instead of switching decoders mid-experiment.
            minimum = {(24, 37, 48, 84): 27, (24, 37, 90, 160): 72}
            required = minimum[tuple(latents.shape)]
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < required * 2**30:
                raise MemoryError(
                    f"chunked IC requires {required} GiB free after loading"
                )
            print("Realizer IC reference VAE, FF chunk 2", flush=True)
            return True

    fast_vae.FastVAE = ChunkedVAE
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
