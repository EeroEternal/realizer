"""Single-node NCCL smoke test with synthetic hidden states, no H3 weights."""

import os

import torch
import torch.distributed as dist
from h3_layers import ActorMemory, actor_mask, add_actor, local_actor


def run():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    dev = f"cuda:{local_rank}"
    r = dist.get_rank()
    if 6144 % world:
        raise ValueError("world size must divide 6144")
    torch.manual_seed(91)
    dim = 4096
    model = ActorMemory(dim, 32).to(dev)
    pos = torch.cartesian_prod(torch.arange(8), torch.arange(16), torch.arange(32)).to(
        dev
    )
    rows = torch.arange(len(pos), device=dev) + 1024
    mask = actor_mask(
        pos,
        {
            "track_boxes": [
                [0.15, 0.1, 0.5, 0.6],
                [0.5, 0.2, 0.85, 0.7],
                [0.18, 0.1, 0.53, 0.6],
            ]
        },
    )
    x = torch.randn(1, 6144, dim, dtype=torch.bfloat16, device=dev)
    dist.broadcast(x, 0)
    whole = local_actor(rows, mask, 0, x.size(1))
    if r == 0:
        assert torch.equal(x, add_actor(x, whole, model))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
        xx = x[:, whole[0]].float()
        target = torch.randn(1, 1, dim, device=dev) * 0.08
        for i in range(16):
            optimizer.zero_grad()
            loss = (model(xx) - target).square().mean()
            if not i:
                start = loss.item()
            loss.backward()
            optimizer.step()
        assert loss.item() < start and all(
            w.grad is not None and w.grad.isfinite().all() for w in model.parameters()
        )
        print("toy training", start, loss.item(), flush=True)
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p, 0)
        n = x.size(1) // world
        xx = x[:, r * n : (r + 1) * n]
        out = add_actor(xx, local_actor(rows, mask, r * n, n), model)
        all_out = [torch.empty_like(xx) for _ in range(world)]
        dist.all_gather(all_out, out)
        if not r:
            full = add_actor(x, whole, model)
            actual = torch.cat(all_out, dim=1)
            print(
                "ranks",
                world,
                "tokens",
                len(whole[0]),
                "max diff",
                (actual - full).abs().max().item(),
                flush=True,
            )
            torch.testing.assert_close(actual, full, rtol=0.01, atol=0.001)
            changed = (actual != x).any(-1)[0].nonzero().flatten()
            assert torch.equal(whole[0], changed)
            print("PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
