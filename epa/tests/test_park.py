"""epa.park.copy_pieces: push pieces to peers' buffers and pull them back (one GPU: every
'peer' is the same buffer, at different offsets)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
import epa  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def test_push_pull_roundtrip():
    M = 1 << 20
    buf = torch.randint(0, 255, (16 * M,), dtype=torch.uint8, device='cuda')
    ref = buf.clone()
    peers = torch.full((4,), buf.data_ptr(), dtype=torch.int64, device='cuda')
    # piece on peer h: (bytes, local offset, remote offset); peer 1 holds nothing
    pieces = torch.tensor([[M, 0, 8 * M], [0, 0, 0], [3 * M, M, 12 * M], [128, 4 * M, 9 * M + 512]],
                          dtype=torch.int64, device='cuda')
    epa.copy_pieces(buf, peers, pieces, to_peer=True)
    assert torch.equal(buf[8 * M:9 * M], ref[:M])
    assert torch.equal(buf[12 * M:15 * M], ref[M:4 * M])
    assert torch.equal(buf[9 * M + 512:9 * M + 640], ref[4 * M:4 * M + 128])
    buf[:4 * M + 128] = 0                       # the owner reuses its range
    epa.copy_pieces(buf, peers, pieces, to_peer=False)
    assert torch.equal(buf[:4 * M + 128], ref[:4 * M + 128])


def test_empty_table_is_noop():
    buf = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device='cuda')
    ref = buf.clone()
    peers = torch.full((8,), buf.data_ptr(), dtype=torch.int64, device='cuda')
    epa.copy_pieces(buf, peers, torch.zeros(8, 3, dtype=torch.int64, device='cuda'), to_peer=True)
    assert torch.equal(buf, ref)
