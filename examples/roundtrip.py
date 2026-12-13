from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from bitloom_cli import sfcodec as codec

rng = np.random.default_rng(42)
weights = rng.normal(size=(128, 512)).astype("float32")

with TemporaryDirectory() as workspace:
    origin = Path(workspace) / "origin"
    cache = Path(workspace) / "cache"
    codec.pack(origin, [("weight", weights)], {}, {"example": True})
    pin = codec.digest(origin / codec.INDEX)

    with codec.local_publisher(origin) as url:
        for bits in (3, 4, 8):
            result = codec.fetch(url, cache, bits, expected_hash=pin)
            codec.verify(cache, bits)
            blocks = [block for _, _, _, block in codec.unpack(cache, bits)]
            decoded = np.concatenate(blocks, axis=0)
            assert decoded.shape == weights.shape
            rmse = np.sqrt(np.mean((decoded - weights) ** 2))
            print(bits, result["delta_bytes"], round(float(rmse), 4))
            repeat = codec.fetch(url, cache, bits, expected_hash=pin)
            assert repeat["delta_bytes"] == 0
