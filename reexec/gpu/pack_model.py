"""Lossless packing of an .imodel for transport: weights to 10 bits, the embedding to 20 bits, everything else as it is.
  python gpu/pack_model.py pack  in.imodel out.pack     python gpu/pack_model.py unpack in.pack out.imodel
Both directions print the SHA-256 of the .imodel; unpack fails if it differs from the one recorded when packing."""
import hashlib
import json
import struct
import sys

import numpy as np

STEP = 1 << 24


def read_header(fh):
    if fh.read(8) != b"IMODEL1\0":
        raise ValueError("this is not a model file")
    (n,) = struct.unpack("<Q", fh.read(8))
    raw = fh.read(n)
    return raw, json.loads(raw), 16 + n


def bits_of(name, i):
    return 20 if name == "E" else 10 if name.split(".")[0] in ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "lm") else 0


def pack_block(v, b):               # 4 x 10 or 2 x 20 bits -> 5 bytes
    k = 40 // b
    u = (v.astype(np.int64) + (1 << (b - 1))).astype(np.uint64)
    if int(u.max()) >= 1 << b:
        raise ValueError(f"a value does not fit into {b} bits")
    u = u.reshape(-1, k)
    x = u[:, 0].copy()
    for j in range(1, k):
        x |= u[:, j] << np.uint64(b * j)
    return x.view(np.uint8).reshape(-1, 8)[:, :5].tobytes()


def unpack_block(raw, b, dt):
    k = 40 // b
    a = np.zeros((len(raw) // 5, 8), np.uint8)
    a[:, :5] = np.frombuffer(raw, np.uint8).reshape(-1, 5)
    x = a.view(np.uint64).ravel()
    out = np.empty((len(x), k), dt)
    for j in range(k):
        out[:, j] = ((x >> np.uint64(b * j)) & np.uint64((1 << b) - 1)).astype(np.int64) - (1 << (b - 1))
    return out.tobytes()


def layout(hdr, size):
    """tensors in file order, with the gaps between them"""
    end = 0
    for n, i in sorted(hdr["tensors"].items(), key=lambda t: t[1]["offset"]):
        nb = int(np.prod(i["shape"])) * np.dtype(i["dtype"]).itemsize
        yield n, i, i["offset"] - end, nb
        end = i["offset"] + nb
    yield None, None, size - end, 0


def pack(src, dst):
    H = hashlib.sha256()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        raw, hdr, base = read_header(fi)
        size = fi.seek(0, 2) - base
        fi.seek(0); H.update(fi.read(base))
        fo.write(b"IPACK001" + struct.pack("<QQ", len(raw), size) + bytes(32) + raw)
        for n, i, gap, nb in layout(hdr, size):
            g = fi.read(gap); H.update(g)
            if any(g):
                raise ValueError("there is something between the tensors of this file, which the packed file would lose")
            b = bits_of(n, i) if n else 0
            while nb:
                r = fi.read(min(nb, STEP)); H.update(r); nb -= len(r)
                fo.write(pack_block(np.frombuffer(r, i["dtype"]), b) if b else r)
        fo.seek(24); fo.write(H.digest())
    print(H.hexdigest())


def unpack(src, dst):
    H = hashlib.sha256()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        if fi.read(8) != b"IPACK001":
            raise ValueError("this is not a packed model")
        n, size = struct.unpack("<QQ", fi.read(16))
        want, raw = fi.read(32), fi.read(n)
        hdr = json.loads(raw)
        def put(x):
            H.update(x); fo.write(x)
        put(b"IMODEL1\0" + struct.pack("<Q", n) + raw)
        for name, i, gap, nb in layout(hdr, size):
            put(bytes(gap))
            b = bits_of(name, i) if name else 0
            while nb:
                k = min(nb, STEP)
                put(unpack_block(fi.read(k // np.dtype(i["dtype"]).itemsize * b // 8), b, i["dtype"]) if b else fi.read(k))
                nb -= k
    print(H.hexdigest())
    if H.digest() != want:
        sys.exit("the unpacked model differs from the packed one")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](*sys.argv[2:4])
