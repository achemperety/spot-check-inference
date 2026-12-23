"""Wire format of openings: bit-packed rows in the order the verifier asks for them, then multiproof hashes.

The same check code runs on both sides. The provider runs it with a `Recorder`, which looks rows up in the trace and
records them; the verifier runs it with a `Reader`, which decodes them. Nothing on the wire describes itself: the
verifier always knows which row comes next and how wide its fields are.
"""
import numpy as np

from .tree import pack, rice_dec, rice_enc, unpack


class Malformed(Exception):
    pass


class Recorder:
    prover = True

    def __init__(self, lookup, rice=False):
        self.lookup, self.parts, self.seen, self.rice = lookup, [], {}, rice

    def row(self, key, n, bits, dtype=np.int16):
        if key not in self.seen:
            a = np.ascontiguousarray(self.lookup(key), dtype)
            assert a.size == n, (key, a.size, n)
            self.parts.append(rice_enc(a, bits) if self.rice else pack(a, bits).tobytes())
            self.seen[key] = a
        return self.seen[key]

    def digests(self, key, n):
        if key not in self.seen:
            self.seen[key] = self.lookup(key)
            self.parts.append(self.seen[key].tobytes())
        return self.seen[key]

    def bytes(self):
        return b"".join(self.parts)


class Reader:
    prover, bad = False, False

    def __init__(self, data, rice=False):
        self.b, self.pos, self.seen, self.rice = data, 0, {}, rice

    def row(self, key, n, bits, dtype=np.int16):
        if key not in self.seen and self.rice:
            r = rice_dec(self.b, self.pos, n, bits)
            if r is None:
                raise Malformed("bad code")
            self.seen[key], self.pos = r[0].astype(dtype), r[1]
        if key not in self.seen:
            nb = (n * bits + 7) // 8
            if self.pos + nb > len(self.b):
                raise Malformed("opening too short")
            self.seen[key] = unpack(self.b[self.pos:self.pos + nb], n, bits, dtype)
            self.pos += nb
        return self.seen[key]

    def digests(self, key, n):
        if key not in self.seen:
            b = self.b[self.pos:self.pos + 32 * n]
            if len(b) != 32 * n:
                raise Malformed("opening too short")
            self.seen[key], self.pos = np.frombuffer(b, np.uint8).reshape(n, 32), self.pos + 32 * n
        return self.seen[key]

    def rest(self):
        r = self.b[self.pos:]
        if len(r) % 32:
            raise Malformed("trailing bytes")
        return np.frombuffer(r, np.uint8).reshape(-1, 32)
