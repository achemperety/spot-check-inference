"""P5: the one-time weight commitment of the 1.1B model, and its registration proof (made once, checked by anyone).
Writes the commitment into data/real/w, replacing what is there."""
import os
import resource
import shutil
import time

from common import REAL, model, save, sz

m = model()
pr = sz.Prover(m, "real", T=128)
wd = os.path.join(REAL, "w")
shutil.rmtree(wd, ignore_errors=True)
t0 = time.time()
parts = pr.make_weights(wd)
make = time.time() - t0
size = sum(os.path.getsize(os.path.join(wd, f)) for f in os.listdir(wd))
pr.load_weights(wd)
reg = []
for use in range(2):                       # two of the four registration proofs the commitment allows
    t0 = time.time()
    proof = pr.register(use)
    t1 = time.time()
    ver = sz.Verifier(pr.public())
    ok = ver.check_registration(proof, use)
    t2 = time.time()
    reg.append(dict(use=use, bytes=len(proof), prove_s=t1 - t0, check_s=t2 - t1, accepted=bool(ok)))
    print(reg[-1], flush=True)
save("p5_weights", dict(seconds=make, parts=parts, bytes_on_disk=size, root=pr.wroot.hex(), registration=reg,
                        peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
