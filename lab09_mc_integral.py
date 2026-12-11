r"""Lab 3.2 -- Parallel Monte-Carlo integration with independent sub-streams.

I = int_[0,1]^5 exp(-(x1^2+x2^2+x3^2+x4^2+x5^2)) * cos(x1*x2 + x3 - x4*x5) dx

Seeding every rank with S gives identical streams (perfectly correlated
samples); S+rank seeds are only "different", not guaranteed independent for
legacy generators.  numpy.random.SeedSequence(S).spawn(size) derives child
sequences through a hash-based tree with distinct spawn keys, from which
PCG64 generators are built -> statistically independent streams.

2_500_000 samples/rank (-np 8 -> 20_000_000).  Each rank accumulates
(n, sum f, sum f^2); one Allreduce pools them; the unit hypercube has volume 1
so I_hat = mean.  Pooled variance = (sum f^2 - (sum f)^2/n)/(n-1);
99% CI = I_hat +/- 2.5758293 * sqrt(var/n).

TERMINAL OUTPUT
---------------
<<LOG:lab09>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3950, 3951, 3952, 3953, 3954, 3955, 3956, 3957]
SeedSequence spawn keys per rank: [(0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,)]
samples=20000000 (ranks=8 x 2500000)
I_hat = 0.19769172
pooled variance = 0.02282650, std error = 3.378e-05
99% CI = [0.19760470, 0.19777875]
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

PER_RANK = 2_500_000
CHUNK = 250_000
Z99 = 2.5758293035489004


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def f(x):
    s = (x * x).sum(axis=1)
    return np.exp(-s) * np.cos(x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4])


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    children = np.random.SeedSequence(S).spawn(size)
    rng = np.random.Generator(np.random.PCG64(children[rank]))
    pids = comm.gather(os.getpid(), root=0)
    keys = comm.gather(tuple(children[rank].spawn_key), root=0)

    s1 = s2 = 0.0
    done = 0
    while done < PER_RANK:
        m = min(CHUNK, PER_RANK - done)
        v = f(rng.random((m, 5)))
        s1 += float(v.sum())
        s2 += float((v * v).sum())
        done += m
    loc = np.array([done, s1, s2], dtype=np.float64)
    tot = np.empty(3)
    comm.Allreduce(loc, tot, op=MPI.SUM)
    if rank == 0:
        n, t1, t2 = tot
        mean = t1 / n
        var = (t2 - t1 * t1 / n) / (n - 1)
        se = (var / n) ** 0.5
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} pids={pids}")
        print(f"SeedSequence spawn keys per rank: {keys}")
        print(f"samples={int(n)} (ranks={size} x {PER_RANK})")
        print(f"I_hat = {mean:.8f}")
        print(f"pooled variance = {var:.8f}, std error = {se:.3e}")
        print(f"99% CI = [{mean - Z99*se:.8f}, {mean + Z99*se:.8f}]")


if __name__ == "__main__":
    main()
