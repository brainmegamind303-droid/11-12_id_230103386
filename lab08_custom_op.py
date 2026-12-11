r"""Lab 3.1 -- Custom MPI reduction operator: distributed top-K merge.

K = 12.  Each rank draws 50_000 floats (default_rng(S + rank*7919)), keeps its
local top-12 unique values (descending, padded with -inf if fewer), and the
custom op merges two such length-12 arrays: union -> unique -> top 12.
The merge is associative and commutative (set union followed by "keep the 12
largest"), so MPI.Op.Create(func, commute=True) is legal.
Result on rank 0 is checked against a central sort of all 300_000 values
(-np 6).  The op is released with op.Free().

TERMINAL OUTPUT
---------------
<<LOG:lab08>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3856, 3857, 3858, 3859, 3860, 3861] total_values=300000
custom-op top-12 : [0.99999849 0.99999629 0.99999498 0.99999315 0.99999173 0.99998845
 0.9999816  0.99997828 0.99997185 0.99997119 0.9999707  0.99996893]
central sort ref : [0.99999849 0.99999629 0.99999498 0.99999315 0.99999173 0.99998845
 0.9999816  0.99997828 0.99997185 0.99997119 0.9999707  0.99996893]
VERIFIED: reduced top-12 == global top-12; MPI.Op freed.
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

K = 12
N_LOCAL = 50_000


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def topk_unique(a, k=K):
    u = np.unique(a[np.isfinite(a)])[::-1][:k]       # descending unique
    out = np.full(k, -np.inf)
    out[:len(u)] = u
    return out


def merge_func(inbuf, inoutbuf, datatype):
    a = np.frombuffer(inbuf, dtype=np.float64)
    b = np.frombuffer(inoutbuf, dtype=np.float64)    # writable view
    b[:] = topk_unique(np.concatenate((a, b)))


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)
    data = np.random.default_rng(S + rank * 7919).random(N_LOCAL)
    local = topk_unique(data)

    op = MPI.Op.Create(merge_func, commute=True)
    result = np.empty(K) if rank == 0 else None
    comm.Reduce(local, result, op=op, root=0)
    op.Free()

    allvals = np.empty(N_LOCAL * size) if rank == 0 else None
    comm.Gather(data, allvals, root=0)
    if rank == 0:
        ref = topk_unique(allvals)
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"pids={pids} total_values={allvals.size}")
        print("custom-op top-12 :", np.array2string(result, precision=8))
        print("central sort ref :", np.array2string(ref, precision=8))
        assert np.array_equal(result, ref)
        print("VERIFIED: reduced top-12 == global top-12; MPI.Op freed.")


if __name__ == "__main__":
    main()
