r"""Lab 2.2 -- Uneven Scatterv / Gatherv displacement corruption.

L = 1000 + (S % 313) elements, P ranks, transform x -> sin(x) + rank.

Bugs in the faulty snippet
--------------------------
1. Element loss: counts = [L//P]*P drops L % P elements (counts must give the
   first L % P ranks one extra) and displs must be the exclusive prefix sum of
   counts, not i*(L//P).
2. Buffer sizing: local_buf = np.empty(L//size) is identical on every rank;
   it must be np.empty(counts[rank]) or Scatterv truncates / overruns.
   (Also counts/displs/out_arr must exist as proper objects on every rank:
   out_arr is only allocated on the root, others pass None.)
3. Type/layout assumption: [arr, counts, displs, MPI.DOUBLE] reads raw
   float64.  If global_arr is int64 (e.g. np.arange) or a non-contiguous
   view, the bytes are reinterpreted -> garbage.  Arrays must be
   float64 and C-contiguous (np.ascontiguousarray(..., dtype=np.float64)),
   and counts/displs must be int arrays (np.int32/int).

Verification: exact (bit-for-bit, np.array_equal) comparison with a serial
NumPy reference; run with -np 3, -np 5 and -np 7.

TERMINAL OUTPUT
---------------
<<LOG:lab06>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3521, 3522, 3523]
L=1264 P=3 counts=[422, 421, 421] displs=[0, 422, 843]
  faulty counts would lose 1 elements
-np 3: exact equality with serial reference = True; max|diff|=0.0
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3569, 3570, 3571, 3572, 3573]
L=1264 P=5 counts=[253, 253, 253, 253, 252] displs=[0, 253, 506, 759, 1012]
  faulty counts would lose 4 elements
-np 5: exact equality with serial reference = True; max|diff|=0.0
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3647, 3648, 3649, 3650, 3651, 3652, 3653]
L=1264 P=7 counts=[181, 181, 181, 181, 180, 180, 180] displs=[0, 181, 362, 543, 724, 904, 1084]
  faulty counts would lose 4 elements
-np 7: exact equality with serial reference = True; max|diff|=0.0
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def layout(L, P):
    base, rem = divmod(L, P)
    counts = np.array([base + (1 if r < rem else 0) for r in range(P)],
                      dtype=np.int64)
    displs = np.zeros(P, dtype=np.int64)
    displs[1:] = np.cumsum(counts)[:-1]
    return counts, displs


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    L = 1000 + (S % 313)
    pids = comm.gather(os.getpid(), root=0)
    counts, displs = layout(L, size)
    assert counts.sum() == L and displs[-1] + counts[-1] == L

    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"pids={pids}\nL={L} P={size} counts={counts.tolist()} "
              f"displs={displs.tolist()}")
        print(f"  faulty counts would lose {L - (L // size) * size} elements")
        global_arr = np.ascontiguousarray(
            np.random.default_rng(S).random(L), dtype=np.float64)
        out_arr = np.empty(L, dtype=np.float64)
    else:
        global_arr = out_arr = None

    local_buf = np.empty(counts[rank], dtype=np.float64)
    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)

    if rank == 0:
        ref = np.empty(L)
        for r in range(size):
            s, c = displs[r], counts[r]
            ref[s:s + c] = np.sin(global_arr[s:s + c]) + r
        exact = np.array_equal(out_arr, ref)
        assert exact, "mismatch vs serial reference"
        print(f"-np {size}: exact equality with serial reference = {exact}; "
              f"max|diff|={np.max(np.abs(out_arr-ref))}")


if __name__ == "__main__":
    main()
