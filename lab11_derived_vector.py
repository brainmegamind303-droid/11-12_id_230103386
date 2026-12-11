r"""Lab 4.1 -- Strided column extraction via an MPI derived vector datatype.

Rank 0 holds M (1000x1000 float64, default_rng(S)).  Column c = S % 1000 is
sent to rank 1 in ONE comm.Send using
    vec = MPI.DOUBLE.Create_vector(count=rows, blocklength=1, stride=cols)
    vec.Commit()
The send buffer is the flat *view* M.reshape(-1)[c:] (no copy: np.shares_memory
is asserted), so the datatype picks elements c, c+cols, c+2*cols, ...
Rank 1 receives into a contiguous float64[1000] (same type signature: 1000
doubles) and compares the raw bits (uint64 view) with the column regenerated
from the same seed.  vec.Free() releases the datatype.

TERMINAL OUTPUT  (-np 2)
---------------
<<LOG:lab11>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[4168, 4169] column=862
rank0: sent column 862 with one Send, type extent=7992008 bytes, size=8000 bytes, no copies
derived datatype freed
rank1: received column 862; bit-for-bit identical = True
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

ROWS = COLS = 1000


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2, "run with -np 2"
    S = machine_seed()
    c = S % COLS
    pids = comm.gather(os.getpid(), root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"pids={pids} column={c}")

    vec = MPI.DOUBLE.Create_vector(ROWS, 1, COLS)
    vec.Commit()
    if rank == 0:
        M = np.random.default_rng(S).random((ROWS, COLS))
        flat = M.reshape(-1)[c:]
        assert np.shares_memory(flat, M), "must be a view, not a copy"
        comm.Send([flat, 1, vec], dest=1, tag=11)
        print(f"rank0: sent column {c} with one Send, type extent="
              f"{vec.Get_extent()[1]} bytes, size={vec.Get_size()} bytes, no copies")
    elif rank == 1:
        col = np.empty(ROWS, dtype=np.float64)
        comm.Recv([col, ROWS, MPI.DOUBLE], source=0, tag=11)
        ref = np.random.default_rng(S).random((ROWS, COLS))[:, c]
        same = np.array_equal(col.view(np.uint64), ref.view(np.uint64))
        assert same
        print(f"rank1: received column {c}; bit-for-bit identical = {same}")
    vec.Free()
    if rank == 0:
        print("derived datatype freed")


if __name__ == "__main__":
    main()
