r"""Lab 4.3 -- Parallel binary I/O with collective file views (-np 4).

Each rank owns 25_000 int64 values  a[k] = S + r*100_000 + k.
All ranks open ONE file (output_<S>.bin) with MPI.File.Open, set
    fh.Set_view(disp = rank*25_000*8, etype=MPI.INT64_T, filetype=MPI.INT64_T)
and call the collective fh.Write_all(local).  After Close, rank 0 reopens it
with np.fromfile and verifies: size == 800_000 bytes (blocks are contiguous,
no holes), every block equals its generating formula, and the sequence is
strictly increasing (block r+1 starts above block r).  The numeric *values*
jump by 75_000 between blocks by construction of the formula; "contiguous"
refers to the byte layout in the file.  The file is then deleted.

TERMINAL OUTPUT
---------------
<<LOG:lab13>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[4326, 4327, 4328, 4329]
file output_3951451862.bin: 800000 bytes, 100000 int64, contiguous layout OK, strictly increasing OK
first=3951451862 last=3951776861 block starts=[3951451862, 3951551862, 3951651862, 3951751862]
file deleted after verification
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

N = 25_000


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    fname = f"output_{S}.bin"
    pids = comm.gather(os.getpid(), root=0)
    local = S + rank * 100_000 + np.arange(N, dtype=np.int64)

    fh = MPI.File.Open(comm, fname, MPI.MODE_WRONLY | MPI.MODE_CREATE)
    fh.Set_view(disp=rank * N * 8, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    fh.Write_all(local)
    fh.Close()
    comm.Barrier()

    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} pids={pids}")
        data = np.fromfile(fname, dtype=np.int64)
        fsize = os.path.getsize(fname)
        expected = np.concatenate([S + r * 100_000 + np.arange(N, dtype=np.int64)
                                   for r in range(size)])
        assert fsize == size * N * 8
        assert data.size == size * N and np.array_equal(data, expected)
        assert bool(np.all(np.diff(data) > 0)), "not strictly increasing"
        print(f"file {fname}: {fsize} bytes, {data.size} int64, contiguous "
              f"layout OK, strictly increasing OK")
        print(f"first={data[0]} last={data[-1]} block starts="
              f"{[int(data[r*N]) for r in range(size)]}")
        os.remove(fname)
        print("file deleted after verification")


if __name__ == "__main__":
    main()
