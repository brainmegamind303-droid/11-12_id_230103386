r"""Lab 1.3 -- Pickle serialization overhead vs. direct buffer protocol.

(a) comm.bcast(M)   : lowercase -> pickle.dumps on root, pickle.loads on every
                      receiver (extra copy + CPU).
(b) comm.Bcast(M)   : uppercase -> raw pointer + MPI.DOUBLE, zero serialization.
15 timed iterations after 2 warm-ups; MPI.Wtime; barrier before each timing;
reported time = max over ranks (the slowest rank defines the collective).

Non-contiguous slice M[:, ::2]
------------------------------
That view has strides (8*cols, 16) -- not C-contiguous.  MPI buffers are one
flat (count, datatype) run of bytes, so mpi4py refuses it and raises
BufferError / ValueError ("ndarray is not contiguous").  The failing call is
done on COMM_SELF so the other ranks are not left hanging in the collective.
Fix: np.ascontiguousarray(M[:, ::2]) copies into a packed buffer (costs one
extra copy; derived datatypes -- Lab 4.1 -- avoid it).

Shape is 4096x4096 (128 MiB); override with BENCH_N=1024 for small machines.

TERMINAL OUTPUT
---------------
<<LOG:lab03>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3302, 3303, 3304, 3305] shape=(4096,4096)
method            mean s  median s     min s     MiB/s
bcast (pickle)    0.4348    0.4381    0.3823     294.4
Bcast (buffer)    0.0559    0.0547    0.0524    2287.8
speedup buffer/pickle = 7.77x
slice flags: C_CONTIGUOUS=False strides=(32768, 16) shape=(4096, 2048)
Bcast(non-contiguous) -> BufferError: dlpack: buffer is not contiguous
after np.ascontiguousarray: Bcast ok on all ranks = True
<<END LOG>>
"""
import getpass, hashlib, os, socket, statistics
import numpy as np
from mpi4py import MPI


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def timed(comm, fn, warm=2, iters=15):
    ts = []
    for i in range(warm + iters):
        comm.Barrier()
        t0 = MPI.Wtime()
        fn()
        dt = MPI.Wtime() - t0
        worst = comm.allreduce(dt, op=MPI.MAX)
        if i >= warm:
            ts.append(worst)
    return ts


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    S = machine_seed()
    n = int(os.environ.get("BENCH_N", "4096"))
    pids = comm.gather(os.getpid(), root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"pids={pids} shape=({n},{n})")
        M = np.random.default_rng(S).random((n, n))
    else:
        M = np.empty((n, n))

    box = {}
    def do_pickle():
        box["m"] = comm.bcast(M if rank == 0 else None, root=0)
    def do_buffer():
        comm.Bcast(M, root=0)

    tp = timed(comm, do_pickle)
    tb = timed(comm, do_buffer)
    assert np.array_equal(box["m"], M), "pickle bcast mismatch"
    if rank == 0:
        mb = M.nbytes / 2**20
        print(f"{'method':<14}{'mean s':>10}{'median s':>10}{'min s':>10}"
              f"{'MiB/s':>10}")
        for name, t in (("bcast (pickle)", tp), ("Bcast (buffer)", tb)):
            print(f"{name:<14}{statistics.mean(t):>10.4f}"
                  f"{statistics.median(t):>10.4f}{min(t):>10.4f}"
                  f"{mb/statistics.mean(t):>10.1f}")
        print(f"speedup buffer/pickle = {statistics.mean(tp)/statistics.mean(tb):.2f}x")

    # --- non-contiguous slice -------------------------------------------
    view = M[:, ::2]
    if rank == 0:
        print(f"slice flags: C_CONTIGUOUS={view.flags['C_CONTIGUOUS']} "
              f"strides={view.strides} shape={view.shape}")
        try:
            MPI.COMM_SELF.Bcast(view, root=0)
            print("unexpected: non-contiguous Bcast accepted")
        except Exception as e:
            print(f"Bcast(non-contiguous) -> {type(e).__name__}: {e}")
    comm.Barrier()
    cview = np.ascontiguousarray(view) if rank == 0 else np.empty(view.shape)
    comm.Bcast(cview, root=0)
    ok = np.array_equal(cview, M[:, ::2])
    all_ok = comm.allreduce(ok, op=MPI.LAND)
    if rank == 0:
        print(f"after np.ascontiguousarray: Bcast ok on all ranks = {all_ok}")


if __name__ == "__main__":
    main()
