r"""Lab 1.4 -- Non-blocking ring shift with latency hiding.

Ring: rank r sends to (r+1)%size and receives from (r-1)%size, using
Isend/Irecv.  Payload: float64[2_000_000] filled with (S % 97) + r*0.5.
Between posting the requests and Request.Waitall every rank performs a
matrix-vector product on an independent local array, so computation overlaps
the transfer.  After exactly `size` hops each rank holds its own original
vector again -> verified with np.allclose.

Two variants are timed:
  overlapped : post Isend/Irecv -> compute -> Waitall
  serialized : post Isend/Irecv -> Waitall -> compute
(on a shared-memory box with few cores the gain depends on whether the MPI
progress engine advances transfers while Python computes; the numbers printed
below are authoritative for this hardware).

TERMINAL OUTPUT
---------------
<<LOG:lab04>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3370, 3371, 3372, 3373, 3374, 3375, 3376, 3377] hops=8 dim=1200
serialized (Waitall then compute): 0.9098 s
overlapped (compute then Waitall): 0.8546 s
overlap gain: +6.1%
ring returned original vectors on all ranks: True
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

COUNT = 2_000_000
DIM = int(os.environ.get("RING_DIM", "1200"))


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def run_ring(comm, init, A, x, overlap):
    rank, size = comm.Get_rank(), comm.Get_size()
    nxt, prv = (rank + 1) % size, (rank - 1) % size
    cur = init.copy()
    nbuf = np.empty_like(cur)
    sink = 0.0
    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(size):
        reqs = [comm.Isend(cur, dest=nxt, tag=7),
                comm.Irecv(nbuf, source=prv, tag=7)]
        if overlap:
            sink += float((A @ x).sum())          # compute while in flight
            MPI.Request.Waitall(reqs)
        else:
            MPI.Request.Waitall(reqs)
            sink += float((A @ x).sum())
        cur, nbuf = nbuf, cur
    dt = comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)
    return cur, dt, sink


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    banner = comm.gather(os.getpid(), root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"pids={banner} hops={size} dim={DIM}")
    init = np.full(COUNT, (S % 97) + rank * 0.5, dtype=np.float64)
    rng = np.random.default_rng(S + rank)
    A, x = rng.random((DIM, DIM)), rng.random(DIM)

    final_s, t_ser, _ = run_ring(comm, init, A, x, overlap=False)
    final_o, t_ovl, _ = run_ring(comm, init, A, x, overlap=True)
    ok = bool(np.allclose(final_s, init) and np.allclose(final_o, init))
    all_ok = comm.allreduce(ok, op=MPI.LAND)
    if rank == 0:
        print(f"serialized (Waitall then compute): {t_ser:.4f} s")
        print(f"overlapped (compute then Waitall): {t_ovl:.4f} s")
        print(f"overlap gain: {100*(t_ser-t_ovl)/t_ser:+.1f}%")
        print(f"ring returned original vectors on all ranks: {all_ok}")


if __name__ == "__main__":
    main()
