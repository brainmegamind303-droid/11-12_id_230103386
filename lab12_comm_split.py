r"""Lab 4.2 -- Communicator splitting & hierarchical aggregation (-np 8).

* sub_comm = comm.Split(color = rank % 2, key = rank)   (even / odd groups)
* shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)        (per-node comm)
* each rank: vector of 500 values from default_rng(S + rank); local sum is
  scaled to an int64 (round(sum*1e6)) so checksums are exact;
* sub_comm.Exscan -> exclusive prefix of the local sums inside each colour;
* group total = sub_comm.allreduce; the two group roots (sub_rank == 0)
  exchange totals over an inter-communicator built with
  sub_comm.Create_intercomm(0, comm, remote_leader_world_rank, tag);
* final inter-group checksum = own total + remote total (equal on all ranks
  after a sub_comm.bcast from the root).

TERMINAL OUTPUT
---------------
<<LOG:lab12>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 shm_size=8 inter remote_size=4
world color sub shm     pid         exscan    group_total  inter_checksum
    0     0   0   0    4202              0     1017877775      2033610119
    1     1   0   1    4203              0     1015732344      2033610119
    2     0   1   2    4204      254894582     1017877775      2033610119
    3     1   1   3    4205      254721074     1015732344      2033610119
    4     0   2   4    4206      503651258     1017877775      2033610119
    5     1   2   5    4207      506576464     1015732344      2033610119
    6     0   3   6    4208      757759211     1017877775      2033610119
    7     1   3   7    4209      764102049     1015732344      2033610119
all ranks agree; checksum equals global sum 2033610119
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2 and size % 2 == 0, "run with -np 8"
    S = machine_seed()
    color = rank % 2
    sub = comm.Split(color, key=rank)
    shm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    sub_rank, shm_rank = sub.Get_rank(), shm.Get_rank()

    vec = np.random.default_rng(S + rank).random(500)
    local = np.int64(round(float(vec.sum()) * 1e6))
    prefix = sub.exscan(int(local), op=MPI.SUM)
    prefix = 0 if prefix is None else prefix        # undefined on sub_rank 0
    group_total = sub.allreduce(int(local), op=MPI.SUM)

    # leaders: world rank 0 (even group) and 1 (odd group)
    remote_leader = 1 - color
    inter = sub.Create_intercomm(0, comm, remote_leader, tag=99)
    remote_total = None
    if sub_rank == 0:
        remote_total = inter.sendrecv(group_total, dest=0, source=0)
    final = sub.bcast(None if sub_rank else group_total + remote_total, root=0)

    row = (rank, color, sub_rank, shm_rank, os.getpid(), int(prefix),
           group_total, final)
    rows = comm.gather(row, root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"shm_size={shm.Get_size()} inter remote_size={inter.Get_remote_size()}")
        print(f"{'world':>5} {'color':>5} {'sub':>3} {'shm':>3} {'pid':>7} "
              f"{'exscan':>14} {'group_total':>14} {'inter_checksum':>15}")
        for w, col, sr, shr, pid, ex, gt, fin in sorted(rows):
            print(f"{w:>5} {col:>5} {sr:>3} {shr:>3} {pid:>7} {ex:>14} "
                  f"{gt:>14} {fin:>15}")
        assert len({r[7] for r in rows}) == 1, "checksum differs between ranks"
        expected = sum(int(round(float(np.random.default_rng(S + r)
                                       .random(500).sum()) * 1e6))
                       for r in range(size))
        assert rows[0][7] == expected
        print(f"all ranks agree; checksum equals global sum {expected}")
    inter.Free(); sub.Free(); shm.Free()


if __name__ == "__main__":
    main()
