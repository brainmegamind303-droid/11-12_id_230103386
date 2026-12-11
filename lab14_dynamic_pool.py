r"""Lab 4.4 -- Master-worker dynamic task pool with poison-pill termination.

-np 6: rank 0 scheduler, ranks 1-5 workers.  64 tasks, task t tests
N_t = 10**12 + (S % 10**6) + t*9973 by trial division up to sqrt(N_t)
(cost varies: composites exit early, primes need ~5e5 divisions).
Protocol: rank 0 sends one task to each worker (TAG_WORK), then loops
Probe(ANY_SOURCE) -> recv result -> immediately send next task; when none are
left it answers each finished worker with TAG_STOP (poison pill).  Workers
exit on TAG_STOP.  Reports tasks processed and busy CPU time per worker and
the speedup against a serial baseline run on rank 0 beforehand.  (On a
machine with fewer cores than ranks the speedup is < 1 -- honest result.)

TERMINAL OUTPUT
---------------
<<LOG:lab14>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[4397, 4398, 4399, 4400, 4401, 4402]
64 tasks done, 1 primes; results identical to serial
worker  tasks  busy CPU ms  share %
     1      2        1.224      2.8
     2      9        6.317     14.3
     3     25        0.211      0.5
     4     23       12.009     27.3
     5      5       24.306     55.2
serial baseline : 51.803 ms
parallel (5 workers): 24.642 ms
speedup = 2.10x on 12 logical CPU(s)
<<END LOG>>
"""
import getpass, hashlib, math, os, socket, time
from mpi4py import MPI

TAG_WORK, TAG_STOP = 1, 2
NTASKS = 64


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def smallest_factor(n):
    if n % 2 == 0:
        return 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return d
    return n                                    # prime


def run_task(t, S):
    n = 10**12 + (S % 10**6) + t * 9973
    t0 = time.process_time()
    f = smallest_factor(n)
    return t, n, f, time.process_time() - t0


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 2
    S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)

    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} pids={pids}")
        t0 = MPI.Wtime()
        serial = [run_task(t, S) for t in range(NTASKS)]
        t_serial = MPI.Wtime() - t0
        comm.Barrier()
        t0 = MPI.Wtime()
        nxt = 0
        results, per_cnt, per_busy = {}, {}, {}
        active = 0
        for w in range(1, size):
            if nxt < NTASKS:
                comm.send(nxt, dest=w, tag=TAG_WORK); nxt += 1; active += 1
            else:
                comm.send(None, dest=w, tag=TAG_STOP)
        st = MPI.Status()
        while active:
            comm.Probe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=st)
            w = st.Get_source()
            t, n, f, dt = comm.recv(source=w, tag=st.Get_tag())
            results[t] = (n, f)
            per_cnt[w] = per_cnt.get(w, 0) + 1
            per_busy[w] = per_busy.get(w, 0.0) + dt
            if nxt < NTASKS:
                comm.send(nxt, dest=w, tag=TAG_WORK); nxt += 1
            else:
                comm.send(None, dest=w, tag=TAG_STOP); active -= 1
        t_par = MPI.Wtime() - t0
        assert len(results) == NTASKS
        assert all(results[t] == (r[1], r[2]) for t, r in
                   ((r[0], r) for r in serial)), "parallel != serial"
        primes = sum(1 for n, f in results.values() if f == n)
        print(f"{NTASKS} tasks done, {primes} primes; results identical to serial")
        print(f"{'worker':>6} {'tasks':>6} {'busy CPU ms':>12} {'share %':>8}")
        tot = sum(per_busy.values())
        for w in range(1, size):
            print(f"{w:>6} {per_cnt.get(w,0):>6} {1000*per_busy.get(w,0):>12.3f} "
                  f"{100*per_busy.get(w,0)/tot:>8.1f}")
        print(f"serial baseline : {t_serial*1000:.3f} ms")
        print(f"parallel ({size-1} workers): {t_par*1000:.3f} ms")
        print(f"speedup = {t_serial/t_par:.2f}x on {os.cpu_count()} logical CPU(s)")
    else:
        comm.Barrier()
        st = MPI.Status()
        while True:
            msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=st)
            if st.Get_tag() == TAG_STOP:
                break
            comm.send(run_task(msg, S), dest=0, tag=TAG_WORK)


if __name__ == "__main__":
    main()
