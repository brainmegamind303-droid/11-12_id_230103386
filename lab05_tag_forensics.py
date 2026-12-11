r"""Lab 2.1 -- Wildcard tag collision & out-of-order envelope matching.

Faulty pattern (run -np 5): rank 0 receives 8 messages with ANY_SOURCE/ANY_TAG
and files them under (source, step) where `step` is just the arrival counter.
MPI only guarantees non-overtaking *per (sender, receiver, communicator)*; it
guarantees nothing between different senders.  A fast worker's phase-2 message
can therefore be matched before a slow worker's phase-1 message, so a
"step 0..3 = phase 1, step 4..7 = phase 2" assumption silently corrupts the
step-aligned aggregation.

Part A (FAULTY): 20 trials; log how many trials had a phase-2 message arrive
         before some phase-1 message of a *different* worker.
Part B (FIXED) : rank 0 collects phase 1 with comm.Probe(ANY_SOURCE, tag=1)
         until all 4 workers are in, then phase 2 with tag=2.  Arrival order
         inside a phase stays asynchronous (ANY_SOURCE), phases are strictly
         ordered, and the result is deterministic after sorting by source.
Workers add a small random jitter before each send to expose the race.

TERMINAL OUTPUT
---------------
<<LOG:lab05>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3496, 3497, 3498, 3499, 3500]
  trial  0 order(src,phase)=[(4, 1), (4, 2), (1, 1), (2, 1), (2, 2), (3, 1), (1, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  1 order(src,phase)=[(3, 1), (3, 2), (2, 1), (4, 1), (1, 1), (2, 2), (1, 2), (4, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  2 order(src,phase)=[(1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (4, 2), (3, 2), (1, 2)] 
  trial  3 order(src,phase)=[(2, 1), (4, 1), (1, 1), (1, 2), (2, 2), (3, 1), (4, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  4 order(src,phase)=[(3, 1), (4, 1), (2, 1), (3, 2), (2, 2), (1, 1), (4, 2), (1, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  5 order(src,phase)=[(4, 1), (2, 1), (1, 1), (4, 2), (1, 2), (3, 1), (3, 2), (2, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  6 order(src,phase)=[(4, 1), (2, 1), (1, 1), (2, 2), (4, 2), (3, 1), (3, 2), (1, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  7 order(src,phase)=[(1, 1), (2, 1), (1, 2), (3, 1), (3, 2), (4, 1), (4, 2), (2, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial  8 order(src,phase)=[(3, 1), (2, 1), (2, 2), (4, 1), (4, 2), (1, 1), (3, 2), (1, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 10 order(src,phase)=[(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (3, 1), (4, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 12 order(src,phase)=[(1, 1), (1, 2), (4, 1), (2, 1), (4, 2), (2, 2), (3, 1), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 13 order(src,phase)=[(4, 1), (1, 1), (3, 1), (1, 2), (2, 1), (4, 2), (2, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 14 order(src,phase)=[(4, 1), (3, 1), (1, 1), (3, 2), (2, 1), (1, 2), (2, 2), (4, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 15 order(src,phase)=[(1, 1), (4, 1), (2, 1), (1, 2), (3, 1), (4, 2), (2, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
  trial 16 order(src,phase)=[(4, 1), (4, 2), (1, 1), (2, 1), (3, 1), (2, 2), (1, 2), (3, 2)] <-- PHASE 2 BEFORE PHASE 1
FAULTY: 14/20 trials had out-of-order phases (70%)
FIXED : deterministic phase reconstruction correct in all 20 trials: True
        phase1=[(1, 3951451963), (2, 3951452063), (3, 3951452163), (4, 3951452263)]
        phase2=[(1, 3951451964), (2, 3951452064), (3, 3951452164), (4, 3951452264)]
<<END LOG>>
"""
import getpass, hashlib, os, random, socket, time
from mpi4py import MPI

TRIALS = 20


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def worker(comm, rank, S, trial, jitter_rng):
    for phase in (1, 2):
        time.sleep(jitter_rng.random() * 0.004)
        payload = S + rank * 100 + phase
        comm.send(payload, dest=0, tag=phase)


def collector_faulty(comm, nworkers):
    order = []
    results = {}
    for step in range(2 * nworkers):
        st = MPI.Status()
        val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=st)
        results[(st.Get_source(), step)] = val
        order.append((st.Get_source(), st.Get_tag()))
    return order, results


def collector_fixed(comm, nworkers):
    out = {1: {}, 2: {}}
    for phase in (1, 2):
        for _ in range(nworkers):
            st = MPI.Status()
            comm.Probe(source=MPI.ANY_SOURCE, tag=phase, status=st)
            src = st.Get_source()
            out[phase][src] = comm.recv(source=src, tag=phase)
    return out


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    assert size >= 3, "run with -np 5"
    nw = size - 1
    S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)
    jr = random.Random(S + rank)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} pids={pids}")

    bad = 0
    for t in range(TRIALS):
        comm.Barrier()
        if rank == 0:
            order, _ = collector_faulty(comm, nw)
            # corruption: some step < nw holds a phase-2 message
            first_half = order[:nw]
            corrupted = any(tag == 2 for _, tag in first_half)
            bad += corrupted
            if corrupted or t < 3:
                print(f"  trial {t:2d} order(src,phase)={order} "
                      f"{'<-- PHASE 2 BEFORE PHASE 1' if corrupted else ''}")
        else:
            worker(comm, rank, S, t, jr)
    if rank == 0:
        print(f"FAULTY: {bad}/{TRIALS} trials had out-of-order phases "
              f"({100*bad/TRIALS:.0f}%)")

    ok_all = True
    for t in range(TRIALS):
        comm.Barrier()
        if rank == 0:
            out = collector_fixed(comm, nw)
            expect = {ph: {r: S + r * 100 + ph for r in range(1, size)}
                      for ph in (1, 2)}
            ok_all &= (out == expect)
        else:
            worker(comm, rank, S, t, jr)
    if rank == 0:
        print(f"FIXED : deterministic phase reconstruction correct in all "
              f"{TRIALS} trials: {ok_all}")
        print(f"        phase1={sorted(out[1].items())}")
        print(f"        phase2={sorted(out[2].items())}")
    assert (not ok_all) is False


if __name__ == "__main__":
    main()
