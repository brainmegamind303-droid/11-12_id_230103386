r"""Lab 2.3 -- Collective divergence & conditional-barrier deadlock.

Faulty loop (-np 4):
    for it in 1..499:
        res = abs(sin(S + rank*it))
        if res < 0.05: break           # rank leaves the loop ...
        global_max = comm.allreduce(res, MPI.MAX)   # ... others wait forever
A collective must be entered by *every* rank of the communicator the same
number of times.  The first rank whose residual dips below 0.05 skips the
allreduce of that iteration; the remaining ranks block inside it (hang).

Reproduction: the residual is a pure function of (S, rank, it), so every rank
can compute the first exit iteration of all ranks without communication; the
real hang is demonstrated in a child process killed after a timeout.

Fix: all ranks stay in the loop and decide termination from a *global*
reduction: done = allreduce(res < tol, LAND)  and  gmax = allreduce(res, MAX).
Loop ends for everybody at the same iteration.  An MPI.LOR trace (first
iteration where *any* rank would have exited) is printed for comparison.
Convergence of ALL four residuals simultaneously can be rare; if it never
happens within 499 iterations the run reports that honestly.

TERMINAL OUTPUT  (python lab07_collective_sync.py --driver  = hang demo; mpirun -np 4 python lab07_collective_sync.py = fixed)
---------------
<<LOG:lab07>>
[demo] reproducing hang with a faulty child (timeout 4 s), S=3951451862
[faulty] rank 2 leaves loop at it=4
[faulty] rank 2 finished
[demo] faulty version HUNG -> killed after timeout
user=bromate host=DESKTOP-KFLCHBF S=3951451862 pids=[3792, 3793, 3794, 3795]
first local exit iteration per rank (it with res<0.05): {0: None, 1: 8, 2: 4, 3: 10}
DIVERGENCE: rank 2 would exit first at iteration 4; ranks [0, 1, 3] hang in allreduce of that iteration.
  it=  1 gmax=0.989552 all_below_tol=False
  it=  2 gmax=0.989552 all_below_tol=False
  it=  3 gmax=0.989552 all_below_tol=False
  it=  4 LOR: first iteration where some rank is below tol (faulty code would break here), gmax=0.9896
no simultaneous convergence within 499 iterations; all ranks stop together at it=499, final global residual (MAX) = 9.895525e-01
<<END LOG>>
"""
import getpass, hashlib, os, signal, socket, subprocess, sys
import numpy as np

TOL, MAXIT = 0.05, 499


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def res_of(S, rank, it):
    return abs(np.sin(S + rank * it))


def first_exit(S, rank):
    for it in range(1, MAXIT + 1):
        if res_of(S, rank, it) < TOL:
            return it
    return None


def faulty_child():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, S = comm.Get_rank(), machine_seed()
    for it in range(1, MAXIT + 1):
        res = res_of(S, rank, it)
        if res < TOL:
            print(f"[faulty] rank {rank} leaves loop at it={it}", flush=True)
            break
        comm.allreduce(res, op=MPI.MAX)
    print(f"[faulty] rank {rank} finished", flush=True)


def fixed():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    pids = comm.gather(os.getpid(), root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} pids={pids}")
        exits = {r: first_exit(S, r) for r in range(size)}
        print(f"first local exit iteration per rank (it with res<{TOL}): {exits}")
        valid = {r: v for r, v in exits.items() if v}
        if valid:
            r0 = min(valid, key=valid.get)
            print(f"DIVERGENCE: rank {r0} would exit first at iteration "
                  f"{valid[r0]}; ranks {[r for r in range(size) if r != r0]} "
                  f"hang in allreduce of that iteration.")
        else:
            print("no rank exits early for this S within 499 iterations")
    any_logged = False
    for it in range(1, MAXIT + 1):
        res = res_of(S, rank, it)
        local_ok = bool(res < TOL)
        all_ok = comm.allreduce(local_ok, op=MPI.LAND)
        any_ok = comm.allreduce(local_ok, op=MPI.LOR)
        gmax = comm.allreduce(res, op=MPI.MAX)
        if rank == 0:
            if any_ok and not any_logged:
                print(f"  it={it:3d} LOR: first iteration where some rank "
                      f"is below tol (faulty code would break here), gmax={gmax:.4f}")
                any_logged = True
            if it <= 3:
                print(f"  it={it:3d} gmax={gmax:.6f} all_below_tol={all_ok}")
        if all_ok:
            if rank == 0:
                print(f"SYNCHRONIZED TERMINATION: all ranks stop at iteration "
                      f"{it}; global residual (MAX) = {gmax:.6e} < {TOL}")
            return
    if rank == 0:
        print(f"no simultaneous convergence within {MAXIT} iterations; all "
              f"ranks stop together at it={MAXIT}, final global residual "
              f"(MAX) = {gmax:.6e}")


def main():
    S = machine_seed()
    print(f"[demo] reproducing hang with a faulty child (timeout 4 s), S={S}")
    p = subprocess.Popen(["mpirun", "-np", "4", sys.executable,
                          os.path.abspath(__file__), "--faulty"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=4)
        print(out.strip())
        print("[demo] faulty version terminated (no divergence for this S)")
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        print(out.strip())
        print("[demo] faulty version HUNG -> killed after timeout")


if __name__ == "__main__":
    if "--faulty" in sys.argv:
        faulty_child()
    elif "--driver" in sys.argv:
        main()
    else:
        fixed()
