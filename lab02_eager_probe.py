r"""Lab 1.2 -- Eager limit threshold & the synchronous deadlock trap.

Driver mode  (python lab02_eager_probe.py)       : binary search with a
    2-second subprocess watchdog per step; each probe launches
    `mpirun -np 2 python lab02_eager_probe.py --child N`.
Child mode   (--child N)  : both ranks call comm.Send(buf) BEFORE comm.Recv ->
    classic unsafe pattern.  Works only while the message fits the eager
    buffer; above the threshold Send blocks (rendezvous) -> deadlock.
Fix mode     (--fixed N) : same exchange with comm.Sendrecv + SHA-256 check;
    each rank rebuilds the peer's expected buffer from seed S + peer_rank and
    compares digests.

Search: N = 2**k int64 elements, k = 4..20, then bisect between the last
passing and first failing N down to a single element (8 bytes).

TERMINAL OUTPUT
---------------
<<LOG:lab02>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 timeout=2.0s/step
  k= 4 N=      16 bytes=      128 -> ok
  k= 5 N=      32 bytes=      256 -> ok
  k= 6 N=      64 bytes=      512 -> ok
  k= 7 N=     128 bytes=     1024 -> ok
  k= 8 N=     256 bytes=     2048 -> ok
  k= 9 N=     512 bytes=     4096 -> DEADLOCK
  bisect N=     384 bytes=     3072 -> ok
  bisect N=     448 bytes=     3584 -> ok
  bisect N=     480 bytes=     3840 -> ok
  bisect N=     496 bytes=     3968 -> ok
  bisect N=     504 bytes=     4032 -> DEADLOCK
  bisect N=     500 bytes=     4000 -> ok
  bisect N=     502 bytes=     4016 -> ok
  bisect N=     503 bytes=     4024 -> DEADLOCK
RESULT: largest safe N=502 (4016 bytes); first deadlocking N=503 (4024 bytes)
        -> deadlock byte boundary between 4016 and 4024 bytes
Sendrecv fix at N=503: completed
rank0 pid=3288 user=bromate host=DESKTOP-KFLCHBF S=3951451862 N=503 bytes=4024 sha256=8fb0a29b003bc8ce.. match_expected(S+1)=True
rank1 pid=3289 user=bromate host=DESKTOP-KFLCHBF S=3951451862 N=503 bytes=4024 sha256=cd8b0abc62b4846d.. match_expected(S+0)=True
<<END LOG>>
"""
import getpass, hashlib, os, signal, socket, subprocess, sys

TIMEOUT = float(os.environ.get("PROBE_TIMEOUT", "2"))


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def make_buf(seed, n):
    import numpy as np
    return np.random.default_rng(seed).integers(0, 2**62, n, dtype=np.int64)


def child(n, fixed):
    from mpi4py import MPI
    import numpy as np
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    S = machine_seed()
    peer = 1 - rank
    sbuf = make_buf(S + rank, n)
    rbuf = np.empty(n, dtype=np.int64)
    if fixed:
        comm.Sendrecv(sbuf, dest=peer, sendtag=10, recvbuf=rbuf,
                      source=peer, recvtag=10)
    else:
        comm.Send(sbuf, dest=peer, tag=10)      # both block above eager limit
        comm.Recv(rbuf, source=peer, tag=10)
    got = hashlib.sha256(rbuf.tobytes()).hexdigest()
    exp = hashlib.sha256(make_buf(S + peer, n).tobytes()).hexdigest()
    ok = got == exp
    print(f"rank{rank} pid={os.getpid()} user={getpass.getuser()} "
          f"host={socket.gethostname()} S={S} N={n} bytes={8*n} "
          f"sha256={got[:16]}.. match_expected(S+{peer})={ok}", flush=True)
    sys.exit(0 if ok else 3)


def run_probe(n, fixed=False):
    """True if finished within TIMEOUT, False if hung (killed)."""
    flag = "--fixed" if fixed else "--child"
    cmd = ["mpirun", "-np", "2", sys.executable, os.path.abspath(__file__),
           flag, str(n)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=TIMEOUT)
        return p.returncode == 0, out
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return False, ""


def main():
    S = machine_seed()
    print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
          f"timeout={TIMEOUT}s/step")
    ok, _ = run_probe(1)
    if not ok:
        print("baseline N=1 failed; is mpirun usable?")
        sys.exit(1)
    good, bad = None, None
    for k in range(4, 21):
        n = 2 ** k
        ok, _ = run_probe(n)
        print(f"  k={k:2d} N={n:8d} bytes={8*n:9d} -> {'ok' if ok else 'DEADLOCK'}")
        if ok:
            good = n
        else:
            bad = n
            break
    if bad is None:
        print("no deadlock up to 2**20 int64 (8 MiB): eager limit is larger")
        return
    lo = good if good else 1       # largest known passing N
    hi = bad                        # smallest known failing N
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok, _ = run_probe(mid)
        print(f"  bisect N={mid:8d} bytes={8*mid:9d} -> {'ok' if ok else 'DEADLOCK'}")
        lo, hi = (mid, hi) if ok else (lo, mid)
    print(f"RESULT: largest safe N={lo} ({8*lo} bytes); "
          f"first deadlocking N={hi} ({8*hi} bytes)")
    print("        -> deadlock byte boundary between "
          f"{8*lo} and {8*hi} bytes")
    ok, out = run_probe(hi, fixed=True)
    print(f"Sendrecv fix at N={hi}: {'completed' if ok else 'STILL HUNG'}")
    print(out.strip())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--child", "--fixed"):
        child(int(sys.argv[2]), sys.argv[1] == "--fixed")
    else:
        main()
