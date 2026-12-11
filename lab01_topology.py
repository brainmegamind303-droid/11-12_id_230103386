r"""Lab 1.1 -- Process identity, oversubscription & pinning telemetry.

Run:
    mpirun -np 6 python lab01_topology.py                       # normal
    mpirun -np 6 --oversubscribe python lab01_topology.py       # OpenMPI, <6 cores
    mpirun -np 6 --map-by slot --bind-to core python lab01_topology.py  # OpenMPI
    (MPICH/Hydra equivalent: mpiexec -n 6 -bind-to core python lab01_topology.py)

Why the parent-PID structure looks the way it does
--------------------------------------------------
mpirun/mpiexec is a *launcher*: it fork/execs one `python` child per rank.
Therefore every rank's os.getppid() is the PID of the launcher (OpenMPI:
`mpirun`/`prted`; MPICH: `hydra_pmi_proxy`), not of another rank.  All ranks
share the same parent, are siblings, and have distinct PIDs.  Under a
resource manager (SLURM) the parent would be `slurmstepd` instead.

Affinity comparison
-------------------
Without binding the kernel may migrate a rank anywhere, so each rank's
sched_getaffinity mask normally equals all online CPUs (identical sets).
With --bind-to core each rank is pinned to one core (or hardware thread), so
masks become disjoint singletons; with fewer cores than ranks (--oversubscribe)
several ranks share the same core -> masks repeat.  See the captured output.

TERMINAL OUTPUT (paste / embed with tools/embed_logs.py)
--------------------------------------------------------
<<LOG:lab01>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 cpus_online=12 size=6
rank      pid     ppid processor        affinity
   0     4442     4439 DESKTOP-KFLCHBF  0-11
   1     4443     4439 DESKTOP-KFLCHBF  0-11
   2     4444     4439 DESKTOP-KFLCHBF  0-11
   3     4445     4439 DESKTOP-KFLCHBF  0-11
   4     4446     4439 DESKTOP-KFLCHBF  0-11
   5     4447     4439 DESKTOP-KFLCHBF  0-11
distinct parent PIDs: 1 -> [4439]
distinct affinity masks: 1

=== with --map-by slot --bind-to core ===
user=bromate host=DESKTOP-KFLCHBF S=3951451862 cpus_online=12 size=6
rank      pid     ppid processor        affinity
   0     4469     4466 DESKTOP-KFLCHBF  0-1
   1     4470     4466 DESKTOP-KFLCHBF  2-3
   2     4471     4466 DESKTOP-KFLCHBF  4-5
   3     4472     4466 DESKTOP-KFLCHBF  6-7
   4     4473     4466 DESKTOP-KFLCHBF  8-9
   5     4474     4466 DESKTOP-KFLCHBF  10-11
distinct parent PIDs: 1 -> [4466]
distinct affinity masks: 6
<<END LOG>>
"""
import getpass, hashlib, os, socket
from mpi4py import MPI


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:                      # non-Linux fallback
        try:
            import psutil
            return sorted(psutil.Process().cpu_affinity())
        except Exception:
            return ["n/a"]


def compress(cpus):
    """[0,1,2,5] -> '0-2,5'"""
    if not cpus or cpus[0] == "n/a":
        return "n/a"
    out, start, prev = [], cpus[0], cpus[0]
    for c in cpus[1:] + [None]:
        if c is not None and c == prev + 1:
            prev = c
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = c
    return ",".join(out)


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    S = machine_seed()
    info = {"rank": rank, "pid": os.getpid(), "ppid": os.getppid(),
            "proc": MPI.Get_processor_name(), "aff": affinity()}
    allinfo = comm.gather(info, root=0)                 # lowercase = pickle
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} "
              f"cpus_online={os.cpu_count()} size={size}")
        print(f"{'rank':>4} {'pid':>8} {'ppid':>8} {'processor':<16} affinity")
        for d in sorted(allinfo, key=lambda d: d["rank"]):
            print(f"{d['rank']:>4} {d['pid']:>8} {d['ppid']:>8} "
                  f"{d['proc']:<16} {compress(d['aff'])}")
        ppids = {d["ppid"] for d in allinfo}
        masks = {tuple(d["aff"]) for d in allinfo}
        print(f"distinct parent PIDs: {len(ppids)} -> {sorted(ppids)}")
        print(f"distinct affinity masks: {len(masks)}")


if __name__ == "__main__":
    main()
