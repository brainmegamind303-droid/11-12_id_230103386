# MPI (mpi4py) Parallel Computing Lab Workbook

Scripts `lab01 … lab14` for the 14 exercises (Parts I–IV).
Every script derives `S = int(sha256(f"{user}@{host}")[:8], 16)` at run time and
prints user, hostname, `S` and the MPI PIDs.

## Run on your own machine
    pip install mpi4py numpy psutil
    ./run_all.sh                    # OpenMPI on few cores: MPI_EXTRA=--oversubscribe ./run_all.sh
    python tools/embed_logs.py      # pastes logs/labNN.log into each module docstring

Per-lab commands are in each file's docstring (e.g. `mpirun -np 6 python lab01_topology.py`).
Lab 2.3 hang demo: `python lab07_collective_sync.py --driver`.
