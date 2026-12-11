#!/usr/bin/env bash
# Runs every lab, saves terminal output to logs/labXX.log, then (optionally)
# embeds the logs into the module docstrings:  python tools/embed_logs.py
# OpenMPI users: add --oversubscribe where the machine has fewer cores than ranks.
set -u
cd "$(dirname "$0")"
MPIRUN=${MPIRUN:-mpirun}
OPT=${MPI_EXTRA:-}          # e.g. MPI_EXTRA=--oversubscribe
PY=${PYTHON:-python3}
mkdir -p logs
run() { name=$1; shift; echo ">>> $*"; "$@" 2>&1 | tee "logs/$name.log"; }

run lab01 $MPIRUN -np 6 $OPT $PY lab01_topology.py
# second run with pinning (OpenMPI flags; for MPICH use: -bind-to core)
if $MPIRUN --version 2>&1 | grep -qi "open mpi"; then
  run lab01_bound $MPIRUN -np 6 $OPT --map-by slot --bind-to core:overload-allowed $PY lab01_topology.py
else
  run lab01_bound $MPIRUN -np 6 -bind-to core $PY lab01_topology.py
fi
cat logs/lab01_bound.log >> logs/lab01.log
run lab02 $PY lab02_eager_probe.py
run lab03 $MPIRUN -np 4 $OPT $PY lab03_buffer_bench.py
run lab04 $MPIRUN -np 8 $OPT $PY lab04_ring_overlap.py
run lab05 $MPIRUN -np 5 $OPT $PY lab05_tag_forensics.py
{ for p in 3 5 7; do $MPIRUN -np $p $OPT $PY lab06_scatterv_repair.py; done; } 2>&1 | tee logs/lab06.log
{ $PY lab07_collective_sync.py --driver; $MPIRUN -np 4 $OPT $PY lab07_collective_sync.py; } 2>&1 | tee logs/lab07.log
run lab08 $MPIRUN -np 6 $OPT $PY lab08_custom_op.py
run lab09 $MPIRUN -np 8 $OPT $PY lab09_mc_integral.py
run lab10 $MPIRUN -np 6 $OPT $PY lab10_stencil_2d.py
run lab11 $MPIRUN -np 2 $OPT $PY lab11_derived_vector.py
run lab12 $MPIRUN -np 8 $OPT $PY lab12_comm_split.py
run lab13 $MPIRUN -np 4 $OPT $PY lab13_mpi_io.py
run lab14 $MPIRUN -np 6 $OPT $PY lab14_dynamic_pool.py
