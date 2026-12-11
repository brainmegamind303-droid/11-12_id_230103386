r"""Lab 3.3 -- 2D halo exchange with a periodic Cartesian topology.

Cart_create on dims = MPI.Compute_dims(size, 2), periods=[True, True],
reorder=True.  Each rank owns a (64,64) interior inside a (66,66) padded array
initialised to (S % 50) + cart_rank*3.14.  250 sweeps of
u' = 0.2*(u + N + S + W + E).  Ghost rows/columns are swapped with
Sendrecv using Shift(0,1) (north/south) and Shift(1,1) (west/east); column
halos are packed into contiguous temporaries.

Conservation: weights sum to 1 and each cell distributes its value to itself
and its four neighbours on a torus, so the global sum is invariant.  Checked
via allreduce at steps 0, 125, 250.  Absolute floating drift scales with the
sum's magnitude (~1e6), so the assertion uses relative drift < 1e-9 (the
absolute drift is printed as well).

TERMINAL OUTPUT  (run -np 6 or -np 9)
---------------
<<LOG:lab10>>
user=bromate host=DESKTOP-KFLCHBF S=3951451862 dims=[3, 2]
  rank 0 pid=4074 coords=[0, 0] neighbours={'N': [2, 0], 'S': [1, 0], 'W': [0, 1], 'E': [0, 1]}
  rank 1 pid=4075 coords=[0, 1] neighbours={'N': [2, 1], 'S': [1, 1], 'W': [0, 0], 'E': [0, 0]}
  rank 2 pid=4076 coords=[1, 0] neighbours={'N': [0, 0], 'S': [2, 0], 'W': [1, 1], 'E': [1, 1]}
  rank 3 pid=4077 coords=[1, 1] neighbours={'N': [0, 1], 'S': [2, 1], 'W': [1, 0], 'E': [1, 0]}
  rank 4 pid=4078 coords=[2, 0] neighbours={'N': [1, 0], 'S': [0, 0], 'W': [2, 1], 'E': [2, 1]}
  rank 5 pid=4079 coords=[2, 1] neighbours={'N': [1, 1], 'S': [0, 1], 'W': [2, 0], 'E': [2, 0]}
step 0 sum = 487833.6 (analytic 487833.60000000003)
step 125 sum = 487833.6000000032 abs drift=3.201e-09 rel drift=6.563e-15
step 250 sum = 487833.6000000066 abs drift=6.636e-09 rel drift=1.360e-14
mass conservation verified at steps 0, 125, 250
<<END LOG>>
"""
import getpass, hashlib, os, socket
import numpy as np
from mpi4py import MPI

NL, STEPS = 64, 250


def machine_seed():
    ident = f"{getpass.getuser()}@{socket.gethostname()}"
    return int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)


def halo_exchange(cart, u, up, down, left, right):
    # rows: send last interior row down, receive top halo from up
    cart.Sendrecv(np.ascontiguousarray(u[NL, 1:-1]), dest=down, sendtag=1,
                  recvbuf=u[0, 1:-1], source=up, recvtag=1)
    cart.Sendrecv(np.ascontiguousarray(u[1, 1:-1]), dest=up, sendtag=2,
                  recvbuf=u[NL + 1, 1:-1], source=down, recvtag=2)
    # columns (non-contiguous -> pack/unpack)
    rcv = np.empty(NL)
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, NL]), dest=right, sendtag=3,
                  recvbuf=rcv, source=left, recvtag=3)
    u[1:-1, 0] = rcv
    cart.Sendrecv(np.ascontiguousarray(u[1:-1, 1]), dest=left, sendtag=4,
                  recvbuf=rcv, source=right, recvtag=4)
    u[1:-1, NL + 1] = rcv


def global_sum(cart, u):
    return cart.allreduce(float(u[1:-1, 1:-1].sum()), op=MPI.SUM)


def main():
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    S = machine_seed()
    dims = MPI.Compute_dims(size, 2)
    cart = comm.Create_cart(dims, periods=[True, True], reorder=True)
    rank = cart.Get_rank()
    coords = cart.Get_coords(rank)
    up, down = cart.Shift(0, 1)         # (source, dest) along dim 0
    left, right = cart.Shift(1, 1)      # (source, dest) along dim 1

    info = (rank, os.getpid(), coords, {"N": cart.Get_coords(up),
            "S": cart.Get_coords(down), "W": cart.Get_coords(left),
            "E": cart.Get_coords(right)})
    allinfo = cart.gather(info, root=0)
    if rank == 0:
        print(f"user={getpass.getuser()} host={socket.gethostname()} S={S} dims={dims}")
        for r, pid, c, nb in sorted(allinfo):
            print(f"  rank {r} pid={pid} coords={c} neighbours={nb}")
    # sanity: periodic wrap
    for name, nbr, d, s in (("N", up, 0, -1), ("S", down, 0, 1),
                            ("W", left, 1, -1), ("E", right, 1, 1)):
        exp = list(coords)
        exp[d] = (exp[d] + s) % dims[d]
        assert cart.Get_coords(nbr) == exp, (rank, name)

    u = np.zeros((NL + 2, NL + 2))
    u[1:-1, 1:-1] = (S % 50) + rank * 3.14
    base = global_sum(cart, u)
    expected = NL * NL * sum((S % 50) + r * 3.14 for r in range(size))
    if rank == 0:
        print(f"step 0 sum = {base!r} (analytic {expected!r})")
    for step in range(1, STEPS + 1):
        halo_exchange(cart, u, up, down, left, right)
        u[1:-1, 1:-1] = 0.2 * (u[1:-1, 1:-1] + u[:-2, 1:-1] + u[2:, 1:-1]
                               + u[1:-1, :-2] + u[1:-1, 2:])
        if step in (125, 250):
            s = global_sum(cart, u)
            drift = abs(s - base)
            if rank == 0:
                print(f"step {step:3d} sum = {s!r} abs drift={drift:.3e} "
                      f"rel drift={drift/abs(base):.3e}")
            assert drift / abs(base) < 1e-9, "mass not conserved"
    if rank == 0:
        print("mass conservation verified at steps 0, 125, 250")
    cart.Free()


if __name__ == "__main__":
    main()
