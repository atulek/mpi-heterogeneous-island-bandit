"""
MPI ring migration and synchronized early-stopping utilities for the
multi-island metaheuristic framework.

Migration protocol:
    - Unidirectional ring topology: rank r sends its top `mrate` individuals to
      (r + 1) mod P and receives from (r - 1) mod P via a single deadlock-free
      MPI.Comm.Sendrecv call.
    - Elitist acceptance: incoming migrants (sorted best-to-worst) are matched
      against the local population's worst individuals and accepted only when
      strictly better.
    - Duplicate rejection: an incoming migrant whose position matches an
      existing individual (within rtol=1e-10, atol=1e-12) is skipped.
"""
import numpy as np
from mpi4py import MPI


def apply_bound(x, varmin, varmax):
    """Clip a solution vector component-wise to [varmin, varmax]."""
    return np.clip(x, varmin, varmax)


def migrate_ring(pop_sorted, mrate, nvar, comm, myrank, psize, itr,
                 pos_key="position", cost_key="cost"):
    """
    Exchange the best `mrate` individuals along a unidirectional MPI ring.

    Parameters
    ----------
    pop_sorted : list of dict
        Local island population sorted in ascending order of `cost_key`.
    mrate : int
        Number of migrants to send and receive.
    nvar : int
        Problem dimensionality.
    comm : MPI.Comm
        MPI communicator spanning all islands.
    myrank : int
        Current MPI rank.
    psize : int
        Total number of MPI ranks (islands).
    itr : int
        Current iteration index used as MPI message tag.

    Returns
    -------
    np.ndarray or None
        Array of shape (mrate, nvar + 1) holding received [position, cost],
        or None if migration is disabled (psize <= 1 or mrate <= 0).
    """
    if psize <= 1 or mrate <= 0:
        return None

    send_buf = np.empty((mrate, nvar + 1), dtype=np.float64)
    for i in range(mrate):
        send_buf[i, :nvar] = pop_sorted[i][pos_key]
        send_buf[i, nvar] = pop_sorted[i][cost_key]

    recv_buf = np.empty((mrate, nvar + 1), dtype=np.float64)

    dest = (myrank + 1) % psize
    source = (myrank - 1) % psize

    comm.Sendrecv(
        sendbuf=send_buf, dest=dest, sendtag=itr,
        recvbuf=recv_buf, source=source, recvtag=itr,
    )
    return recv_buf


def is_migration_step(mrate, minterval, it):
    """Return True when migration should occur at 0-based iteration `it`."""
    return mrate > 0 and it != 0 and (it % minterval == 0)


def perform_migration(pop, bestsol, npop, nvar, mrate, comm, myrank, psize, it,
                      make_ind=None, pos_key="position", cost_key="cost"):
    """
    Sort the local population, exchange migrants along the ring, and apply
    elitist, duplicate-free replacement against the worst local individuals.

    Returns
    -------
    tuple[list[dict], int]
        Updated population list and number of accepted migrants.
    """
    accepted = 0
    pop = sorted(pop, key=lambda s: s[cost_key])
    received = migrate_ring(
        pop, mrate, nvar, comm, myrank, psize, it,
        pos_key=pos_key, cost_key=cost_key,
    )
    if received is not None:
        target_idx = npop - 1
        for idx in range(mrate):
            if target_idx < 0:
                break

            mig_pos = received[idx, :nvar].copy()
            mig_cost = float(received[idx, nvar])

            # Elitist acceptance: since migrants are ordered best-to-worst,
            # if this migrant fails to improve the worst remaining slot, stop.
            if not (mig_cost < pop[target_idx][cost_key]):
                break

            # Duplicate rejection: skip migrants already present in the island
            if any(np.allclose(mig_pos, ind[pos_key], rtol=1e-10, atol=1e-12) for ind in pop):
                continue

            if make_ind is not None:
                pop[target_idx] = make_ind(mig_pos, mig_cost)
            else:
                pop[target_idx] = {"position": mig_pos, "cost": mig_cost}

            if mig_cost < bestsol["cost"]:
                bestsol["position"] = mig_pos.copy()
                bestsol["cost"] = mig_cost

            target_idx -= 1
            accepted += 1

    return pop, accepted


def should_stop_early(bestcost, it, minterval, comm):
    """
    Synchronized early stopping per CEC 2017 convention: once any island
    reaches error 0.0 (< 1e-8), fill the remaining convergence curve with 0.0
    and terminate all ranks together.
    """
    sync_step = minterval if minterval > 0 else 25
    if (it + 1) % sync_step != 0:
        return False

    global_best = comm.allreduce(float(bestcost[it]), op=MPI.MIN)
    if global_best <= 0.0:
        bestcost[it + 1:] = 0.0
        return True
    return False
