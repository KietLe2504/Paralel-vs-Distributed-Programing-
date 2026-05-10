#include "partition.h"
#include "graph.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

void partition_compute(int N, int nprocs, int rank, Partition *part) {
    part->rank   = rank;
    part->nprocs = nprocs;
    part->starts = (int*)safe_malloc((nprocs+1) * sizeof(int), "part.starts");

    int base = N / nprocs;
    int rem  = N % nprocs;
    part->starts[0] = 0;
    for (int r = 0; r < nprocs; r++)
        part->starts[r+1] = part->starts[r] + base + (r < rem ? 1 : 0);

    if (part->starts[nprocs] != N) {
        fprintf(stderr, "[ERROR] Partition mismatch: sum=%d N=%d\n",
                part->starts[nprocs], N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void partition_free(Partition *part) {
    free(part->starts);
    part->starts = NULL;
}

int partition_owner(int v, const Partition *part) {
    int lo = 0, hi = part->nprocs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (v < part->starts[mid+1]) hi = mid;
        else                          lo = mid + 1;
    }
    return lo;
}
