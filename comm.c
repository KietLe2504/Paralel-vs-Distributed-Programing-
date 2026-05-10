#include "comm.h"
#include "graph.h"
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

CommBuf comm_buf_alloc(int nprocs, int capacity_per_rank) {
    CommBuf cb;
    cb.total  = 0;
    cb.counts = (int*)safe_calloc(nprocs, sizeof(int), "CommBuf.counts");
    cb.displs = (int*)safe_malloc(nprocs * sizeof(int), "CommBuf.displs");
    cb.buf    = (int*)safe_malloc((size_t)nprocs * capacity_per_rank * sizeof(int), "CommBuf.buf");
    return cb;
}

void comm_buf_free(CommBuf *cb) {
    free(cb->counts); cb->counts = NULL;
    free(cb->displs); cb->displs = NULL;
    free(cb->buf);    cb->buf    = NULL;
    cb->total = 0;
}

int *comm_top_down_exchange(const int *send_flat,
                             const int *send_cnt,
                             const int *send_displ,
                             int nprocs,
                             int *recv_total_out) {
    int *recv_cnt   = (int*)safe_malloc(nprocs * sizeof(int), "td recv_cnt");
    int *recv_displ = (int*)safe_malloc(nprocs * sizeof(int), "td recv_displ");
    MPI_Alltoall(send_cnt, 1, MPI_INT, recv_cnt, 1, MPI_INT, MPI_COMM_WORLD);
    recv_displ[0] = 0;
    for (int r = 1; r < nprocs; r++)
        recv_displ[r] = recv_displ[r-1] + recv_cnt[r-1];
    int total_recv = recv_displ[nprocs-1] + recv_cnt[nprocs-1];
    int *recv_buf = (int*)safe_malloc((size_t)(total_recv + 1) * sizeof(int), "td recv_buf");
    MPI_Alltoallv(send_flat, send_cnt, send_displ, MPI_INT,
                  recv_buf, recv_cnt, recv_displ, MPI_INT, MPI_COMM_WORLD);
    free(recv_cnt);
    free(recv_displ);
    *recv_total_out = total_recv;
    return recv_buf;
}

int *comm_gather_frontier(const int *local_frontier,
                           int local_size,
                           int nprocs,
                           int *total_out) {
    int *recv_cnt   = (int*)safe_malloc(nprocs * sizeof(int), "gf recv_cnt");
    int *recv_displ = (int*)safe_malloc(nprocs * sizeof(int), "gf recv_displ");
    MPI_Allgather(&local_size, 1, MPI_INT, recv_cnt, 1, MPI_INT, MPI_COMM_WORLD);
    recv_displ[0] = 0;
    for (int r = 1; r < nprocs; r++)
        recv_displ[r] = recv_displ[r-1] + recv_cnt[r-1];
    int total = recv_displ[nprocs-1] + recv_cnt[nprocs-1];
    int *all_frontier = (int*)safe_malloc((size_t)(total + 1) * sizeof(int), "gf all");
    MPI_Allgatherv(local_frontier, local_size, MPI_INT,
                   all_frontier, recv_cnt, recv_displ, MPI_INT, MPI_COMM_WORLD);
    free(recv_cnt);
    free(recv_displ);
    *total_out = total;
    return all_frontier;
}

void comm_sync_dist(int *dist, int N) {
    MPI_Allreduce(MPI_IN_PLACE, dist, N, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}

int comm_global_frontier_size(int local_fsize,
                               long long local_fedges,
                               long long *global_fedges_out) {
    int send2[2], recv2[2];
    send2[0] = local_fsize;
    send2[1] = (int)(local_fedges > (long long)2e9 ? 2e9 : local_fedges);
    MPI_Allreduce(send2, recv2, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (global_fedges_out) *global_fedges_out = (long long)recv2[1];
    return recv2[0];
}

void comm_build_send_buffers(const CSRLocal *local,
                              const Partition *part,
                              const int *frontier, int fsize,
                              const int *dist,
                              int **send_flat_out,
                              int **send_cnt_out,
                              int **send_displ_out,
                              int  *total_send_out) {
    int nprocs      = part->nprocs;
    int rank        = part->rank;
    int vbeg        = part->starts[rank];
    int max_threads = omp_get_max_threads();

    long long total_possible = 0;
    for (int i = 0; i < fsize; i++) {
        int li = frontier[i] - vbeg;
        total_possible += local->offsets[li+1] - local->offsets[li];
    }
    int per_thread = (int)(total_possible / max_threads) + 256;

    int **priv_cnt = (int**)safe_malloc(max_threads * sizeof(int*), "priv_cnt");
    int **priv_buf = (int**)safe_malloc(max_threads * sizeof(int*), "priv_buf");
    int  *priv_cap = (int*)safe_malloc(max_threads * sizeof(int),  "priv_cap");
    for (int t = 0; t < max_threads; t++) {
        priv_cnt[t] = (int*)safe_calloc(nprocs, sizeof(int), "priv_cnt[t]");
        priv_buf[t] = (int*)safe_malloc((size_t)nprocs * per_thread * sizeof(int), "priv_buf[t]");
        priv_cap[t] = per_thread;
    }

    omp_lock_t *locks = (omp_lock_t*)safe_malloc(nprocs * sizeof(omp_lock_t), "locks");
    for (int r = 0; r < nprocs; r++) omp_init_lock(&locks[r]);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int idx = 0; idx < fsize; idx++) {
        int tid = omp_get_thread_num();
        int u   = frontier[idx];
        int li  = u - vbeg;
        for (int j = local->offsets[li]; j < local->offsets[li+1]; j++) {
            int v = local->edges[j];
            if (dist[v] != -1) continue;
            int owner = partition_owner(v, part);
            omp_set_lock(&locks[owner]);
            int slot = priv_cnt[tid][owner]++;
            priv_buf[tid][owner * priv_cap[tid] + slot] = v;
            omp_unset_lock(&locks[owner]);
        }
    }
    for (int r = 0; r < nprocs; r++) omp_destroy_lock(&locks[r]);
    free(locks);

    int *send_cnt   = (int*)safe_calloc(nprocs, sizeof(int),  "send_cnt");
    int *send_displ = (int*)safe_malloc(nprocs * sizeof(int), "send_displ");
    for (int t = 0; t < max_threads; t++)
        for (int r = 0; r < nprocs; r++)
            send_cnt[r] += priv_cnt[t][r];
    send_displ[0] = 0;
    for (int r = 1; r < nprocs; r++)
        send_displ[r] = send_displ[r-1] + send_cnt[r-1];
    int total_send = send_displ[nprocs-1] + send_cnt[nprocs-1];

    int *send_flat = (int*)safe_malloc((size_t)(total_send + 1) * sizeof(int), "send_flat");
    int *write_pos = (int*)safe_malloc(nprocs * sizeof(int), "write_pos");
    memcpy(write_pos, send_displ, nprocs * sizeof(int));
    for (int t = 0; t < max_threads; t++) {
        for (int r = 0; r < nprocs; r++) {
            int cnt = priv_cnt[t][r];
            if (cnt == 0) continue;
            memcpy(send_flat + write_pos[r],
                   priv_buf[t] + r * priv_cap[t],
                   cnt * sizeof(int));
            write_pos[r] += cnt;
        }
        free(priv_cnt[t]);
        free(priv_buf[t]);
    }
    free(priv_cnt); free(priv_buf); free(priv_cap); free(write_pos);

    *send_flat_out  = send_flat;
    *send_cnt_out   = send_cnt;
    *send_displ_out = send_displ;
    *total_send_out = total_send;
}

void comm_print_stats(int rank, int level, int total_send, int total_recv,
                      bool is_bottom_up) {
    if (rank != 0) return;
    printf("  [NET] level=%3d %s | sent=%ldB recv=%ldB\n",
           level, is_bottom_up ? "BU" : "TD",
           (long)total_send * (long)sizeof(int),
           (long)total_recv * (long)sizeof(int));
}
