#include "bfs_core.h"
#include "comm.h"
#include "graph.h"
#include "partition.h"
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

static int *top_down_step(const CSRLocal *local,
                           const Partition *part,
                           const int *frontier, int fsize,
                           int *dist, int level,
                           int *next_sz_out) {
    int nprocs = part->nprocs;
    int rank   = part->rank;

    int *send_flat, *send_cnt, *send_displ;
    int  total_send;
    comm_build_send_buffers(local, part, frontier, fsize, dist,
                             &send_flat, &send_cnt, &send_displ, &total_send);

    int  total_recv;
    int *recv_buf = comm_top_down_exchange(send_flat, send_cnt, send_displ,
                                            nprocs, &total_recv);
    free(send_flat); free(send_cnt); free(send_displ);

    comm_print_stats(rank, level, total_send, total_recv, false);

    int max_threads = omp_get_max_threads();
    int **priv_nf   = (int**)safe_malloc(max_threads * sizeof(int*), "td priv_nf");
    int  *priv_nsz  = (int*)safe_calloc(max_threads, sizeof(int),    "td priv_nsz");
    int   chunk     = total_recv / max_threads + 1;
    for (int t = 0; t < max_threads; t++)
        priv_nf[t] = (int*)safe_malloc((chunk + 128) * sizeof(int), "td priv_nf[t]");

    #pragma omp parallel for schedule(dynamic, 128)
    for (int i = 0; i < total_recv; i++) {
        int v = recv_buf[i];
        if (partition_owner(v, part) != rank) continue;
        #ifdef _GNUC_
        if (__sync_bool_compare_and_swap(&dist[v], -1, level + 1)) {
            int tid = omp_get_thread_num();
            priv_nf[tid][priv_nsz[tid]++] = v;
        }
        #else
        #pragma omp critical
        {
            if (dist[v] == -1) {
                dist[v] = level + 1;
                int tid = omp_get_thread_num();
                priv_nf[tid][priv_nsz[tid]++] = v;
            }
        }
        #endif
    }
    free(recv_buf);

    int total_nf = 0;
    for (int t = 0; t < max_threads; t++) total_nf += priv_nsz[t];
    int *next = (int*)safe_malloc((total_nf + 1) * sizeof(int), "td next");
    int pos = 0;
    for (int t = 0; t < max_threads; t++) {
        memcpy(next + pos, priv_nf[t], priv_nsz[t] * sizeof(int));
        pos += priv_nsz[t];
        free(priv_nf[t]);
    }
    free(priv_nf); free(priv_nsz);

    *next_sz_out = total_nf;
    return next;
}

static int *bottom_up_step(const CSRLocal *local,
                            const Partition *part,
                            const int *frontier, int fsize,
                            int *dist, int level,
                            int *next_sz_out) {
    int rank    = part->rank;
    int nprocs  = part->nprocs;
    int N       = PART_N(part);
    int vbeg    = PART_VBEG(part);
    int local_n = local->n_local;

    int  total_f;
    int *all_frontier = comm_gather_frontier(frontier, fsize, nprocs, &total_f);

    comm_print_stats(rank, level, fsize * (int)sizeof(int),
                     total_f * (int)sizeof(int), true);

    int nwords = (N + 63) / 64;
    uint64_t *bitset = (uint64_t*)safe_calloc(nwords, sizeof(uint64_t), "bu bitset");

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < total_f; i++) {
        int v = all_frontier[i];
        #pragma omp atomic
        bitset[v >> 6] |= (1ULL << (v & 63));
    }
    free(all_frontier);

    int *next = (int*)safe_malloc(local_n * sizeof(int), "bu next");
    int  next_sz = 0;
    omp_lock_t lock;
    omp_init_lock(&lock);

    #pragma omp parallel
    {
        int *priv_nf  = (int*)malloc(local_n * sizeof(int));
        int  priv_nsz = 0;

        #pragma omp for schedule(dynamic, 256)
        for (int i = 0; i < local_n; i++) {
            int v = vbeg + i;
            if (dist[v] != -1) continue;
            for (int j = local->offsets[i]; j < local->offsets[i+1]; j++) {
                int w = local->edges[j];
                if (bitset[w >> 6] & (1ULL << (w & 63))) {
                    dist[v] = level + 1;
                    priv_nf[priv_nsz++] = v;
                    break;
                }
            }
        }

        omp_set_lock(&lock);
        memcpy(next + next_sz, priv_nf, priv_nsz * sizeof(int));
        next_sz += priv_nsz;
        omp_unset_lock(&lock);
        free(priv_nf);
    }
    omp_destroy_lock(&lock);
    free(bitset);

    *next_sz_out = next_sz;
    return next;
}

static long long frontier_edge_count(const CSRLocal *local,
                                      const Partition *part,
                                      const int *frontier, int fsize) {
    int vbeg = PART_VBEG(part);
    long long cnt = 0;
    #pragma omp parallel for reduction(+:cnt) schedule(dynamic, 128)
    for (int i = 0; i < fsize; i++) {
        int li = frontier[i] - vbeg;
        cnt += local->offsets[li+1] - local->offsets[li];
    }
    return cnt;
}

BFSResult bfs_run(int root,
                   const CSRLocal *local,
                   const Partition *part,
                   long long M_global) {
    int rank  = part->rank;
    int N     = PART_N(part);

    BFSResult res;
    res.dist     = (int*)safe_malloc(N * sizeof(int), "bfs dist");
    res.n_levels = 0;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) res.dist[i] = -1;

    int root_owner = partition_owner(root, part);
    if (rank == root_owner) res.dist[root] = 0;
    MPI_Bcast(&res.dist[root], 1, MPI_INT, root_owner, MPI_COMM_WORLD);

    int  fsize    = 0;
    int *frontier = (int*)safe_malloc(sizeof(int), "frontier init");
    if (rank == root_owner) { frontier[0] = root; fsize = 1; }

    long long local_fe = frontier_edge_count(local, part, frontier, fsize);
    bool use_bu = false;
    double t0   = MPI_Wtime();
    int level   = 0;

    while (1) {
        long long global_fe = 0;
        int global_fs = comm_global_frontier_size(fsize, local_fe, &global_fe);
        if (global_fs == 0) break;

        if (!use_bu && global_fe > (long long)(M_global / BFS_ALPHA))  use_bu = true;
        else if (use_bu && global_fs < (int)(N / BFS_BETA))             use_bu = false;

        if (rank == 0)
            printf("  Level %3d | %s | frontier=%d\n",
                   level, use_bu ? "BU" : "TD", global_fs);

        int  next_sz = 0;
        int *next    = NULL;

        if (!use_bu)
            next = top_down_step (local, part, frontier, fsize, res.dist, level, &next_sz);
        else
            next = bottom_up_step(local, part, frontier, fsize, res.dist, level, &next_sz);

        free(frontier);
        frontier = next;
        fsize    = next_sz;
        local_fe = frontier_edge_count(local, part, frontier, fsize);
        level++;
    }
    free(frontier);

    res.time_sec = MPI_Wtime() - t0;
    res.n_levels = level;

    comm_sync_dist(res.dist, N);

    int visited = 0;
    #pragma omp parallel for reduction(+:visited)
    for (int v = 0; v < N; v++) if (res.dist[v] >= 0) visited++;
    res.n_visited = visited;

    return res;
}

void bfs_result_free(BFSResult *r) {
    free(r->dist);
    r->dist = NULL;
}

bool bfs_validate(int root, const int *dist_mpi,
                  const CSRGlobal *G, int rank) {
    if (rank != 0) return true;
    if (G->n > 2000000) {
        printf("[VALID] Skip: N=%d > 2M\n", G->n);
        return true;
    }
    int N = G->n;
    int *dist_seq = (int*)safe_malloc(N * sizeof(int), "val dist_seq");
    int *queue    = (int*)safe_malloc(N * sizeof(int), "val queue");
    for (int i = 0; i < N; i++) dist_seq[i] = -1;

    int head = 0, tail = 0;
    dist_seq[root] = 0;
    queue[tail++]  = root;
    while (head < tail) {
        int u = queue[head++];
        for (int j = G->offsets[u]; j < G->offsets[u+1]; j++) {
            int v = G->edges[j];
            if (dist_seq[v] == -1) {
                dist_seq[v] = dist_seq[u] + 1;
                queue[tail++] = v;
            }
        }
    }
    free(queue);

    bool ok = true;
    int  err = 0;
    for (int v = 0; v < N; v++) {
        if (dist_seq[v] != dist_mpi[v]) {
            if (err < 10)
                fprintf(stderr, "[VALID ERR] v=%d seq=%d mpi=%d\n",
                        v, dist_seq[v], dist_mpi[v]);
            err++; ok = false;
        }
    }
    free(dist_seq);

    if (ok) printf("[VALID] ✓ Correct (N=%d)\n", N);
    else    printf("[VALID] ✗ %d errors!\n", err);
    return ok;
}
