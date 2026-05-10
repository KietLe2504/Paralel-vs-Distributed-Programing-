#include "graph.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

void *safe_malloc(size_t sz, const char *label) {
    void *p = malloc(sz);
    if (!p && sz > 0) {
        fprintf(stderr, "[ERROR] malloc fail: %s (%zu bytes)\n", label, sz);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

void *safe_calloc(size_t n, size_t sz, const char *label) {
    void *p = calloc(n, sz);
    if (!p && n > 0 && sz > 0) {
        fprintf(stderr, "[ERROR] calloc fail: %s\n", label);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

void csr_global_free(CSRGlobal *g) {
    free(g->offsets); g->offsets = NULL;
    free(g->edges);   g->edges   = NULL;
    g->n = 0; g->m = 0;
}

void csr_local_free(CSRLocal *l) {
    free(l->offsets); l->offsets = NULL;
    free(l->edges);   l->edges   = NULL;
    l->n_local = 0; l->m_local = 0;
}

static void csr_build_from_edges(CSRGlobal *G, int *eu, int *ev, long long m) {
    G->m = m;
    G->offsets = (int*)safe_calloc(G->n + 1, sizeof(int), "csr offsets");
    for (long long i = 0; i < m; i++) G->offsets[eu[i] + 1]++;
    for (int i = 0; i < G->n; i++) G->offsets[i+1] += G->offsets[i];
    G->edges = (int*)safe_malloc(m * sizeof(int), "csr edges");
    int *pos = (int*)safe_malloc(G->n * sizeof(int), "csr pos");
    memcpy(pos, G->offsets, G->n * sizeof(int));
    for (long long i = 0; i < m; i++) G->edges[pos[eu[i]]++] = ev[i];
    free(pos);
}

void read_graph_file(const char *fname, CSRGlobal *G, int rank) {
    if (rank != 0) return;
    FILE *fp = fopen(fname, "r");
    if (!fp) { fprintf(stderr, "[ERROR] Cannot open: %s\n", fname); MPI_Abort(MPI_COMM_WORLD, 1); }
    long long M;
    if (fscanf(fp, "%d %lld", &G->n, &M) != 2) { fclose(fp); MPI_Abort(MPI_COMM_WORLD, 1); }
    int *eu = (int*)safe_malloc(M * sizeof(int), "file eu");
    int *ev = (int*)safe_malloc(M * sizeof(int), "file ev");
    for (long long i = 0; i < M; i++) {
        if (fscanf(fp, "%d %d", &eu[i], &ev[i]) != 2) {
            fprintf(stderr, "[ERROR] Bad edge at line %lld\n", i);
            fclose(fp); MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    fclose(fp);
    csr_build_from_edges(G, eu, ev, M);
    free(eu); free(ev);
    printf("[FILE] N=%d M=%lld from '%s'\n", G->n, G->m, fname);
}

static uint64_t rmat_state;
static uint64_t xorshift64(void) {
    rmat_state ^= rmat_state << 13;
    rmat_state ^= rmat_state >> 7;
    rmat_state ^= rmat_state << 17;
    return rmat_state;
}
static double rand01(void) {
    return (double)(xorshift64() & 0x000FFFFFFFFFFFFFULL) / (double)0x000FFFFFFFFFFFFFULL;
}

static void rmat_edge(int scale, int *u_out, int *v_out) {
    double a = 0.57, b = 0.19, c = 0.19, d = 0.05;
    int u = 0, v = 0;
    for (int s = 0; s < scale; s++) {
        double r = rand01();
        int bu = 0, bv = 0;
        if      (r < a)         { bu = 0; bv = 0; }
        else if (r < a+b)       { bu = 0; bv = 1; }
        else if (r < a+b+c)     { bu = 1; bv = 0; }
        else                    { bu = 1; bv = 1; }
        u = (u << 1) | bu;
        v = (v << 1) | bv;
        double noise = 0.01;
        a += rand01()*noise - noise/2; if (a < 0.01) a = 0.01;
        b += rand01()*noise - noise/2; if (b < 0.01) b = 0.01;
        c += rand01()*noise - noise/2; if (c < 0.01) c = 0.01;
        d  = 1.0 - a - b - c;         if (d < 0.01) { a*=0.97; b*=0.97; c*=0.97; d=1-a-b-c; }
    }
    *u_out = u; *v_out = v;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(int64_t*)a, y = *(int64_t*)b;
    return (x > y) - (x < y);
}

void generate_rmat(int scale, int edgefactor, CSRGlobal *G, int rank) {
    if (rank != 0) return;
    int N = 1 << scale;
    long long M_req = (long long)edgefactor * N;
    G->n = N;

    rmat_state = (uint64_t)time(NULL) ^ 0xDEADBEEFCAFEULL;

    int *eu = (int*)safe_malloc(2*M_req * sizeof(int), "rmat eu");
    int *ev = (int*)safe_malloc(2*M_req * sizeof(int), "rmat ev");
    long long raw = 0;

    for (long long i = 0; i < M_req; i++) {
        int u, v;
        rmat_edge(scale, &u, &v);
        if (u == v) continue;
        eu[raw] = u; ev[raw] = v; raw++;
        eu[raw] = v; ev[raw] = u; raw++;
    }

    int64_t *packed = (int64_t*)safe_malloc(raw * sizeof(int64_t), "rmat packed");
    for (long long i = 0; i < raw; i++)
        packed[i] = ((int64_t)eu[i] << 32) | (uint32_t)ev[i];
    qsort(packed, raw, sizeof(int64_t), cmp_i64);

    long long uniq = 0;
    for (long long i = 0; i < raw; i++) {
        if (i == 0 || packed[i] != packed[i-1]) {
            eu[uniq] = (int)(packed[i] >> 32);
            ev[uniq] = (int)(packed[i] & 0xFFFFFFFFLL);
            uniq++;
        }
    }
    free(packed);

    csr_build_from_edges(G, eu, ev, uniq);
    free(eu); free(ev);
    printf("[RMAT] scale=%d N=%d M=%lld\n", scale, N, uniq);
}

void generate_erdos_renyi(int N, double p, CSRGlobal *G, int rank) {
    if (rank != 0) return;
    srand((unsigned)time(NULL));
    long long est = (long long)(p * N * (double)N * 2.2);
    int *eu = (int*)safe_malloc(est * sizeof(int), "er eu");
    int *ev = (int*)safe_malloc(est * sizeof(int), "er ev");
    long long m = 0;
    G->n = N;
    for (int u = 0; u < N && m < est-2; u++) {
        for (int v = u+1; v < N && m < est-2; v++) {
            if ((double)rand()/RAND_MAX < p) {
                eu[m]=u; ev[m]=v; m++;
                eu[m]=v; ev[m]=u; m++;
            }
        }
    }
    csr_build_from_edges(G, eu, ev, m);
    free(eu); free(ev);
    printf("[ER] N=%d p=%.5f M=%lld\n", N, p, m);
}

void broadcast_graph(CSRGlobal *G) {
    MPI_Bcast(&G->n, 1, MPI_INT,       0, MPI_COMM_WORLD);
    MPI_Bcast(&G->m, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) {
        G->offsets = (int*)safe_malloc((G->n+1) * sizeof(int), "bcast offsets");
        G->edges   = (int*)safe_malloc(G->m     * sizeof(int), "bcast edges");
    }
    MPI_Bcast(G->offsets, G->n+1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(G->edges,   (int)G->m, MPI_INT, 0, MPI_COMM_WORLD);
}

void build_local_graph(const CSRGlobal *G, int vbeg, int vend, CSRLocal *local) {
    local->n_local     = vend - vbeg;
    local->global_start = vbeg;
    local->offsets = (int*)safe_malloc((local->n_local+1) * sizeof(int), "local offsets");
    local->offsets[0] = 0;
    for (int i = 0; i < local->n_local; i++) {
        int gid = vbeg + i;
        local->offsets[i+1] = local->offsets[i] + (G->offsets[gid+1] - G->offsets[gid]);
    }
    local->m_local = local->offsets[local->n_local];
    local->edges = (int*)safe_malloc(local->m_local * sizeof(int), "local edges");
    for (int i = 0; i < local->n_local; i++) {
        int gid = vbeg + i;
        int deg = G->offsets[gid+1] - G->offsets[gid];
        memcpy(local->edges + local->offsets[i], G->edges + G->offsets[gid], deg * sizeof(int));
    }
}
