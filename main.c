#include "graph.h"
#include "partition.h"
#include "bfs_core.h"
#include "comm.h"
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

/* ----------------------------------------------------------------
 * Cấu trúc tham số dòng lệnh
 * ---------------------------------------------------------------- */
typedef enum { SRC_FILE, SRC_RMAT, SRC_ER } GraphSource;

typedef struct {
    GraphSource src;
    char        filename[256];
    int         rmat_scale;
    int         rmat_ef;
    int         er_n;
    double      er_p;
    int         bfs_root;
    char        outfile[256];
    int         bench_runs;
    bool        do_validate;
    bool        print_net;
} RunConfig;

/* ----------------------------------------------------------------
 * Parse tham số dòng lệnh
 * ---------------------------------------------------------------- */
static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s --file <graph.txt>          [options]\n"
        "  %s --rmat <scale> <edgefactor> [options]\n"
        "  %s --er   <N> <p>              [options]\n"
        "\n"
        "Options:\n"
        "  --root     <v>    BFS root vertex         (default: 0)\n"
        "  --out      <f>    Write distances to file\n"
        "  --bench    <k>    Run BFS k times, report TEPS\n"
        "  --validate        Compare with sequential BFS (N <= 2M)\n"
        "  --net             Print per-level network traffic\n",
        prog, prog, prog);
}

static RunConfig parse_args(int argc, char *argv[], int rank) {
    RunConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.bfs_root  = 0;
    cfg.rmat_ef   = 16;
    cfg.bench_runs = 0;

    if (argc < 3) {
        if (rank == 0) usage(argv[0]);
        MPI_Finalize(); exit(1);
    }

    if (!strcmp(argv[1], "--file")) {
        cfg.src = SRC_FILE;
        strncpy(cfg.filename, argv[2], 255);
    } else if (!strcmp(argv[1], "--rmat")) {
        cfg.src        = SRC_RMAT;
        cfg.rmat_scale = atoi(argv[2]);
        cfg.rmat_ef    = (argc > 3 && argv[3][0] != '-') ? atoi(argv[3]) : 16;
    } else if (!strcmp(argv[1], "--er")) {
        cfg.src  = SRC_ER;
        cfg.er_n = atoi(argv[2]);
        cfg.er_p = (argc > 3 && argv[3][0] != '-') ? atof(argv[3]) : 0.001;
    } else {
        if (rank == 0) usage(argv[0]);
        MPI_Finalize(); exit(1);
    }

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--root")     && i+1 < argc) cfg.bfs_root    = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out")      && i+1 < argc) strncpy(cfg.outfile, argv[++i], 255);
        else if (!strcmp(argv[i], "--bench")    && i+1 < argc) cfg.bench_runs  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--validate"))                cfg.do_validate = true;
        else if (!strcmp(argv[i], "--net"))                     cfg.print_net   = true;
    }
    return cfg;
}

/* ----------------------------------------------------------------
 * In banner
 * ---------------------------------------------------------------- */
static void print_banner(int rank, int nprocs, int nthreads,
                          int N, long long M, const RunConfig *cfg) {
    if (rank != 0) return;
    const char *src_str = (cfg->src == SRC_FILE) ? "File" :
                          (cfg->src == SRC_RMAT) ? "RMAT" : "Erdos-Renyi";
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║   Parallel BFS – MPI + OpenMP (5-file ver)  ║\n");
    printf("╠══════════════════════════════════════════════╣\n");
    printf("║  Source      : %-10s                   ║\n", src_str);
    printf("║  MPI procs   : %-6d                       ║\n", nprocs);
    printf("║  OMP threads : %-6d  (total %-6d)       ║\n", nthreads, nprocs*nthreads);
    printf("║  Vertices N  : %-12d               ║\n", N);
    printf("║  Edges    M  : %-12lld               ║\n", M);
    printf("║  BFS root    : %-12d               ║\n", cfg->bfs_root);
    printf("╚══════════════════════════════════════════════╝\n\n");
}

/* ----------------------------------------------------------------
 * Xuất khoảng cách ra file (chỉ rank 0)
 * ---------------------------------------------------------------- */
static void write_distances(const char *outfile,
                             const int *dist, int N, int rank) {
    if (rank != 0 || outfile[0] == '\0') return;
    FILE *fp = fopen(outfile, "w");
    if (!fp) { fprintf(stderr, "[WARN] Cannot open output: %s\n", outfile); return; }
    fprintf(fp, "# vertex\tdistance\n");
    for (int v = 0; v < N; v++) fprintf(fp, "%d\t%d\n", v, dist[v]);
    fclose(fp);
    printf("[OUT] Distances written to '%s'\n", outfile);
}

/* ----------------------------------------------------------------
 * In kết quả BFS + TEPS
 * ---------------------------------------------------------------- */
static void print_result(int rank, int N, long long M,
                          const BFSResult *res, int nprocs, int nthreads) {
    if (rank != 0) return;
    double teps = (res->time_sec > 0) ? (double)M / res->time_sec : 0.0;
    printf("\n┌─────────────────── BFS Result ───────────────────┐\n");
    printf("│  Visited   : %d / %d  (%.1f%%)\n",
           res->n_visited, N, 100.0*res->n_visited/N);
    printf("│  BFS depth : %d levels\n", res->n_levels);
    printf("│  Time      : %.4f s\n", res->time_sec);
    printf("│  TEPS      : %.4e\n", teps);
    printf("│  Procs×Thr : %d × %d = %d\n", nprocs, nthreads, nprocs*nthreads);
    printf("└──────────────────────────────────────────────────┘\n");
}

/* ----------------------------------------------------------------
 * Benchmark: chạy BFS nhiều lần, tính TEPS trung bình
 * ---------------------------------------------------------------- */
static void run_benchmark(int num_runs,
                           const CSRLocal *local,
                           const Partition *part,
                           long long M,
                           int rank, int nthreads __attribute__((unused))) {
    int N = PART_N(part);
    if (rank == 0)
        printf("\n[BENCH] %d runs from random roots...\n", num_runs);

    double *teps_arr = safe_malloc((size_t)num_runs * sizeof(double), "bench teps");
    srand(12345);

    for (int run = 0; run < num_runs; run++) {
        int root = 0;
        if (rank == 0) root = rand() % N;
        MPI_Bcast(&root, 1, MPI_INT, 0, MPI_COMM_WORLD);

        BFSResult res = bfs_run(root, local, part, M);
        double teps   = (res.time_sec > 0) ? (double)M / res.time_sec : 0.0;
        teps_arr[run] = teps;

        if (rank == 0)
            printf("  run %2d | root=%7d | visited=%d | %.4fs | %.3e TEPS\n",
                   run, root, res.n_visited, res.time_sec, teps);

        bfs_result_free(&res);
    }

    if (rank == 0) {
        double sum = 0, sum2 = 0, hsum = 0;
        for (int i = 0; i < num_runs; i++) {
            sum  += teps_arr[i];
            sum2 += teps_arr[i] * teps_arr[i];
            hsum += 1.0 / teps_arr[i];
        }
        double mean   = sum / num_runs;
        double stddev = sqrt(sum2/num_runs - mean*mean);
        double hmean  = num_runs / hsum;

        printf("\n  Arithmetic mean TEPS : %.4e\n", mean);
        printf("  Std deviation TEPS   : %.4e\n", stddev);
        printf("  Harmonic mean TEPS   : %.4e  (Graph500 metric)\n", hmean);
    }
    free(teps_arr);
}

/* ----------------------------------------------------------------
 * main
 * ---------------------------------------------------------------- */
int main(int argc, char *argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED && 0 == 0)
        fprintf(stderr, "[WARN] MPI_THREAD_FUNNELED not fully supported\n");

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    int nthreads = omp_get_max_threads();

    RunConfig cfg = parse_args(argc, argv, rank);

    /* ---- 1. Tạo / đọc đồ thị ---- */
    CSRGlobal G = {0, 0, NULL, NULL};
    switch (cfg.src) {
        case SRC_FILE: read_graph_file(cfg.filename, &G, rank);               break;
        case SRC_RMAT: generate_rmat(cfg.rmat_scale, cfg.rmat_ef, &G, rank);  break;
        case SRC_ER:   generate_erdos_renyi(cfg.er_n, cfg.er_p, &G, rank);    break;
    }

    /* ---- 2. Broadcast đồ thị toàn cục tới mọi rank ---- */
    broadcast_graph(&G);

    /* ---- 3. Phân vùng 1D-block ---- */
    Partition part;
    partition_compute(G.n, nprocs, rank, &part);

    /* ---- 4. Xây đồ thị cục bộ ---- */
    CSRLocal local;
    build_local_graph(&G, PART_VBEG(&part), PART_VEND(&part), &local);

    /* ---- 5. Lưu metadata, giải phóng global (tiết kiệm RAM) ---- */
    int      N = G.n;
    long long M = G.m;

    /* Giữ lại G nếu cần validate (so sánh tuần tự vs song song) */
    CSRGlobal G_keep = G;
    if (!cfg.do_validate) {
        csr_global_free(&G);
        G_keep.offsets = NULL;
        G_keep.edges   = NULL;
    }

    /* ---- 6. In banner ---- */
    print_banner(rank, nprocs, nthreads, N, M, &cfg);

    /* ---- 7. BFS chính ---- */
    if (rank == 0)
        printf("[BFS] Running from root=%d ...\n\n", cfg.bfs_root);

    BFSResult res = bfs_run(cfg.bfs_root, &local, &part, M);

    /* ---- 8. In kết quả ---- */
    print_result(rank, N, M, &res, nprocs, nthreads);

    /* ---- 9. Validate ---- */
    if (cfg.do_validate) {
        G_keep.n = N; G_keep.m = M;
        bfs_validate(cfg.bfs_root, res.dist, &G_keep, rank);
        csr_global_free(&G_keep);
    }

    /* ---- 10. Xuất file kết quả ---- */
    write_distances(cfg.outfile, res.dist, N, rank);

    bfs_result_free(&res);

    /* ---- 11. Benchmark nhiều root ---- */
    if (cfg.bench_runs > 0)
        run_benchmark(cfg.bench_runs, &local, &part, M, rank, nthreads);

    /* ---- 12. Dọn dẹp ---- */
    csr_local_free(&local);
    partition_free(&part);

    MPI_Finalize();
    return 0;
}
