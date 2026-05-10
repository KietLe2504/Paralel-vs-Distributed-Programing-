#ifndef GRAPH_H
#define GRAPH_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h> 
typedef struct {
 int n;
 long long m;
 int *offsets;
 int *edges;
} CSRGlobal;
 
typedef struct {
 int n_local;
 int global_start;
 int *offsets;
 int *edges;
 long long m_local;
} CSRLocal;
 
void *safe_malloc(size_t sz, const char *label);
void *safe_calloc(size_t n, size_t sz, const char *label);
 
void csr_global_free(CSRGlobal *g);
void csr_local_free(CSRLocal *l);
 
void read_graph_file(const char *fname, CSRGlobal *G, int rank);
void generate_rmat(int scale, int edgefactor, CSRGlobal *G, int rank);
void generate_erdos_renyi(int N, double p, CSRGlobal *G, int rank);
 
void broadcast_graph(CSRGlobal *G);
void build_local_graph(const CSRGlobal *G, int vbeg, int vend, CSRLocal *local);
 
#endif
