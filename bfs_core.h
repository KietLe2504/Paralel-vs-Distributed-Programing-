#ifndef BFS_CORE_H
#define BFS_CORE_H

#include "graph.h"
#include "partition.h"
#include <stdbool.h>

#define BFS_ALPHA 14.0
#define BFS_BETA  24.0

typedef struct {
    int   *dist;
    int    n_visited;
    int    n_levels;
    double time_sec;
} BFSResult;

BFSResult bfs_run(int root,
                  const CSRLocal *local,
                  const Partition *part,
                  long long M_global);

void bfs_result_free(BFSResult *r);

bool bfs_validate(int root, const int *dist_mpi,
                  const CSRGlobal *G, int rank);

#endif
