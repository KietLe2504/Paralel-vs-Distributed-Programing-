#ifndef PARTITION_H
#define PARTITION_H

typedef struct {
    int  rank;
    int  nprocs;
    int *starts;
} Partition;

void partition_compute(int N, int nprocs, int rank, Partition *part);
void partition_free(Partition *part);

int  partition_owner(int v, const Partition *part);

#define LOCAL_IDX(v, part)  ((v) - (part)->starts[(part)->rank])
#define PART_N(part)        ((part)->starts[(part)->nprocs])
#define PART_VBEG(part)     ((part)->starts[(part)->rank])
#define PART_VEND(part)     ((part)->starts[(part)->rank + 1])

#endif
