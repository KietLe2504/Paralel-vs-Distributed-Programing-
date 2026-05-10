CC       = mpicc
CFLAGS   = -O3 -fopenmp -Wall -Wextra -std=c11
LDFLAGS  = -lm
TARGET   = bfs

SRCS     = main.c graph.c partition.c comm.c bfs_core.c
OBJS     = $(SRCS:.c=.o)
HEADERS  = graph.h partition.h comm.h bfs_core.h

.PHONY: all clean run-rmat run-er run-file help

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

# ── Chạy thử nhanh (local) ─────────────────────────────────────
NP      ?= 4
THREADS ?= 2

run-rmat:
	OMP_NUM_THREADS=$(THREADS) mpirun -np $(NP) ./$(TARGET) \
	    --rmat 18 16 --root 0 --bench 3 --validate

run-er:
	OMP_NUM_THREADS=$(THREADS) mpirun -np $(NP) ./$(TARGET) \
	    --er 50000 0.0002 --root 0 --validate

run-file:
	@[ -f graph.txt ] || { echo "Cần có file graph.txt"; exit 1; }
	OMP_NUM_THREADS=$(THREADS) mpirun -np $(NP) ./$(TARGET) \
	    --file graph.txt --root 0 --out dist.txt --bench 5

# ── Chạy trên cluster (SLURM) ──────────────────────────────────
slurm-submit:
	sbatch job.slurm

# ── Dọn dẹp ────────────────────────────────────────────────────
clean:
	rm -f $(OBJS) $(TARGET) dist.txt

help:
	@echo "Targets: all | run-rmat | run-er | run-file | clean | help"
	@echo "Vars:    NP=<procs>  THREADS=<omp threads per proc>"
	@echo "Example: make run-rmat NP=8 THREADS=4"

