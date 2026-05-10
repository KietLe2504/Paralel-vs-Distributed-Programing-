#ifndef COMM_H
#define COMM_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include "graph.h"
#include "partition.h"


/*
 * comm.h – Lớp giao tiếp MPI giữa các tiến trình / máy.
 *
 * Tất cả hàm giao tiếp mạng (Alltoallv, Allgatherv, Allreduce,
 * đồng bộ dist[]) được tập trung ở đây để dễ thay thế
 * backend (ví dụ: chuyển sang UCX hay NCCL sau này).
 *
 * Quy ước:
 *   - Mảng dist[] có kích thước N (toàn cục), mỗi rank sở hữu
 *     đoạn [vbeg, vend) và chỉ ghi vào đó.
 *   - Caller chịu trách nhiệm free() các con trỏ trả về.
 */

/* ----------------------------------------------------------------
 * Cấu trúc nội bộ gói gọn send/recv buffer của một bước Alltoallv.
 * Dùng trong top_down_exchange và được giải phóng tự động bên trong.
 * ---------------------------------------------------------------- */
typedef struct {
    int *buf;
    int *counts;
    int *displs;
    int  total;
} CommBuf;

CommBuf comm_buf_alloc(int nprocs, int capacity_per_rank);
void    comm_buf_free(CommBuf *cb);

/* ----------------------------------------------------------------
 * top_down_exchange:
 *   Gửi danh sách (đỉnh kề chưa thăm) từ mỗi rank đến rank owner
 *   của đỉnh đó, nhận về và trả về recv buffer.
 *
 *   Đầu vào:
 *     send_buf[r]  : mảng đỉnh cần gửi tới rank r
 *     send_cnt[r]  : số phần tử gửi tới rank r
 *   Đầu ra:
 *     recv (malloc'd caller free): danh sách đỉnh nhận được
 *     recv_total   : số phần tử nhận được
 * ---------------------------------------------------------------- */
int *comm_top_down_exchange(const int *send_flat,
                             const int *send_cnt,
                             const int *send_displ,
                             int nprocs,
                             int *recv_total_out);

/* ----------------------------------------------------------------
 * bottom_up_gather:
 *   Mỗi rank broadcast frontier cục bộ của mình.
 *   Trả về mảng toàn bộ frontier (kích thước *total_out),
 *   caller chịu trách nhiệm free().
 * ---------------------------------------------------------------- */
int *comm_gather_frontier(const int *local_frontier,
                           int local_size,
                           int nprocs,
                           int *total_out);

/* ----------------------------------------------------------------
 * comm_sync_dist:
 *   Sau mỗi bước BFS, đồng bộ mảng dist[] giữa các rank.
 *   Dùng MPI_Allreduce MAX: rank nào ghi dist[v] thì các rank
 *   khác nhìn thấy giá trị đó (dist[v] = -1 nếu chưa ghi).
 *   Chỉ gọi khi cần kết quả cuối (tốn kém, không gọi mỗi level).
 * ---------------------------------------------------------------- */
void comm_sync_dist(int *dist, int N);

/* ----------------------------------------------------------------
 * comm_global_frontier_size:
 *   Tổng hợp kích thước frontier toàn cục qua MPI_Allreduce SUM.
 *   Trả về global frontier size, đồng thời điền global_fedges
 *   (tổng số cạnh xuất phát từ frontier, để chọn pha BFS).
 * ---------------------------------------------------------------- */
int comm_global_frontier_size(int local_fsize,
                               long long local_fedges,
                               long long *global_fedges_out);

/* ----------------------------------------------------------------
 * comm_build_send_buffers (OpenMP-parallel):
 *   Từ danh sách frontier và đồ thị cục bộ, xây dựng send buffers
 *   phân loại theo owner của từng đỉnh kề.
 *   Trả về send_flat, send_cnt, send_displ (caller free).
 * ---------------------------------------------------------------- */
void comm_build_send_buffers(const CSRLocal *local,
                              const Partition *part,
                              const int *frontier, int fsize,
                              const int *dist,
                              int **send_flat_out,
                              int **send_cnt_out,
                              int **send_displ_out,
                              int  *total_send_out);

/* ----------------------------------------------------------------
 * comm_print_stats (chỉ rank 0):
 *   In thống kê lưu lượng mạng (bytes gửi/nhận) cho một bước BFS.
 * ---------------------------------------------------------------- */
void comm_print_stats(int rank, int level, int total_send, int total_recv,
                      bool is_bottom_up);

#endif
