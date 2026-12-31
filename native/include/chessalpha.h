/* ChessAlpha ABI v7 - M5. Game calls on the same handle must be serialized.
 * All input strings are NUL-terminated UTF-8, copied during the call.
 * All handles are opaque and process-local. Never free a handle with free().
 * Exported entry points use the C calling convention (ctypes.CDLL).
 */
#ifndef CHESSALPHA_ABI_V1_H
#define CHESSALPHA_ABI_V1_H
#include <stdint.h>

#if defined(_WIN32)
#  define CA_CALL __cdecl
#  if defined(CA_BUILD_DLL)
#    define CA_API __declspec(dllexport)
#  else
#    define CA_API __declspec(dllimport)
#  endif
#else
#  define CA_CALL
#  define CA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CA_ABI_VERSION 7u
typedef struct ca_runtime ca_runtime;
typedef struct ca_game ca_game;
typedef struct ca_job ca_job;
enum ca_job_state {
    CA_QUEUED=0, CA_RUNNING=1, CA_DONE=2, CA_CANCELLED=3, CA_FAILED=4
};
enum ca_status {
    CA_OK = 0, CA_BUFFER_SMALL = 1, CA_END = 2, CA_TIMEOUT = 3,
    CA_INVALID = -1, CA_BAD_VERSION = -2, CA_STATE = -3,
    CA_IO = -4, CA_MODEL = -5, CA_INTERNAL = -6
};
typedef struct ca_dataset ca_dataset;
enum ca_dtype {
    CA_U8 = 1, CA_I32 = 2, CA_F32 = 3
};

/* CPU-only, contiguous, native alignment. No pointer survives dataset_next.
 * The first dimension is batch capacity. Unused dimensions are set to 1.
 * Ordered buffers and dimensions are specified in docs/training.md.
 */
typedef struct ca_tensor {
    void *data;
    uint64_t byte_capacity;
    uint32_t dtype;
    uint32_t rank;
    uint32_t shape[4];
} ca_tensor;

CA_API uint32_t CA_CALL ca_abi_version(void);
/* Borrowed thread-local UTF-8 diagnostic until next regular API call. */
CA_API const char *CA_CALL ca_last_error(void);

/* Every creation function sets *out to NULL on failure. Destroy children first. */
CA_API int32_t CA_CALL ca_runtime_create(const char *config_json, ca_runtime **out);
CA_API int32_t CA_CALL ca_runtime_destroy(ca_runtime *runtime);

/* Validate one main line and normalize SAN / ICCS to coordinates. */
CA_API int32_t CA_CALL ca_record_parse(ca_runtime*, const char*, char*, uint64_t, uint64_t*);
CA_API int32_t CA_CALL ca_game_create(ca_runtime *runtime, const char *position_json,
                                      ca_game **out);
CA_API int32_t CA_CALL ca_game_play(ca_game *game, const char *move);
CA_API int32_t CA_CALL ca_game_undo(ca_game *game);
CA_API int32_t CA_CALL ca_game_destroy(ca_game *game);

/* JSON output calls: capacity and *needed include the NUL byte.
 * NULL with capacity 0 queries size. Retry on CA_BUFFER_SMALL.
 */
CA_API int32_t CA_CALL ca_game_snapshot(const ca_game *game, char *dst,
                                       uint64_t capacity, uint64_t *needed);

/* Diagnostic feature indices and full / incremental FP32 scores. */
CA_API int32_t CA_CALL ca_game_evaluate(const ca_game*, char*, uint64_t, uint64_t*);
/* Policy planes, legal actions and optional diagnostic model output. */
/* Six row-major planes supplied by the intersection rules adapter. */
CA_API int32_t CA_CALL ca_placement_policy(const ca_runtime*, const char*, const float*, uint64_t,
                                           char*, uint64_t, uint64_t*);
/* Batched search leaves, contiguous [N,6,H,W] and one result per row. */
CA_API int32_t CA_CALL ca_placement_batch(const ca_runtime*, const char*, const float*, uint64_t,
                                          char*, uint64_t, uint64_t*);
CA_API int32_t CA_CALL ca_game_policy(const ca_game*, char*, uint64_t, uint64_t*);
/* Optional ABI 7 extension. Write one [C,H,W] float32 observation and return
 * the legal move-to-action map as JSON. With check_wins, also list moves
 * winning by immediate adjudication. No inference, no pointer retained. */
CA_API int32_t CA_CALL ca_game_encode(const ca_game*, ca_tensor*, uint32_t check_wins,
                                     char*, uint64_t, uint64_t*);
/* Count legal continuations (depth 0..6), ignoring draw adjudication.
 * When divide == 1, include a count per root move. Same buffer rules as snapshot.
 */
CA_API int32_t CA_CALL ca_game_perft(const ca_game *game, uint32_t depth, uint32_t divide,
                                    char *dst, uint64_t capacity, uint64_t *needed);
/* Selfplay requires a null game. Search copies the current game. Destroy only terminal jobs after readers exit. */
CA_API int32_t CA_CALL ca_job_submit(ca_runtime*, const ca_game*, const char*, ca_job**);
CA_API int32_t CA_CALL ca_job_poll(const ca_job*, uint32_t*, char*, uint64_t, uint64_t*);
CA_API int32_t CA_CALL ca_job_cancel(ca_job*);
CA_API int32_t CA_CALL ca_job_wait(ca_job*, uint32_t timeout_ms);
CA_API int32_t CA_CALL ca_job_destroy(ca_job*);
CA_API int32_t CA_CALL ca_dataset_open(ca_runtime *runtime, const char *config_json,
                                      ca_dataset **out);
/* Validate all buffer shapes, byte capacities, types and counts before writing.
 * Optional buffer 6: float [N,3] (root Q, draw, plies) or [N,4] with
 * RGSC regret in column 4 (-1 if no completed search trajectory).
 * CA_END means no samples remain. A final partial batch returns CA_OK.
 */
CA_API int32_t CA_CALL ca_dataset_next(ca_dataset *dataset, ca_tensor *buffers,
                                      uint32_t count, uint32_t *rows_written);
/* Opaque, versioned iterator state for checkpoint/resume via config_json. */
CA_API int32_t CA_CALL ca_dataset_cursor(const ca_dataset *dataset, char *dst,
                                        uint64_t capacity, uint64_t *needed);
CA_API int32_t CA_CALL ca_dataset_close(ca_dataset *dataset);

#ifdef __cplusplus
}
#endif
#endif
