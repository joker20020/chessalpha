/* ChessAlpha ABI v1 - M1. Game calls on the same handle must be serialized.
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

#define CA_ABI_VERSION 1u
typedef struct ca_runtime ca_runtime;
typedef struct ca_game ca_game;
enum ca_status {
    CA_OK = 0, CA_BUFFER_SMALL = 1, CA_END = 2, CA_TIMEOUT = 3,
    CA_INVALID = -1, CA_BAD_VERSION = -2, CA_STATE = -3,
    CA_IO = -4, CA_MODEL = -5, CA_INTERNAL = -6
};
CA_API uint32_t CA_CALL ca_abi_version(void);
/* Borrowed thread-local UTF-8 diagnostic until next regular API call. */
CA_API const char *CA_CALL ca_last_error(void);

/* Every creation function sets *out to NULL on failure. Destroy children first. */
CA_API int32_t CA_CALL ca_runtime_create(const char *config_json, ca_runtime **out);
CA_API int32_t CA_CALL ca_runtime_destroy(ca_runtime *runtime);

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

/* Count legal continuations (depth 0..6), ignoring draw adjudication.
 * When divide == 1, include a count per root move. Same buffer rules as snapshot.
 */
CA_API int32_t CA_CALL ca_game_perft(const ca_game *game, uint32_t depth, uint32_t divide,
                                    char *dst, uint64_t capacity, uint64_t *needed);
#ifdef __cplusplus
}
#endif
#endif
