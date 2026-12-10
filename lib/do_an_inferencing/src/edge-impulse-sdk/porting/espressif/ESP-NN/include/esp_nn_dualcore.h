#ifndef _ESP_NN_DUALCORE_H_
#define _ESP_NN_DUALCORE_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Per-worker internal DRAM scratch buffer size (32 KB x 2 workers = 64 KB total DRAM)
#define ESP_NN_WORKER_DRAM_SIZE 32768
// Shared read-only layer parameters buffer in internal DRAM (filter + bias + shift + mult)
#define ESP_NN_SHARED_FILTER_DRAM_SIZE 8192
#define ESP_NN_MAX_CHANNELS_DRAM 256

typedef void (*esp_nn_parallel_worker_fn_t)(int worker_id, int32_t start_unit, int32_t end_unit, void *ctx);

// Initialize DRAM scratch buffers and dual-core work-stealing helper task on Core 0
void esp_nn_dualcore_init(void);

// Returns 1 if DRAM scratch buffers are ready, 0 otherwise
int esp_nn_dram_ready(void);

// Get 16-byte aligned per-worker internal DRAM buffer (worker_id: 0 or 1, size = ESP_NN_WORKER_DRAM_SIZE)
uint8_t *esp_nn_get_worker_dram(int worker_id);

// Get 16-byte aligned shared internal DRAM buffers for layer weights/quantization params
int8_t  *esp_nn_get_shared_filter_dram(void);
int32_t *esp_nn_get_shared_bias_dram(void);
int32_t *esp_nn_get_shared_shift_dram(void);
int32_t *esp_nn_get_shared_mult_dram(void);

// Execute [0, total_units) in chunks of `chunk_size` across Core 1 (caller) + Core 0 (helper)
// using lock-free atomic work-stealing. Falls back to single-core cleanly if uninitialized.
void esp_nn_run_parallel(esp_nn_parallel_worker_fn_t fn, void *ctx, int32_t total_units, int32_t chunk_size);

#ifdef __cplusplus
}
#endif

#endif // _ESP_NN_DUALCORE_H_
