#include "edge-impulse-sdk/classifier/ei_classifier_config.h"
#if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
// Copyright 2020-2021 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdio.h>
#include <string.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_defs.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_dualcore.h>

#include <edge-impulse-sdk/porting/espressif/ESP-NN/src/common/common_functions.h>

static int16_t *scratch_buffer = NULL;

extern void esp_nn_depthwise_conv_s16_mult8_3x3_esp32s3(const int16_t *input_data,
                                                        const uint16_t input_wd,
                                                        const uint16_t input_ht,
                                                        const uint16_t channels,
                                                        const uint16_t pad_wd,
                                                        const uint16_t pad_ht,
                                                        const uint16_t stride_wd,
                                                        const uint16_t stride_ht,
                                                        const uint16_t ch_mult,
                                                        const int16_t *filter_data,
                                                        const int32_t *bias,
                                                        int8_t *out_data,
                                                        const uint16_t out_wd,
                                                        const uint16_t out_ht,
                                                        const int32_t out_offset,
                                                        const int32_t *out_shift,
                                                        const int32_t *out_mult,
                                                        const int32_t activation_min,
                                                        const int32_t activation_max);

extern void esp_nn_depthwise_conv_s8_mult1_3x3_padded_esp32s3(const int8_t *input_data,
                                                              const uint16_t input_wd,
                                                              const uint16_t input_ht,
                                                              const uint16_t channels,
                                                              const int32_t input_offset,
                                                              const uint16_t stride_wd,
                                                              const uint16_t stride_ht,
                                                              const int8_t *filter_data,
                                                              const int32_t *bias,
                                                              int8_t *out_data,
                                                              const uint16_t out_wd,
                                                              const uint16_t out_ht,
                                                              const int32_t out_offset,
                                                              const int32_t *out_shift,
                                                              const int32_t *out_mult,
                                                              const int32_t activation_min,
                                                              const int32_t activation_max);

extern void esp_nn_depthwise_conv_s16_mult1_3x3_no_pad_esp32s3(const int16_t *input_data,
                                                               const uint16_t input_wd,
                                                               const uint16_t input_ht,
                                                               const uint16_t channels,
                                                               const uint16_t stride_wd,
                                                               const uint16_t stride_ht,
                                                               const int16_t *filter_data,
                                                               const int32_t *bias,
                                                               int8_t *out_data,
                                                               const uint16_t out_wd,
                                                               const uint16_t out_ht,
                                                               const int32_t out_offset,
                                                               const int32_t *out_shift,
                                                               const int32_t *out_mult,
                                                               const int32_t activation_min,
                                                               const int32_t activation_max);

extern void esp_nn_depthwise_conv_s16_mult8_esp32s3(const int16_t *input_data,
                                                    const uint16_t input_wd,
                                                    const uint16_t input_ht,
                                                    const uint16_t channels,
                                                    const uint16_t pad_wd,
                                                    const uint16_t pad_ht,
                                                    const uint16_t stride_wd,
                                                    const uint16_t stride_ht,
                                                    const uint16_t ch_mult,
                                                    const int16_t *filter_data,
                                                    const uint16_t filter_wd,
                                                    const uint16_t filter_ht,
                                                    const int32_t *bias,
                                                    int8_t *out_data,
                                                    const uint16_t out_wd,
                                                    const uint16_t out_ht,
                                                    const int32_t out_offset,
                                                    const int32_t *out_shift,
                                                    const int32_t *out_mult,
                                                    const int32_t activation_min,
                                                    const int32_t activation_max);

extern void esp_nn_depthwise_conv_s16_mult4_esp32s3(const int16_t *input_data,
                                                    const uint16_t input_wd,
                                                    const uint16_t input_ht,
                                                    const uint16_t channels,
                                                    const uint16_t pad_wd,
                                                    const uint16_t pad_ht,
                                                    const uint16_t stride_wd,
                                                    const uint16_t stride_ht,
                                                    const uint16_t ch_mult,
                                                    const int16_t *filter_data,
                                                    const uint16_t filter_wd,
                                                    const uint16_t filter_ht,
                                                    const int32_t *bias,
                                                    int8_t *out_data,
                                                    const uint16_t out_wd,
                                                    const uint16_t out_ht,
                                                    const int32_t out_offset,
                                                    const int32_t *out_shift,
                                                    const int32_t *out_mult,
                                                    const int32_t activation_min,
                                                    const int32_t activation_max);

extern void esp_nn_depthwise_conv_s16_mult1_3x3_esp32s3(const int16_t *input_data,
                                                        const uint16_t input_wd,
                                                        const uint16_t input_ht,
                                                        const uint16_t channels,
                                                        const uint16_t pad_wd,
                                                        const uint16_t pad_ht,
                                                        const uint16_t stride_wd,
                                                        const uint16_t stride_ht,
                                                        const int16_t *filter_data,
                                                        const int32_t *bias,
                                                        int8_t *out_data,
                                                        const uint16_t out_wd,
                                                        const uint16_t out_ht,
                                                        const int32_t out_offset,
                                                        const int32_t *out_shift,
                                                        const int32_t *out_mult,
                                                        const int32_t activation_min,
                                                        const int32_t activation_max);

extern void esp_nn_depthwise_conv_s16_mult1_esp32s3(const int16_t *input_data,
                                                    const uint16_t input_wd,
                                                    const uint16_t input_ht,
                                                    const uint16_t channels,
                                                    const uint16_t pad_wd,
                                                    const uint16_t pad_ht,
                                                    const uint16_t stride_wd,
                                                    const uint16_t stride_ht,
                                                    const int16_t *filter_data,
                                                    const uint16_t filter_wd,
                                                    const uint16_t filter_ht,
                                                    const int32_t *bias,
                                                    int8_t *out_data,
                                                    const uint16_t out_wd,
                                                    const uint16_t out_ht,
                                                    const int32_t out_offset,
                                                    const int32_t *out_shift,
                                                    const int32_t *out_mult,
                                                    const int32_t activation_min,
                                                    const int32_t activation_max);

extern void esp_nn_s8_to_s16_esp32s3(const int8_t *src, int16_t *dst, const int size);

extern void esp_nn_aligned_s8_to_s16_with_offset_esp32s3(const int8_t *src, int16_t *dst,
                                                         const int size, const int32_t offset);

static void esp_nn_depthwise_conv_s8_unrolled(const int8_t *input_data,
                                              const uint16_t input_wd,
                                              const uint16_t input_ht,
                                              const uint16_t channels,
                                              const int32_t input_offset,
                                              const uint16_t pad_wd,
                                              const uint16_t pad_ht,
                                              const uint16_t stride_wd,
                                              const uint16_t stride_ht,
                                              const uint16_t ch_mult,
                                              const int8_t *filter_data,
                                              const uint16_t filter_wd,
                                              const uint16_t filter_ht,
                                              const int32_t *bias,
                                              int8_t *out_data,
                                              const uint16_t out_wd,
                                              const uint16_t out_ht,
                                              const int32_t out_offset,
                                              const int32_t *out_shift,
                                              const int32_t *out_mult,
                                              const int32_t activation_min,
                                              const int32_t activation_max)
{
    int out_idx = 0;
    for (int out_y = 0; out_y < out_ht; out_y++) { //height loop
        const int16_t base_y = (out_y * stride_ht) - pad_ht;
        for (int out_x = 0; out_x < out_wd; out_x++) { //width_loop
            const int16_t base_x = (out_x * stride_wd) - pad_wd;
            for (int ch_idx = 0; ch_idx < channels; ch_idx++) {//channel_loop
                int ch_mult_idx = 0;
                for (; ch_mult_idx < ch_mult - 3; ch_mult_idx += 4) {
                    int32_t result0 = 0, result1 = 0, result2 = 0, result3 = 0;
                    const int out_ch_idx = ch_mult_idx + ch_idx * ch_mult;

                    /* Select filter so as the point doesn't lie outside block */
                    int filter_y_start = max(0, -base_y);
                    int filter_x_start = max(0, -base_x);
                    int filter_y_end = min(filter_ht, input_ht - base_y);
                    int filter_x_end = min(filter_wd, input_wd - base_x);

                    for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                        const int32_t idx_y = base_y + filter_y_idx;
                        for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                            const int32_t idx_x = base_x + filter_x_idx;
                            int32_t input_index = (idx_y * input_wd + idx_x) * channels + ch_idx;
                            int32_t filter_index = (filter_y_idx * filter_wd + filter_x_idx) * (channels * ch_mult) + out_ch_idx;
                            int32_t input_val = input_data[input_index] + input_offset;
                            int32_t filter_val0 = filter_data[filter_index + 0];
                            int32_t filter_val1 = filter_data[filter_index + 1];
                            int32_t filter_val2 = filter_data[filter_index + 2];
                            int32_t filter_val3 = filter_data[filter_index + 3];
                            result0 += input_val * filter_val0;
                            result1 += input_val * filter_val1;
                            result2 += input_val * filter_val2;
                            result3 += input_val * filter_val3;
                        }
                    }
                    if (bias) {
                        result0 += bias[out_ch_idx + 0];
                        result1 += bias[out_ch_idx + 1];
                        result2 += bias[out_ch_idx + 2];
                        result3 += bias[out_ch_idx + 3];
                    }
                    result0 = esp_nn_multiply_by_quantized_mult(result0,
                                out_mult[out_ch_idx + 0], out_shift[out_ch_idx + 0]);
                    result1 = esp_nn_multiply_by_quantized_mult(result1,
                                out_mult[out_ch_idx + 1], out_shift[out_ch_idx + 1]);
                    result2 = esp_nn_multiply_by_quantized_mult(result2,
                                out_mult[out_ch_idx + 2], out_shift[out_ch_idx + 2]);
                    result3 = esp_nn_multiply_by_quantized_mult(result3,
                                out_mult[out_ch_idx + 3], out_shift[out_ch_idx + 3]);

                    result0 += out_offset;
                    result1 += out_offset;
                    result2 += out_offset;
                    result3 += out_offset;

                    result0 = max(result0, activation_min);
                    result1 = max(result1, activation_min);
                    result2 = max(result2, activation_min);
                    result3 = max(result3, activation_min);

                    result0 = min(result0, activation_max);
                    result1 = min(result1, activation_max);
                    result2 = min(result2, activation_max);
                    result3 = min(result3, activation_max);

                    out_data[out_idx++] = result0;
                    out_data[out_idx++] = result1;
                    out_data[out_idx++] = result2;
                    out_data[out_idx++] = result3;
                }

                /* left-over */
                for (; ch_mult_idx < ch_mult; ch_mult_idx++) {
                    int32_t result = 0;
                    const int out_ch_idx = ch_mult_idx + ch_idx * ch_mult;

                    /* Select filter so as the point doesn't lie outside block */
                    int filter_y_start = max(0, -base_y);
                    int filter_x_start = max(0, -base_x);
                    int filter_y_end = min(filter_ht, input_ht - base_y);
                    int filter_x_end = min(filter_wd, input_wd - base_x);

                    for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                        const int32_t idx_y = base_y + filter_y_idx;
                        for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                            const int32_t idx_x = base_x + filter_x_idx;
                            int32_t input_index = (idx_y * input_wd + idx_x) * channels + ch_idx;
                            int32_t filter_index = (filter_y_idx * filter_wd + filter_x_idx) * (channels * ch_mult) + out_ch_idx;
                            int32_t input_val = input_data[input_index] + input_offset;
                            int32_t filter_val = filter_data[filter_index];
                            result += input_val * filter_val;
                        }
                    }
                    if (bias) {
                        result += bias[out_ch_idx];
                    }
                    result = esp_nn_multiply_by_quantized_mult(result, out_mult[out_ch_idx], out_shift[out_ch_idx]);
                    result += out_offset;
                    result = max(result, activation_min);
                    result = min(result, activation_max);

                    out_data[out_idx++] = result;
                }
            }
        }
    }
}

void esp_nn_depthwise_conv_s8_ch_mult1(const int8_t *input_data,
                                       const uint16_t input_wd,
                                       const uint16_t input_ht,
                                       const uint16_t channels,
                                       const int32_t input_offset,
                                       const uint16_t pad_wd,
                                       const uint16_t pad_ht,
                                       const uint16_t stride_wd,
                                       const uint16_t stride_ht,
                                       const int8_t *filter_data,
                                       const uint16_t filter_wd,
                                       const uint16_t filter_ht,
                                       const int32_t *bias,
                                       int8_t *out_data,
                                       const uint16_t out_wd,
                                       const uint16_t out_ht,
                                       const int32_t out_offset,
                                       const int32_t *out_shift,
                                       const int32_t *out_mult,
                                       const int32_t activation_min,
                                       const int32_t activation_max)
{
    int out_idx = 0;
    for (int out_y = 0; out_y < out_ht; out_y++) { //height loop
        const int16_t base_y = (out_y * stride_ht) - pad_ht;
        for (int out_x = 0; out_x < out_wd; out_x++) { //width_loop
            const int16_t base_x = (out_x * stride_wd) - pad_wd;
            for (int ch_idx = 0; ch_idx < channels; ch_idx++) {//channel_loop
                int32_t result = 0;
                /* Select filter so as the point doesn't lie outside block */
                int filter_y_start = max(0, -base_y);
                int filter_x_start = max(0, -base_x);
                int filter_y_end = min(filter_ht, input_ht - base_y);
                int filter_x_end = min(filter_wd, input_wd - base_x);

                for (int filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                    const int32_t idx_y = base_y + filter_y_idx;
                    for (int filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                        const int32_t idx_x = base_x + filter_x_idx;
                        int32_t input_index = (idx_y * input_wd + idx_x) * channels + ch_idx;
                        int32_t filter_index = (filter_y_idx * filter_wd + filter_x_idx) * channels + ch_idx;
                        int32_t input_val = input_data[input_index] + input_offset;
                        int32_t filter_val = filter_data[filter_index];
                        result += input_val * filter_val;
                    }
                }
                if (bias) {
                    result += bias[ch_idx];
                }
                result = esp_nn_multiply_by_quantized_mult(result, out_mult[ch_idx], out_shift[ch_idx]);
                result += out_offset;
                result = max(result, activation_min);
                result = min(result, activation_max);

                out_data[out_idx++] = result;
            }
        }
    }
}

static int can_use_dram_dw3x3(uint16_t input_wd, uint16_t channels,
                              uint16_t ch_mult, uint16_t filter_wd, uint16_t filter_ht,
                              uint16_t pad_wd, uint16_t pad_ht,
                              uint16_t stride_wd, uint16_t out_wd)
{
    if (!esp_nn_dram_ready()) return 0;
    if (!(ch_mult == 1 && (channels % 16 == 0) && filter_wd == 3 && filter_ht == 3)) return 0;
    if (!((pad_wd == 1 && pad_ht == 1) || (pad_wd == 0 && pad_ht == 0))) return 0;
    if ((size_t)9 * channels > ESP_NN_SHARED_FILTER_DRAM_SIZE) return 0;
    if (channels > ESP_NN_MAX_CHANNELS_DRAM) return 0;

    int32_t pad_right = (pad_wd == 1) ? 1 : (((int32_t)(out_wd - 1) * stride_wd + 3) - (int32_t)input_wd);
    if (pad_right < 0) pad_right = 0;
    size_t padded_w = (size_t)input_wd + pad_wd + (size_t)pad_right;
    size_t in3_b = ((size_t)3 * padded_w * channels + 15) & ~(size_t)15;
    size_t out_b = ((size_t)out_wd * channels + 15) & ~(size_t)15;
    return (in3_b + out_b <= ESP_NN_WORKER_DRAM_SIZE);
}

typedef struct {
    const int8_t *input_data;
    int8_t *out_data;
    const int8_t *filter_dram;
    const int32_t *bias_dram;
    const int32_t *shift_dram;
    const int32_t *mult_dram;
    uint16_t input_wd;
    uint16_t input_ht;
    uint16_t channels;
    uint16_t out_wd;
    uint16_t stride_wd;
    uint16_t stride_ht;
    uint16_t pad_left;
    uint16_t pad_top;
    uint16_t pad_right;
    uint16_t padded_w;
    int32_t input_offset;
    int32_t out_offset;
    int32_t activation_min;
    int32_t activation_max;
} dw3x3_dram_ctx_t;

static void dw3x3_dram_worker(int worker_id, int32_t start_y, int32_t end_y, void *arg)
{
    const dw3x3_dram_ctx_t *c = (const dw3x3_dram_ctx_t *)arg;
    uint8_t *wbuf = esp_nn_get_worker_dram(worker_id);
    const size_t row_bytes = (size_t)c->padded_w * c->channels;
    const size_t src_row_bytes = (size_t)c->input_wd * c->channels;
    const size_t in3_b = ((size_t)3 * row_bytes + 15) & ~(size_t)15;
    int8_t *in3_dram = (int8_t *)wbuf;
    int8_t *out_dram = (int8_t *)(wbuf + in3_b);

    const uint8_t pad_val = (uint8_t)(int8_t)(-c->input_offset);
    const size_t pad_left_b = (size_t)c->pad_left * c->channels;
    const size_t pad_right_b = (size_t)c->pad_right * c->channels;
    const size_t out_row_b = (size_t)c->out_wd * c->channels;

    for (int32_t oy = start_y; oy < end_y; oy++) {
        int r_start = 0;
        if (oy > start_y) {
            if (c->stride_ht == 1) {
                memcpy(in3_dram, in3_dram + row_bytes, row_bytes);
                memcpy(in3_dram + row_bytes, in3_dram + 2 * row_bytes, row_bytes);
                r_start = 2;
            } else if (c->stride_ht == 2) {
                memcpy(in3_dram, in3_dram + 2 * row_bytes, row_bytes);
                r_start = 1;
            }
        }
        for (int r = r_start; r < 3; r++) {
            int32_t iy = oy * (int32_t)c->stride_ht - (int32_t)c->pad_top + r;
            int8_t *dst_r = in3_dram + (size_t)r * row_bytes;
            if (iy < 0 || iy >= (int32_t)c->input_ht) {
                memset(dst_r, pad_val, row_bytes);
            } else {
                if (pad_left_b) memset(dst_r, pad_val, pad_left_b);
                memcpy(dst_r + pad_left_b, c->input_data + (size_t)iy * src_row_bytes, src_row_bytes);
                if (pad_right_b) memset(dst_r + pad_left_b + src_row_bytes, pad_val, pad_right_b);
            }
        }

        esp_nn_depthwise_conv_s8_mult1_3x3_padded_esp32s3(
            in3_dram, c->padded_w, 3, c->channels, c->input_offset,
            c->stride_wd, c->stride_ht, c->filter_dram, c->bias_dram,
            out_dram, c->out_wd, 1, c->out_offset,
            c->shift_dram, c->mult_dram, c->activation_min, c->activation_max);

        memcpy(c->out_data + (size_t)oy * out_row_b, out_dram, out_row_b);
    }
}

int esp_nn_get_depthwise_conv_scratch_size_esp32s3(const data_dims_t *input_dims,
                                                   const data_dims_t *filter_dims,
                                                   const data_dims_t *output_dims,
                                                   const dw_conv_params_t *conv_params)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t channels = input_dims->channels;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const uint16_t ch_mult = conv_params->ch_mult;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;

    if (can_use_dram_dw3x3(input_wd, channels, ch_mult, filter_wd, filter_ht,
                           pad_wd, pad_ht, stride_wd, out_wd)) {
        return 32;
    }

    int filter_size = filter_wd * filter_ht * channels * ch_mult;
    int pad_width = 0, pad_height = 0;

    if ((ch_mult == 1) && (channels % 8 == 0) && (filter_wd == 3) && (filter_ht == 3)) {
        if (channels % 16 == 0) {
            if (pad_wd || pad_ht) {
                pad_width = pad_wd * 2;
                pad_height = pad_ht * 2;
            } else {
                // check if we need to pad additionally
                pad_width = (out_wd * stride_wd + filter_wd - 1) - input_wd;
                pad_height = (out_ht * stride_ht + filter_ht - 1) - input_ht;
                // printf("in(%d %d %d), out(%d %d), filter (%d %d) stride (%d %d), pad (%d %d)",
                //         input_wd, input_ht, channels, out_wd, out_ht, filter_wd, filter_ht,
                //         stride_wd, stride_ht, pad_wd, pad_ht);
            }
            if (pad_width || pad_height) {
                int input_size = (input_wd + pad_width) * (input_ht + pad_height) * channels;
                // printf("ask1 %d\n", filter_size + input_size + 16);
                return filter_size + input_size + 16;  // 16 for alignment
            } else {
                // printf("ask2 %d\n", filter_size + 16);
                return filter_size + 16;  // 16 for alignment
            }
        } else {
            int input_size = input_wd * input_ht * channels;
            // printf("ask3 %d\n", 2 * (filter_size + input_size) + 16);
            return  2 * (filter_size + input_size) + 16; // 16 for alignment
        }
    } else if (ch_mult % 4 == 0) {
        int input_size = input_wd * input_ht * channels;
        // printf("ask4 %d\n", 2 * (filter_size + input_size) + 16);
        return  2 * (filter_size + input_size) + 16; // 16 for alignment
    }
    return 32; // just few bytes
}

void esp_nn_set_depthwise_conv_scratch_buf_esp32s3(void *buf)
{
    scratch_buffer = (int16_t *) buf;
}

/**
 * Assumption 1: i/p channels == o/p channels
 * Assumption 2: Pointers are valid
 * Assumption 3: dialation width = 1
 */



void esp_nn_depthwise_conv_s8_esp32s3(const data_dims_t *input_dims,
                                      const int8_t *input_data,
                                      const data_dims_t *filter_dims,
                                      const int8_t *filter_data,
                                      const int32_t *bias,
                                      const data_dims_t *output_dims,
                                      int8_t *out_data,
                                      const dw_conv_params_t *conv_params,
                                      const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const int32_t *out_shift = quant_data->shift;
    const int32_t *out_mult = quant_data->mult;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;
    const uint16_t ch_mult = conv_params->ch_mult;

    int filter_size = filter_wd * filter_ht * channels * ch_mult;

    // Fast path: Zero-copy 3-row DRAM padding + Dual-Core work-stealing
    if (can_use_dram_dw3x3(input_wd, channels, ch_mult, filter_wd, filter_ht,
                           pad_wd, pad_ht, stride_wd, out_wd)) {
        int8_t  *filter_dram = esp_nn_get_shared_filter_dram();
        int32_t *bias_dram   = bias ? esp_nn_get_shared_bias_dram() : NULL;
        int32_t *shift_dram  = esp_nn_get_shared_shift_dram();
        int32_t *mult_dram   = esp_nn_get_shared_mult_dram();

        memcpy(filter_dram, filter_data, (size_t)filter_size);
        if (bias_dram) memcpy(bias_dram, bias, (size_t)channels * sizeof(int32_t));
        memcpy(shift_dram, out_shift, (size_t)channels * sizeof(int32_t));
        memcpy(mult_dram, out_mult, (size_t)channels * sizeof(int32_t));

        int32_t pad_right = (pad_wd == 1) ? 1 : (((int32_t)(out_wd - 1) * stride_wd + 3) - (int32_t)input_wd);
        if (pad_right < 0) pad_right = 0;

        dw3x3_dram_ctx_t ctx = {
            .input_data = input_data,
            .out_data = out_data,
            .filter_dram = filter_dram,
            .bias_dram = bias_dram,
            .shift_dram = shift_dram,
            .mult_dram = mult_dram,
            .input_wd = input_wd,
            .input_ht = input_ht,
            .channels = channels,
            .out_wd = out_wd,
            .stride_wd = stride_wd,
            .stride_ht = stride_ht,
            .pad_left = pad_wd,
            .pad_top = pad_ht,
            .pad_right = (uint16_t)pad_right,
            .padded_w = (uint16_t)(input_wd + pad_wd + pad_right),
            .input_offset = input_offset,
            .out_offset = out_offset,
            .activation_min = activation_min,
            .activation_max = activation_max
        };
        int32_t row_chunk = (out_ht >= 64) ? 8 : ((out_ht >= 32) ? 4 : 2);
        esp_nn_run_parallel(dw3x3_dram_worker, &ctx, (int32_t)out_ht, row_chunk);
        return;
    }

    int align_len = 16 - (filter_size & 15);
    int input_size = input_wd * input_ht * channels;
    int16_t *filter_data16 = scratch_buffer;
    int16_t *input_data16 = scratch_buffer + filter_size + align_len;
    if (scratch_buffer == NULL) {
        printf("esp_nn_depthwise_conv error! scratch_buffer not set!\n");
        return;
    }

    if ((ch_mult == 1) && (channels % 8 == 0)) {
        if ((filter_wd == 3) && (filter_ht == 3)) {
            if ((channels % 16 == 0) && (pad_wd == 1) && (pad_ht == 1)) {
                /* process in 8 bits */
                int8_t *filter_aligned = (int8_t *) scratch_buffer;
                int8_t *input_padded = (int8_t *) scratch_buffer + filter_size + align_len;
                memcpy(filter_aligned, filter_data, filter_size);
                esp_nn_aligned_s8_pad_with_value(input_data, input_padded, input_wd, input_ht, channels,
                                                 -input_offset, pad_wd, pad_ht);
                esp_nn_depthwise_conv_s8_mult1_3x3_padded_esp32s3(input_padded, input_wd + 2 * pad_wd,
                                                                  input_ht + 2 * pad_ht, channels, input_offset,
                                                                  stride_wd, stride_ht, filter_aligned, bias,
                                                                  out_data, out_wd, out_ht, out_offset, out_shift,
                                                                  out_mult, activation_min, activation_max);
            } else if ((channels % 16 == 0) && (pad_wd == 0) && (pad_ht == 0)) {
                /* process in 8 bits */
                int8_t *filter_aligned = (int8_t *) scratch_buffer;
                int8_t *input_padded = (int8_t *) scratch_buffer + filter_size + align_len;

                // check if we need to pad additionally
                int pad_right = (out_wd * stride_wd + filter_wd - 1) - input_wd;
                int pad_bottom = (out_ht * stride_ht + filter_ht - 1) - input_ht;
                if (pad_right || pad_bottom) { // pad right and bottom
                    esp_nn_aligned_s8_pad_end_with_value(input_data, input_padded, input_wd, input_ht,
                                                         channels, -input_offset, pad_right, pad_bottom);
                } else {
                    input_padded = (int8_t *) input_data;
                }
                memcpy(filter_aligned, filter_data, filter_size);
                esp_nn_depthwise_conv_s8_mult1_3x3_padded_esp32s3(input_padded, input_wd + pad_right,
                                                                  input_ht + pad_bottom, channels, input_offset,
                                                                  stride_wd, stride_ht, filter_aligned, bias,
                                                                  out_data, out_wd, out_ht, out_offset, out_shift,
                                                                  out_mult, activation_min, activation_max);
            } else { /* (channels % 8) == 0 */
                esp_nn_s8_to_s16_esp32s3(filter_data, filter_data16, filter_size);
                esp_nn_aligned_s8_to_s16_with_offset_esp32s3(input_data, input_data16, input_size, input_offset);
                esp_nn_depthwise_conv_s16_mult1_3x3_esp32s3(input_data16, input_wd, input_ht, channels,
                                                            pad_wd, pad_ht, stride_wd, stride_ht, filter_data16,
                                                            bias, out_data, out_wd, out_ht, out_offset, out_shift,
                                                            out_mult, activation_min, activation_max);
            }
        } else { // all other ch_mult == 1, `channels % 8 == 0`
            esp_nn_depthwise_conv_s8_ch_mult1(input_data, input_wd, input_ht, channels, input_offset,
                                              pad_wd, pad_ht, stride_wd, stride_ht,
                                              filter_data, filter_wd, filter_ht,
                                              bias, out_data, out_wd, out_ht, out_offset, out_shift,
                                              out_mult, activation_min, activation_max);
        }
    } else if (ch_mult % 8 == 0) {
        esp_nn_s8_to_s16_esp32s3(filter_data, filter_data16, filter_size);
        esp_nn_aligned_s8_to_s16_with_offset_esp32s3(input_data, input_data16, input_size, input_offset);
        if (filter_wd == 3 && filter_ht == 3) {
            esp_nn_depthwise_conv_s16_mult8_3x3_esp32s3(input_data16, input_wd, input_ht, channels,
                                                        pad_wd, pad_ht, stride_wd, stride_ht, ch_mult,
                                                        filter_data16, bias,
                                                        out_data, out_wd, out_ht, out_offset, out_shift,
                                                        out_mult, activation_min, activation_max);
        } else {
            esp_nn_depthwise_conv_s16_mult8_esp32s3(input_data16, input_wd, input_ht, channels,
                                                    pad_wd, pad_ht, stride_wd, stride_ht, ch_mult,
                                                    filter_data16, filter_wd, filter_ht, bias,
                                                    out_data, out_wd, out_ht, out_offset, out_shift,
                                                    out_mult, activation_min, activation_max);
        }
    } else if (ch_mult % 4 == 0) {
        esp_nn_s8_to_s16_esp32s3(filter_data, filter_data16, filter_size);
        esp_nn_aligned_s8_to_s16_with_offset_esp32s3(input_data, input_data16, input_size, input_offset);
        esp_nn_depthwise_conv_s16_mult4_esp32s3(input_data16, input_wd, input_ht, channels,
                                                pad_wd, pad_ht, stride_wd, stride_ht, ch_mult,
                                                filter_data16, filter_wd, filter_ht, bias,
                                                out_data, out_wd, out_ht, out_offset, out_shift,
                                                out_mult, activation_min, activation_max);
    } else {
        esp_nn_depthwise_conv_s8_unrolled(input_data, input_wd, input_ht, channels, input_offset,
                                          pad_wd, pad_ht, stride_wd, stride_ht, ch_mult,
                                          filter_data, filter_wd, filter_ht,
                                          bias, out_data, out_wd, out_ht, out_offset, out_shift,
                                          out_mult, activation_min, activation_max);
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
