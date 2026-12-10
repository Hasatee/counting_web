#include "edge-impulse-sdk/classifier/ei_classifier_config.h"
#if EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
/*
 * SPDX-FileCopyrightText: 2020-2023 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Optimizations strategies used:
 * Below optimizations are capable of any size of input/filter:
 *
 * 1. For filter wdxht = 1x1 (Refer esp_nn_conv_s8_mult8_1x1_esp32s3 function)
 *      - For this specific version, the strategy we employ:
 *          > This particular filter has only the channel
 *              dimension and we have `out_ch` number of such filters.
 *          > We take 8 input lines at a time and transpose those.
 *          > Keep loading and multiplying filter values one by one,
 *              to produce 8 outputs in parallel
 *
 * 2. General version: (Refer esp_nn_conv_s8_filter_aligned_input_padded_esp32s3)
 *      - For all other cases:
 *          > Consider `filter_wd * in_ch` as a single row. These many values can
 *              be continuosly loaded from inputs as well.
 *          > multiply accumulate into a single filter output.
 *          > To speed things up further, we pre-calculate
 *              (filter * in_offset + bias term) earlier and add it at the end of filter
 *
 *      About ((filter * in_offset + bias term)) accumulate term:
 *          > The conv operation before requantization is as follows:
 *              for i in filter_size:
 *                  conv_out += (input + input_offset) * filter;
 *               conv_out += bias
 *
 *          > where input_offset is constant term hence, we can see that
 *              this term can be precalculated as:
 *                  for i in filter_size:
 *                      acc_term += input_offset * filter[i];
 *                  acc_term += bias
 *              OR
 *                   for i in filter_size:
 *                      acc_term += filter[i]; // accumulate filter values
 *                  acc_term = acc_term * input_offset + bias
 *
 *
 * In both the above versions we align the filter if needed, pad the input with
 *       -input_offset if needed and extend the channels to make those multiple
 *       of 8/16 as per function needs
 */

#include <stdio.h>
#include <string.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_defs.h>
#include <edge-impulse-sdk/porting/espressif/ESP-NN/include/esp_nn_dualcore.h>

#include <edge-impulse-sdk/porting/espressif/ESP-NN/src/common/common_functions.h>

static int16_t *scratch_buffer = NULL;

extern void esp_nn_conv_s8_mult8_1x1_esp32s3(
                const int8_t *input_data,
                const uint16_t input_wd,
                const uint16_t input_ht,
                const uint16_t in_channels,
                const int32_t input_offset,
                const int8_t *filter_aligned,
                const int32_t *bias,
                int8_t *out_data,
                const uint16_t out_wd,
                const uint16_t out_ht,
                const uint16_t out_channels,
                const int32_t out_offset,
                const int32_t *out_shift,
                const int32_t *out_mult,
                const int32_t activation_min,
                const int32_t activation_max,
                void *buffer /* scratch buffer */);

extern void esp_nn_conv_s8_filter_aligned_input_padded_esp32s3(
                const int8_t *input_data,
                const uint16_t input_wd,
                const uint16_t input_ht,
                const uint16_t in_channels,
                const int32_t input_offset,
                const uint16_t stride_wd,
                const uint16_t stride_ht,
                const int8_t *filter_data,
                const uint16_t filter_wd,
                const uint16_t filter_ht,
                const int32_t *bias,
                int8_t *out_data,
                const uint16_t out_wd,
                const uint16_t out_ht,
                const uint16_t out_channels,
                const int32_t out_offset,
                const int32_t *out_shift,
                const int32_t *out_mult,
                const int32_t activation_min,
                const int32_t activation_max,
                void *scratch_buffer);

static int can_use_dram_1x1(uint16_t input_wd, uint16_t input_ht,
                            uint16_t in_ch, uint16_t out_ch,
                            uint16_t filter_wd, uint16_t filter_ht,
                            uint16_t pad_wd, uint16_t pad_ht,
                            uint16_t stride_wd, uint16_t stride_ht,
                            uint16_t *out_chunk_px)
{
    if (!esp_nn_dram_ready()) return 0;
    if (!(filter_wd == 1 && filter_ht == 1 && pad_wd == 0 && pad_ht == 0 &&
          stride_wd == 1 && stride_ht == 1)) return 0;
    if ((in_ch & 7) != 0) return 0;
    if ((size_t)in_ch * out_ch > ESP_NN_SHARED_FILTER_DRAM_SIZE) return 0;
    if (out_ch > ESP_NN_MAX_CHANNELS_DRAM) return 0;

    int32_t total_px = (int32_t)input_wd * (int32_t)input_ht;
    uint16_t chunk_px = (total_px >= 2048) ? 128 : 64;
    while (chunk_px >= 16) {
        size_t in_b  = ((size_t)chunk_px * in_ch + 15) & ~(size_t)15;
        size_t out_b = ((size_t)chunk_px * out_ch + 15) & ~(size_t)15;
        size_t tr_b  = (size_t)2 * 8 * in_ch + 32;
        if (in_b + out_b + tr_b <= ESP_NN_WORKER_DRAM_SIZE) {
            if (out_chunk_px) *out_chunk_px = chunk_px;
            return 1;
        }
        chunk_px >>= 1;
    }
    return 0;
}

static int can_use_dram_3x3_im2col(uint16_t input_wd, uint16_t in_ch,
                                   uint16_t filter_wd, uint16_t filter_ht,
                                   uint16_t pad_wd, uint16_t stride_wd,
                                   uint16_t out_wd, uint16_t out_ch)
{
    if (!esp_nn_dram_ready()) return 0;
    if (!(filter_wd == 3 && filter_ht == 3 && in_ch <= 8)) return 0;
    if (out_ch > ESP_NN_MAX_CHANNELS_DRAM) return 0;
    size_t patch_len = (size_t)9 * in_ch;
    size_t padded_ch = (patch_len + 7) & ~(size_t)7;
    if (padded_ch * out_ch > ESP_NN_SHARED_FILTER_DRAM_SIZE) return 0;

    int32_t pad_right = ((int32_t)(out_wd - 1) * stride_wd + 3) - (int32_t)input_wd - (int32_t)pad_wd;
    if (pad_right < 0) pad_right = 0;
    size_t padded_w = (size_t)input_wd + pad_wd + (size_t)pad_right;

    size_t in3_b    = ((size_t)3 * padded_w * in_ch + 15) & ~(size_t)15;
    size_t im2col_b = ((size_t)out_wd * padded_ch + 15) & ~(size_t)15;
    size_t out_b    = ((size_t)out_wd * out_ch + 15) & ~(size_t)15;
    size_t tr_b     = (size_t)2 * 8 * padded_ch + 32;
    return (in3_b + im2col_b + out_b + tr_b <= ESP_NN_WORKER_DRAM_SIZE);
}

typedef struct {
    const int8_t *input;
    int8_t *out_data;
    const int8_t *filter_dram;
    const int32_t *bias_dram;
    const int32_t *shift_dram;
    const int32_t *mult_dram;
    uint16_t in_ch;
    uint16_t out_ch;
    uint16_t chunk_px;
    int32_t input_offset;
    int32_t out_offset;
    int32_t activation_min;
    int32_t activation_max;
} conv1x1_dram_ctx_t;

static void conv1x1_dram_worker(int worker_id, int32_t start_px, int32_t end_px, void *arg)
{
    const conv1x1_dram_ctx_t *c = (const conv1x1_dram_ctx_t *)arg;
    uint8_t *wbuf = esp_nn_get_worker_dram(worker_id);
    const size_t in_b  = ((size_t)c->chunk_px * c->in_ch + 15) & ~(size_t)15;
    const size_t out_b = ((size_t)c->chunk_px * c->out_ch + 15) & ~(size_t)15;
    int8_t *in_dram = (int8_t *)wbuf;
    int8_t *out_dram = (int8_t *)(wbuf + in_b);
    void *tr_dram = (void *)(wbuf + in_b + out_b);

    int32_t px = start_px;
    while (px < end_px) {
        uint16_t n = (uint16_t)((end_px - px > c->chunk_px) ? c->chunk_px : (end_px - px));
        memcpy(in_dram, c->input + (size_t)px * c->in_ch, (size_t)n * c->in_ch);
        esp_nn_conv_s8_mult8_1x1_esp32s3(
            in_dram, n, 1, c->in_ch, c->input_offset,
            c->filter_dram, c->bias_dram, out_dram, n, 1, c->out_ch, c->out_offset,
            c->shift_dram, c->mult_dram, c->activation_min, c->activation_max, tr_dram);
        memcpy(c->out_data + (size_t)px * c->out_ch, out_dram, (size_t)n * c->out_ch);
        px += n;
    }
}

typedef struct {
    const int8_t *input;
    int8_t *out_data;
    const int8_t *filter_dram;
    const int32_t *bias_dram;
    const int32_t *shift_dram;
    const int32_t *mult_dram;
    uint16_t input_wd;
    uint16_t input_ht;
    uint16_t in_ch;
    uint16_t out_wd;
    uint16_t out_ch;
    uint16_t stride_wd;
    uint16_t stride_ht;
    uint16_t pad_left;
    uint16_t pad_top;
    uint16_t pad_right;
    uint16_t padded_w;
    uint16_t padded_ch;
    int32_t input_offset;
    int32_t out_offset;
    int32_t activation_min;
    int32_t activation_max;
} conv3x3_im2col_ctx_t;

static void conv3x3_im2col_worker(int worker_id, int32_t start_y, int32_t end_y, void *arg)
{
    const conv3x3_im2col_ctx_t *c = (const conv3x3_im2col_ctx_t *)arg;
    uint8_t *wbuf = esp_nn_get_worker_dram(worker_id);
    const size_t row_bytes = (size_t)c->padded_w * c->in_ch;
    const size_t src_row_bytes = (size_t)c->input_wd * c->in_ch;
    const size_t in3_b    = ((size_t)3 * row_bytes + 15) & ~(size_t)15;
    const size_t im2col_b = ((size_t)c->out_wd * c->padded_ch + 15) & ~(size_t)15;
    const size_t out_b    = ((size_t)c->out_wd * c->out_ch + 15) & ~(size_t)15;

    int8_t *in3_dram    = (int8_t *)wbuf;
    int8_t *im2col_dram = (int8_t *)(wbuf + in3_b);
    int8_t *out_dram    = (int8_t *)(wbuf + in3_b + im2col_b);
    void   *tr_dram     = (void   *)(wbuf + in3_b + im2col_b + out_b);

    const uint8_t pad_val = (uint8_t)(int8_t)(-c->input_offset);
    const size_t pad_left_b = (size_t)c->pad_left * c->in_ch;
    const size_t pad_right_b = (size_t)c->pad_right * c->in_ch;
    const size_t patch_row_b = (size_t)3 * c->in_ch;
    const size_t stride_x_b = (size_t)c->stride_wd * c->in_ch;
    const size_t tail_zero_b = (size_t)c->padded_ch - (size_t)9 * c->in_ch;

    for (int32_t oy = start_y; oy < end_y; oy++) {
        // Fill 3 padded input rows in internal DRAM, reusing overlapping rows from previous oy to cut PSRAM reads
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
                memcpy(dst_r + pad_left_b, c->input + (size_t)iy * src_row_bytes, src_row_bytes);
                if (pad_right_b) memset(dst_r + pad_left_b + src_row_bytes, pad_val, pad_right_b);
            }
        }

        // Fast inline im2col pack for the entire row into DRAM (zero memcpy call overhead!)
        const int8_t *r0 = in3_dram;
        const int8_t *r1 = in3_dram + row_bytes;
        const int8_t *r2 = in3_dram + 2 * row_bytes;
        int8_t *dst_p = im2col_dram;

        if (c->in_ch == 3 && c->padded_ch == 32) {
            for (uint16_t ox = 0; ox < c->out_wd; ox++) {
                dst_p[0]  = r0[0]; dst_p[1]  = r0[1]; dst_p[2]  = r0[2];
                dst_p[3]  = r0[3]; dst_p[4]  = r0[4]; dst_p[5]  = r0[5];
                dst_p[6]  = r0[6]; dst_p[7]  = r0[7]; dst_p[8]  = r0[8];
                dst_p[9]  = r1[0]; dst_p[10] = r1[1]; dst_p[11] = r1[2];
                dst_p[12] = r1[3]; dst_p[13] = r1[4]; dst_p[14] = r1[5];
                dst_p[15] = r1[6]; dst_p[16] = r1[7]; dst_p[17] = r1[8];
                dst_p[18] = r2[0]; dst_p[19] = r2[1]; dst_p[20] = r2[2];
                dst_p[21] = r2[3]; dst_p[22] = r2[4]; dst_p[23] = r2[5];
                dst_p[24] = r2[6]; dst_p[25] = r2[7]; dst_p[26] = r2[8];
                dst_p[27] = 0;
                *(uint32_t *)(dst_p + 28) = 0;
                r0 += stride_x_b;
                r1 += stride_x_b;
                r2 += stride_x_b;
                dst_p += 32;
            }
        } else {
            for (uint16_t ox = 0; ox < c->out_wd; ox++) {
                memcpy(dst_p,                   r0, patch_row_b);
                memcpy(dst_p + patch_row_b,     r1, patch_row_b);
                memcpy(dst_p + 2 * patch_row_b, r2, patch_row_b);
                if (tail_zero_b) memset(dst_p + 3 * patch_row_b, 0, tail_zero_b);
                r0 += stride_x_b;
                r1 += stride_x_b;
                r2 += stride_x_b;
                dst_p += c->padded_ch;
            }
        }

        // Run ESP-NN PIE SIMD 1x1 mult8 kernel 100% in internal DRAM
        esp_nn_conv_s8_mult8_1x1_esp32s3(
            im2col_dram, c->out_wd, 1, c->padded_ch, c->input_offset,
            c->filter_dram, c->bias_dram, out_dram, c->out_wd, 1, c->out_ch, c->out_offset,
            c->shift_dram, c->mult_dram, c->activation_min, c->activation_max, tr_dram);

        memcpy(c->out_data + (size_t)oy * c->out_wd * c->out_ch, out_dram, (size_t)c->out_wd * c->out_ch);
    }
}

int esp_nn_get_conv_scratch_size_esp32s3(const data_dims_t *input_dims,
                                         const data_dims_t *filter_dims,
                                         const data_dims_t *output_dims,
                                         const conv_params_t *conv_params)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t in_ch = input_dims->channels;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ch = output_dims->channels;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;

    if (can_use_dram_1x1(input_wd, input_ht, in_ch, out_ch, filter_wd, filter_ht, pad_wd, pad_ht, stride_wd, stride_ht, NULL) ||
        can_use_dram_3x3_im2col(input_wd, in_ch, filter_wd, filter_ht, pad_wd, stride_wd, out_wd, out_ch)) {
        return 32;
    }

    int new_channels = (in_ch + 7) & ~7;

    int input_scratch = input_wd * input_ht * in_ch;
    int filter_scratch = filter_wd * filter_ht * in_ch * out_ch;

    int align_buf_size = 32; /* extra buffer for alignment */
    if ((filter_wd == 1 && filter_ht == 1 && pad_wd == 0 && pad_ht == 0) &&
            (stride_wd == 1 && stride_ht == 1)) {
        int transpose_buf_size = 2 * (8 * new_channels); /* to store intermediate data */
        if (input_wd * input_ht < 8) {
            transpose_buf_size = 0; // not using this for leftover
        }
        if (in_ch % 8) {
            input_scratch = input_wd * input_ht * new_channels;
        } else {
            input_scratch = 0;
        }
        filter_scratch = new_channels * out_ch;
        return input_scratch + filter_scratch + transpose_buf_size + align_buf_size;
    } else {
        new_channels = (in_ch + 15) & ~15;
        if (pad_wd == 0 && pad_ht == 0) {
            input_scratch = 0;
        } else {
            input_scratch = (input_wd + 2 * pad_wd) * (input_ht + 2 * pad_ht) * in_ch;
        }
        filter_scratch = filter_wd * filter_ht * new_channels * out_ch;
        int offset_acc_scratch = out_ch * 4;
        return input_scratch + filter_scratch + align_buf_size + offset_acc_scratch;
    }
    return align_buf_size;
}

void esp_nn_set_conv_scratch_buf_esp32s3(void *buf)
{
    scratch_buffer = (int16_t *) buf;
}

void esp_nn_conv_s8_esp32s3(const data_dims_t *input_dims,
                            const int8_t *input,
                            const data_dims_t *filter_dims,
                            const int8_t *filter_data,
                            const int32_t *bias,
                            const data_dims_t *output_dims,
                            int8_t *out_data,
                            const conv_params_t *conv_params,
                            const quant_data_t *quant_data)
{
    if (scratch_buffer == NULL) {
        printf("esp_nn_conv error! scratch_buffer not set!\n");
        return;
    }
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
    const uint16_t out_channels = output_dims->channels;
    const int32_t *out_shift = quant_data->shift;
    const int32_t *out_mult = quant_data->mult;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    int filter_size = filter_wd * filter_ht * channels * out_channels;

    // Fast path 1: 1x1 Conv2D in internal DRAM + Dual-Core work-stealing
    uint16_t dram_chunk_px = 0;
    if (can_use_dram_1x1(input_wd, input_ht, channels, out_channels, filter_wd, filter_ht,
                         pad_wd, pad_ht, stride_wd, stride_ht, &dram_chunk_px)) {
        int8_t  *filter_dram = esp_nn_get_shared_filter_dram();
        int32_t *bias_dram   = bias ? esp_nn_get_shared_bias_dram() : NULL;
        int32_t *shift_dram  = esp_nn_get_shared_shift_dram();
        int32_t *mult_dram   = esp_nn_get_shared_mult_dram();

        memcpy(filter_dram, filter_data, (size_t)filter_size);
        if (bias_dram) memcpy(bias_dram, bias, (size_t)out_channels * sizeof(int32_t));
        memcpy(shift_dram, out_shift, (size_t)out_channels * sizeof(int32_t));
        memcpy(mult_dram, out_mult, (size_t)out_channels * sizeof(int32_t));

        conv1x1_dram_ctx_t ctx = {
            .input = input,
            .out_data = out_data,
            .filter_dram = filter_dram,
            .bias_dram = bias_dram,
            .shift_dram = shift_dram,
            .mult_dram = mult_dram,
            .in_ch = channels,
            .out_ch = out_channels,
            .chunk_px = dram_chunk_px,
            .input_offset = input_offset,
            .out_offset = out_offset,
            .activation_min = activation_min,
            .activation_max = activation_max
        };
        int32_t total_px = (int32_t)input_wd * (int32_t)input_ht;
        esp_nn_run_parallel(conv1x1_dram_worker, &ctx, total_px, (int32_t)dram_chunk_px);
        return;
    }

    // Fast path 2: 3x3 Conv2D (small in_ch, e.g. RGB Layer 0) via DRAM 3-row im2col -> mult8_1x1 SIMD + Dual-Core
    if (can_use_dram_3x3_im2col(input_wd, channels, filter_wd, filter_ht,
                                pad_wd, stride_wd, out_wd, out_channels)) {
        size_t patch_len = (size_t)9 * channels;
        uint16_t padded_ch = (uint16_t)((patch_len + 7) & ~(size_t)7);
        int8_t  *filter_dram = esp_nn_get_shared_filter_dram();
        int32_t *bias_dram   = bias ? esp_nn_get_shared_bias_dram() : NULL;
        int32_t *shift_dram  = esp_nn_get_shared_shift_dram();
        int32_t *mult_dram   = esp_nn_get_shared_mult_dram();

        for (uint16_t oc = 0; oc < out_channels; oc++) {
            int8_t *dst_f = filter_dram + (size_t)oc * padded_ch;
            memcpy(dst_f, filter_data + (size_t)oc * patch_len, patch_len);
            if (padded_ch > patch_len) {
                memset(dst_f + patch_len, 0, padded_ch - patch_len);
            }
        }
        if (bias_dram) memcpy(bias_dram, bias, (size_t)out_channels * sizeof(int32_t));
        memcpy(shift_dram, out_shift, (size_t)out_channels * sizeof(int32_t));
        memcpy(mult_dram, out_mult, (size_t)out_channels * sizeof(int32_t));

        int32_t pad_right = ((int32_t)(out_wd - 1) * stride_wd + 3) - (int32_t)input_wd - (int32_t)pad_wd;
        if (pad_right < 0) pad_right = 0;

        conv3x3_im2col_ctx_t ctx = {
            .input = input,
            .out_data = out_data,
            .filter_dram = filter_dram,
            .bias_dram = bias_dram,
            .shift_dram = shift_dram,
            .mult_dram = mult_dram,
            .input_wd = input_wd,
            .input_ht = input_ht,
            .in_ch = channels,
            .out_wd = out_wd,
            .out_ch = out_channels,
            .stride_wd = stride_wd,
            .stride_ht = stride_ht,
            .pad_left = pad_wd,
            .pad_top = pad_ht,
            .pad_right = (uint16_t)pad_right,
            .padded_w = (uint16_t)(input_wd + pad_wd + pad_right),
            .padded_ch = padded_ch,
            .input_offset = input_offset,
            .out_offset = out_offset,
            .activation_min = activation_min,
            .activation_max = activation_max
        };
        esp_nn_run_parallel(conv3x3_im2col_worker, &ctx, (int32_t)out_ht, (out_ht >= 64) ? 8 : 4);
        return;
    }

    if (filter_wd == 1 && filter_ht == 1 && pad_wd == 0 && pad_ht == 0 &&
            stride_wd == 1 && stride_ht == 1) {

        int8_t *input_aligned = (int8_t *) input;
        int8_t *scratch_buf = (int8_t *) scratch_buffer;
        int8_t *filter_aligned = (int8_t *) scratch_buffer;
        int new_channels = channels;
        if (channels % 8 == 0) {
            if ((int) filter_data & 7) { // if the filter_data is not aligned to 8 bytes
                int scratch_offset = (int) (filter_aligned + filter_size);
                scratch_buf = (int8_t *) (scratch_offset + 16 - (scratch_offset & 15));
                memcpy(filter_aligned, filter_data, filter_size); // copy to aligned address
            } else {
                filter_aligned = (int8_t *) filter_data;
            }
        } else {
            // pad extra channel to make it multiple of 8. Both input and filter
            new_channels = (channels + 7) & ~7;
            for (int out_ch_idx = 0; out_ch_idx < out_channels; out_ch_idx++) {
                memcpy(filter_aligned, filter_data, channels);
                memset(filter_aligned + channels, 0, new_channels - channels);
                filter_aligned += new_channels;
                filter_data += channels;
            }
            filter_aligned = (int8_t *) scratch_buffer;
            int filter_data_size = new_channels * out_channels;
            input_aligned = filter_aligned + filter_data_size;
            for (int input_idx = 0; input_idx < input_ht * input_wd; input_idx++) {
                memcpy(input_aligned, input, channels);
                memset(input_aligned + channels, 0, new_channels - channels);
                input_aligned += new_channels;
                input += channels;
            }
            input_aligned = filter_aligned + filter_data_size;
            scratch_buf = input_aligned +  input_ht * input_wd * new_channels;
        }
        esp_nn_conv_s8_mult8_1x1_esp32s3(
            input_aligned, input_wd, input_ht, new_channels, input_offset,
            filter_aligned, bias, out_data, out_wd, out_ht, out_channels, out_offset,
            out_shift, out_mult, activation_min, activation_max, scratch_buf);
    } else {
        // align the `filter width * channels` to 16 bytes. Do zero padding for the same
        int32_t filter_row_size = filter_wd * channels;
        int32_t filter_alignment_padding = 16 - (filter_row_size & 15);
        int8_t *filter_data_aligned = (int8_t *) filter_data;
        int8_t *input_padded = (int8_t *) input;
        int8_t *scratch_data = (int8_t *) scratch_buffer;
        int new_input_wd = input_wd, new_input_ht = input_ht;
        if (filter_alignment_padding != 16) {
            // pad filter_data
            int32_t new_row_size = filter_wd * channels + filter_alignment_padding;
            filter_data_aligned = scratch_data;
            int8_t *row_ptr = filter_data_aligned;
            for (int32_t ch_idx = 0; ch_idx < out_channels; ch_idx++) {
                for (int32_t row_idx = 0; row_idx < filter_ht; row_idx++) {
                    memcpy(row_ptr, filter_data, filter_row_size);
                    memset(row_ptr + filter_row_size, 0, new_row_size - filter_row_size);
                    filter_data += filter_row_size;
                    row_ptr += new_row_size;
                }
            }
            scratch_data += new_row_size * filter_ht * out_channels;
            filter_row_size = new_row_size;
        } else if ( (int) filter_data & 15) {
            filter_data_aligned = scratch_data;
            memcpy(filter_data_aligned, filter_data, filter_size);
            scratch_data += filter_size;
        }
        if (pad_wd != 0 || pad_ht != 0) { // need padding
            input_padded = (int8_t *) scratch_data;
            esp_nn_aligned_s8_pad_with_value(input, input_padded, input_wd, input_ht, channels,
                                            -input_offset, pad_wd, pad_ht);
            new_input_wd = input_wd + 2 * pad_wd;
            new_input_ht = input_ht + 2 * pad_ht;
            scratch_data += new_input_wd * new_input_ht * channels;
        }
        esp_nn_conv_s8_filter_aligned_input_padded_esp32s3(
            input_padded, new_input_wd, new_input_ht, channels, input_offset,
            stride_wd, stride_ht, filter_data_aligned, filter_wd, filter_ht,
            bias, out_data, out_wd, out_ht, out_channels, out_offset,
            out_shift, out_mult, activation_min, activation_max, scratch_data);
    }
}

#endif // EI_CLASSIFIER_TFLITE_ENABLE_ESP_NN
