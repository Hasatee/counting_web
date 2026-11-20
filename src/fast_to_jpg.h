#pragma once
#include <stdint.h>
#include <stddef.h>
#include "esp_camera.h"

bool fast_fmt2jpg(uint8_t *src, size_t src_len, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, uint8_t **out, size_t *out_len);
bool fast_fmt2jpg_into_buffer(uint8_t *src, size_t src_len, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, uint8_t *out_buf, size_t max_out_len, size_t *out_len);
bool fast_frame2jpg(camera_fb_t *fb, uint8_t quality, uint8_t **out, size_t *out_len);
