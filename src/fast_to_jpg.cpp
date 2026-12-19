// Copyright 2015-2016 Espressif Systems (Shanghai) PTE LTD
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
#include <stddef.h>
#include <string.h>
#include "esp_attr.h"
#include "soc/efuse_reg.h"
#include "esp_heap_caps.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "jpge.h"
#include "yuv.h"

#if defined(ARDUINO_ARCH_ESP32) && defined(CONFIG_ARDUHAL_ESP_LOG)
#include "esp32-hal-log.h"
#define TAG ""
#else
#include "esp_log.h"
static const char* TAG = "to_jpg";
#endif


#include "fast_to_jpg.h"

static fast_jpge::subsampling_t default_subsampling = fast_jpge::H2V2;
static bool rgb565_big_endian = true;

static void *_malloc(size_t size)
{
    void * res = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if(res) {
        return res;
    }
    return malloc(size);
}

static IRAM_ATTR void convert_line_format(uint8_t * src, pixformat_t format, uint8_t * dst, size_t width, size_t in_channels, size_t line)
{
    int i=0, o=0, l=0;
    if(format == PIXFORMAT_GRAYSCALE) {
        memcpy(dst, src + line * width, width);
    } else if(format == PIXFORMAT_RGB888) {
        l = width * 3;
        src += l * line;
        for(i=0; i<l; i+=3) {
            dst[o++] = src[i+2];
            dst[o++] = src[i+1];
            dst[o++] = src[i];
        }
    } else if(format == PIXFORMAT_RGB565) {
        l = width * 2;
        src += l * line;
        for(i=0; i<l; i+=2) {
            if (rgb565_big_endian) {
                dst[o++] = src[i] & 0xF8;
                dst[o++] = (src[i] & 0x07) << 5 | (src[i+1] & 0xE0) >> 3;
                dst[o++] = (src[i+1] & 0x1F) << 3;
            } else  {
                dst[o++] = src[i+1] & 0xF8;
                dst[o++] = (src[i+1] & 0x07) << 5 | (src[i] & 0xE0) >> 3;
                dst[o++] = (src[i] & 0x1F) << 3;
            }
        }
    } else if(format == PIXFORMAT_YUV422) {
        uint8_t y0, y1, u, v;
        uint8_t r, g, b;
        l = width * 2;
        src += l * line;
        for(i=0; i<l; i+=4) {
            y0 = src[i];
            u = src[i+1];
            y1 = src[i+2];
            v = src[i+3];

            yuv2rgb(y0, u, v, &r, &g, &b);
            dst[o++] = r;
            dst[o++] = g;
            dst[o++] = b;

            yuv2rgb(y1, u, v, &r, &g, &b);
            dst[o++] = r;
            dst[o++] = g;
            dst[o++] = b;
        }
    }
}

bool convert_image(uint8_t *src, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, fast_jpge::output_stream *dst_stream)
{
    int src_channels = 3;
    fast_jpge::subsampling_t subsampling = default_subsampling;

    if(format == PIXFORMAT_GRAYSCALE) {
        src_channels = 1;
        subsampling = fast_jpge::Y_ONLY;
    } else if(format == PIXFORMAT_RGB565) {
        src_channels = 2; // Direct RGB565 2-byte per pixel mode!
        subsampling = default_subsampling; // H2V2
    }

    if(!quality) {
        quality = 1;
    } else if(quality > 100) {
        quality = 100;
    }

    fast_jpge::params comp_params = fast_jpge::params();
    comp_params.m_subsampling = subsampling;
    comp_params.m_quality = quality;

    fast_jpge::jpeg_encoder dst_image;

    if (!dst_image.init(dst_stream, width, height, src_channels, comp_params)) {
        ESP_LOGE(TAG, "JPG encoder init failed");
        return false;
    }

    if (format == PIXFORMAT_RGB565 || format == PIXFORMAT_GRAYSCALE) {
        // RGB565_to_YCC trong fast_jpge.cpp đã tự burst từng scanline từ PSRAM vào DRAM nội
        // nên không copy trung gian 2 lần cho PIXFORMAT_RGB565 (chỉ burst cho GRAYSCALE).
        size_t line_stride = width * src_channels;
        uint8_t dram_line[640];
        bool use_dram_burst = (format == PIXFORMAT_GRAYSCALE && line_stride <= sizeof(dram_line));
        for (int i = 0; i < height; i++) {
            const uint8_t *row_ptr = src + (i * line_stride);
            if (use_dram_burst) {
                memcpy(dram_line, row_ptr, line_stride);
                row_ptr = dram_line;
            }
            if (!dst_image.process_scanline(row_ptr)) {
                ESP_LOGE(TAG, "JPG process line %u failed", i);
                return false;
            }
        }
    } else {
        uint8_t line_stack[720];
        uint8_t* line = (width * src_channels <= sizeof(line_stack)) ? line_stack : (uint8_t*)_malloc(width * src_channels);
        if(!line) {
            ESP_LOGE(TAG, "Scan line malloc failed");
            return false;
        }

        for (int i = 0; i < height; i++) {
            convert_line_format(src, format, line, width, src_channels, i);
            if (!dst_image.process_scanline(line)) {
                ESP_LOGE(TAG, "JPG process line %u failed", i);
                if (line != line_stack) free(line);
                return false;
            }
        }
        if (line != line_stack) free(line);
    }

    if (!dst_image.process_scanline(NULL)) {
        ESP_LOGE(TAG, "JPG image finish failed");
        return false;
    }
    dst_image.deinit();
    return true;
}

class callback_stream : public fast_jpge::output_stream {
protected:
    jpg_out_cb ocb;
    void * oarg;
    size_t index;

public:
    callback_stream(jpg_out_cb cb, void * arg) : ocb(cb), oarg(arg), index(0) { }
    virtual ~callback_stream() { }
    virtual bool put_buf(const void* data, int len)
    {
        index += ocb(oarg, index, data, len);
        return true;
    }
    virtual size_t get_size() const
    {
        return index;
    }
};

bool fast_fmt2jpg_cb(uint8_t *src, size_t src_len, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, jpg_out_cb cb, void * arg)
{
    callback_stream dst_stream(cb, arg);
    return convert_image(src, width, height, format, quality, &dst_stream);
}

bool fast_frame2jpg_cb(camera_fb_t * fb, uint8_t quality, jpg_out_cb cb, void * arg)
{
    return fast_fmt2jpg_cb(fb->buf, fb->len, fb->width, fb->height, fb->format, quality, cb, arg);
}



class memory_stream : public fast_jpge::output_stream {
protected:
    uint8_t *out_buf;
    size_t max_len, index;
    bool overflow;

public:
    memory_stream(void *pBuf, size_t buf_size) : out_buf(static_cast<uint8_t*>(pBuf)), max_len(buf_size), index(0), overflow(false) { }

    virtual ~memory_stream() { }

    virtual bool put_buf(const void* pBuf, int len)
    {
        if (!pBuf) {
            //end of image
            return !overflow;
        }
        if (overflow) {
            return false;
        }
        if ((size_t)len > (max_len - index)) {
            ESP_LOGW(TAG, "JPG output overflow: needs %d bytes, available %d", len, (int)(max_len - index));
            overflow = true;
            return false;
        }
        if (len) {
            memcpy(out_buf + index, pBuf, len);
            index += len;
        }
        return true;
    }

    virtual size_t get_size() const
    {
        return index;
    }

    bool has_overflow() const
    {
        return overflow;
    }
};

bool fast_fmt2jpg_into_buffer(uint8_t *src, size_t src_len, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, uint8_t *out_buf, size_t max_out_len, size_t *out_len)
{
    if (!out_buf || max_out_len == 0 || !out_len) {
        return false;
    }
    *out_len = 0;
    memory_stream dst_stream(out_buf, max_out_len);
    if (!convert_image(src, width, height, format, quality, &dst_stream) || dst_stream.has_overflow()) {
        return false;
    }
    *out_len = dst_stream.get_size();
    return true;
}

bool fast_fmt2jpg(uint8_t *src, size_t src_len, uint16_t width, uint16_t height, pixformat_t format, uint8_t quality, uint8_t ** out, size_t * out_len)
{
    //todo: allocate proper buffer for holding JPEG data
    //this should be enough for CIF frame size
    int jpg_buf_len = 128*1024;


    uint8_t * jpg_buf = (uint8_t *)_malloc(jpg_buf_len);
    if(jpg_buf == NULL) {
        ESP_LOGE(TAG, "JPG buffer malloc failed");
        return false;
    }
    memory_stream dst_stream(jpg_buf, jpg_buf_len);

    if(!convert_image(src, width, height, format, quality, &dst_stream) || dst_stream.has_overflow()) {
        free(jpg_buf);
        return false;
    }

    *out = jpg_buf;
    *out_len = dst_stream.get_size();
    return true;
}

bool fast_frame2jpg(camera_fb_t * fb, uint8_t quality, uint8_t ** out, size_t * out_len)
{
    return fast_fmt2jpg(fb->buf, fb->len, fb->width, fb->height, fb->format, quality, out, out_len);
}



void jpgSetRgb565BE(bool enable)
{
    rgb565_big_endian = enable;
}
