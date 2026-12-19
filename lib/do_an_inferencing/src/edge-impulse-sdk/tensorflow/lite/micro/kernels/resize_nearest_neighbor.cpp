/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "edge-impulse-sdk/tensorflow/lite/kernels/internal/reference/resize_nearest_neighbor.h"

#include "edge-impulse-sdk/tensorflow/lite/c/builtin_op_data.h"
#include "edge-impulse-sdk/tensorflow/lite/c/common.h"
#include "edge-impulse-sdk/tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "edge-impulse-sdk/tensorflow/lite/kernels/kernel_util.h"
#include "edge-impulse-sdk/tensorflow/lite/kernels/op_macros.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/kernels/kernel_util.h"
#include "edge-impulse-sdk/tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace ops {
namespace micro {
namespace resize_nearest_neighbor {

constexpr int kInputTensor = 0;
constexpr int kSizeTensor = 1;
constexpr int kOutputTensor = 0;

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  TfLiteTensor* size =
      micro_context->AllocateTempInputTensor(node, kSizeTensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);

  // Our current implementations rely on the input being 4D,
  // and the size being 1D tensor with exactly 2 elements.
  TF_LITE_ENSURE_EQ(context, NumDimensions(input), 4);
  TF_LITE_ENSURE_EQ(context, NumDimensions(size), 1);
  TF_LITE_ENSURE_EQ(context, size->type, kTfLiteInt32);
  TF_LITE_ENSURE_EQ(context, size->dims->data[0], 2);

  output->type = input->type;

  if (!IsConstantTensor(size)) {
    MicroPrintf("Dynamic tensors are unsupported in tfmicro.");
    return kTfLiteError;
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(size);
  micro_context->DeallocateTempTfLiteTensor(output);

  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  auto* params =
      reinterpret_cast<TfLiteResizeNearestNeighborParams*>(node->builtin_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kInputTensor);
  const TfLiteEvalTensor* size =
      tflite::micro::GetEvalInput(context, node, kSizeTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kOutputTensor);

  tflite::ResizeNearestNeighborParams op_params;
  op_params.align_corners = params->align_corners;
  op_params.half_pixel_centers = false;

  if (output->type == kTfLiteFloat32) {
    reference_ops::ResizeNearestNeighbor(
        op_params, tflite::micro::GetTensorShape(input),
        tflite::micro::GetTensorData<int32_t>(input),
        tflite::micro::GetTensorShape(size),
        tflite::micro::GetTensorData<int32_t>(size),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int32_t>(output));
  } else if (output->type == kTfLiteInt8) {
    const RuntimeShape in_shape = tflite::micro::GetTensorShape(input);
    const RuntimeShape out_shape = tflite::micro::GetTensorShape(output);
    const int32_t* out_size_data = tflite::micro::GetTensorData<int32_t>(size);
    const int32_t batches = in_shape.Dims(0);
    const int32_t in_h = in_shape.Dims(1);
    const int32_t in_w = in_shape.Dims(2);
    const int32_t depth = in_shape.Dims(3);
    const int32_t out_h = out_size_data[0];
    const int32_t out_w = out_size_data[1];
    const size_t in_row_bytes = static_cast<size_t>(in_w) * static_cast<size_t>(depth);
    const size_t out_row_bytes = static_cast<size_t>(out_w) * static_cast<size_t>(depth);

    // Bit-exact 2x integer nearest-neighbor upsampling in DRAM burst (avoids per-pixel float div in PSRAM)
    if (!op_params.align_corners && !op_params.half_pixel_centers &&
        out_h == in_h * 2 && out_w == in_w * 2 &&
        in_row_bytes <= 2048 && out_row_bytes <= 4096) {
      int8_t in_row_buf[2048];
      int8_t out_row_buf[4096];
      const int8_t* src_base = tflite::micro::GetTensorData<int8_t>(input);
      int8_t* dst_base = tflite::micro::GetTensorData<int8_t>(output);
      for (int32_t b = 0; b < batches; ++b) {
        const int8_t* src_b = src_base + static_cast<size_t>(b) * in_h * in_row_bytes;
        int8_t* dst_b = dst_base + static_cast<size_t>(b) * out_h * out_row_bytes;
        for (int32_t iy = 0; iy < in_h; ++iy) {
          memcpy(in_row_buf, src_b + static_cast<size_t>(iy) * in_row_bytes, in_row_bytes);
          int8_t* op = out_row_buf;
          const int8_t* ip = in_row_buf;
          for (int32_t ix = 0; ix < in_w; ++ix) {
            memcpy(op, ip, static_cast<size_t>(depth));
            memcpy(op + depth, ip, static_cast<size_t>(depth));
            ip += depth;
            op += depth * 2;
          }
          int8_t* dst_y = dst_b + static_cast<size_t>(iy * 2) * out_row_bytes;
          memcpy(dst_y, out_row_buf, out_row_bytes);
          memcpy(dst_y + out_row_bytes, out_row_buf, out_row_bytes);
        }
      }
    } else {
      reference_ops::ResizeNearestNeighbor(
          op_params, in_shape,
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(size),
          out_size_data,
          out_shape,
          tflite::micro::GetTensorData<int8_t>(output));
    }
  } else if (output->type == kTfLiteInt16) {
    reference_ops::ResizeNearestNeighbor(
        op_params, tflite::micro::GetTensorShape(input),
        tflite::micro::GetTensorData<int16_t>(input),
        tflite::micro::GetTensorShape(size),
        tflite::micro::GetTensorData<int32_t>(size),
        tflite::micro::GetTensorShape(output),
        tflite::micro::GetTensorData<int16_t>(output));
  } else {
    MicroPrintf("Output tensor type %s (%d) not supported.",
                TfLiteTypeGetName(output->type), output->type);

    return kTfLiteError;
  }

  return kTfLiteOk;
}
}  // namespace resize_nearest_neighbor

TfLiteRegistration Register_RESIZE_NEAREST_NEIGHBOR() {
  return tflite::micro::RegisterOp(nullptr, resize_nearest_neighbor::Prepare,
                                   resize_nearest_neighbor::Eval);
}

}  // namespace micro
}  // namespace ops
}  // namespace tflite
