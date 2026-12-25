#pragma once

#include "common-context.cuh"
#include "ggml-hidraft.h"

struct ggml_cuda_hidraft_q_tap {
    float         * q_tap_dev     = nullptr;
    int32_t       * q_tap_pos_dev = nullptr;
    const int32_t * row_pos_dev   = nullptr;
    int32_t         n_rows        = 0;
    int32_t         min_pos       = 0;
};

ggml_cuda_hidraft_q_tap ggml_cuda_hidraft_get_q_tap();
