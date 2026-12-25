#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// a Q4_K tensor does not fit into Q4_U, only the conversion sees all of its blocks
struct llama_q4u_error : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Copies tensors from the model files to their buffers with several threads, without a memory mapping.
// The jobs start in the given order, and the threads go on until all of them are done or the object is deleted.
struct llama_load_stream {
    struct file {
        std::string path;
        std::string mirror; // the same file on another disk, both are read at the same time (empty = none)
    };

    struct job {
        ggml_tensor * dst;   // must have a buffer
        ggml_type     type;  // type in the file, Q4_K data is converted if dst is Q4_U
        uint32_t      file;
        size_t        offs;
        int32_t       group; // tensors that are used together, in ascending order from 0
    };

    llama_load_stream(std::vector<file> files, std::vector<job> jobs, int32_t n_groups);
    ~llama_load_stream();

    // part of the data that is loaded, from 0 to 1
    float progress() const;

    // number of groups from the first one on that are loaded, -1 if the load failed
    int32_t n_ready() const;

    // waits until n_groups groups are loaded, returns false on a timeout, throws if the load failed
    bool wait(int32_t n_groups, int32_t timeout_ms = -1) const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
