#include "llama-load-stream.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-q4u.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>

static constexpr size_t LOAD_CHUNK_SIZE   = 2*1024*1024;
static constexpr size_t LOAD_BLOCK_SIZE   = 2*1024*1024;
static constexpr size_t LOAD_SEGMENT_SIZE = 32*1024*1024;
static constexpr size_t LOAD_MAX_SEGMENTS = 80;      // in memory at the same time
static constexpr size_t LOAD_ALIGN        = 64*1024; // at least the sector size of the disk
static constexpr int    LOAD_MAX_THREADS  = 8;
static constexpr double LOAD_SLOW_READ_US = 2000;    // a block that needs more time comes from a disk, not from the file cache of the system

struct llama_load_stream::impl {
    // a range of a job: groups of 16 rows if the data is converted, else bytes
    struct chunk {
        uint32_t job;
        int64_t  begin;
        int64_t  end;
    };

    // A part of a file with some chunks. One disk reads it in blocks that follow each other exactly.
    // Some drives lose a third of their speed if there are holes or overlaps between the reads.
    struct segment {
        uint32_t file;
        size_t   begin; // multiple of LOAD_ALIGN
        size_t   end;
        size_t   i_chunk; // the first chunk
        size_t   n_chunks;

        size_t size() const {
            return GGML_PAD(end - begin, LOAD_ALIGN);
        }
    };

    struct segment_buffer {
        std::unique_ptr<uint8_t[]> mem;
        uint8_t *                  data = nullptr; // aligned

        const segment *     seg       = nullptr;
        size_t              n_started = 0; // bytes, some of the reads can still run
        size_t              n_read    = 0; // bytes
        size_t              n_copied  = 0; // chunks
        std::vector<size_t> n_missing;     // bytes of each chunk that are not read

        bool is_done() const {
            return n_read == seg->size() && n_copied == seg->n_chunks;
        }
    };

    struct loaded_chunk {
        size_t           i_chunk;
        segment_buffer * buf;
    };

    const std::vector<file> files;
    const std::vector<job>  jobs;

    std::vector<chunk>   chunks;
    std::vector<segment> segments;
    size_t               n_bytes          = 0;
    size_t               max_size_chunk   = 0;
    size_t               max_size_segment = 0;

    // state of the threads
    struct disk {
        segment_buffer * reading   = nullptr;
        int              n_copying = 0; // threads
        double           t_read_us = 1e6; // mean time for a block
    };

    // the file that a thread reads
    struct reader {
        std::unique_ptr<llama_file> file;
        uint32_t                    i_file    = 0;
        bool                        is_mirror = false;
    };

    std::mutex                                   work_mutex;
    std::condition_variable                      work_cv;
    std::vector<std::unique_ptr<segment_buffer>> buffers;
    std::vector<segment_buffer *>                unused;
    std::deque<loaded_chunk>                     loaded;
    size_t                                       n_segments_started = 0;
    size_t                                       n_segments_read    = 0;
    disk                                         disks[2];
    int                                          n_threads_disk = 0;

    std::vector<std::atomic<bool>> bad_mirrors; // of each file

    std::atomic<size_t> n_bytes_done{0};
    std::atomic<bool>   stop{false};

    mutable std::mutex              mutex;
    mutable std::condition_variable cv;
    std::vector<size_t>             n_left; // chunks of each group that are not loaded
    int32_t                         n_ready = 0;
    int                             n_running = 0;
    int64_t                         t_start_us = 0;
    std::exception_ptr              error;

    std::vector<std::thread> threads;
    std::mutex               upload_mutex;

    // the streams of a process take turns, so the disk works for the model that was opened first
    static std::mutex              turn_mutex;
    static std::condition_variable turn_cv;
    static std::deque<impl *>      turn_queue;
    bool                           turn_is_over = false;

    static bool is_converted(const job & j) {
        return j.type == GGML_TYPE_Q4_K && j.dst->type == GGML_TYPE_Q4_U;
    }

    static size_t group_blocks(const job & j) {
        return j.dst->ne[0]/256*Q4U_GROUP_ROWS;
    }

    // bytes in the file for one unit of a chunk
    static size_t unit_size(const job & j) {
        return is_converted(j) ? group_blocks(j)*Q4K_BLOCK_SIZE : 1;
    }

    static size_t chunk_size(const job & j, const chunk & c) {
        return (c.end - c.begin)*unit_size(j);
    }

    static size_t chunk_offs(const job & j, const chunk & c) {
        return j.offs + c.begin*unit_size(j);
    }

    impl(std::vector<file> files_, std::vector<job> jobs_, int32_t n_groups) : files(std::move(files_)), jobs(std::move(jobs_)), bad_mirrors(files.size()), n_left(n_groups) {
        for (uint32_t i = 0; i < jobs.size(); ++i) {
            const auto & j = jobs[i];
            GGML_ASSERT(j.group >= 0 && j.group < n_groups && (i == 0 || j.group >= jobs[i - 1].group));
            GGML_ASSERT(j.type == j.dst->type || is_converted(j));

            const int64_t n    = is_converted(j) ? ggml_nrows(j.dst)/Q4U_GROUP_ROWS : ggml_nbytes(j.dst);
            const int64_t step = std::max<int64_t>(1, LOAD_CHUNK_SIZE/unit_size(j));

            for (int64_t k = 0; k < n; k += step) {
                const chunk c = { i, k, std::min(n, k + step) };
                add_to_segment(j.file, chunk_offs(j, c), chunk_size(j, c));
                chunks.push_back(c);
                n_left[j.group]++;
                n_bytes += chunk_size(j, c);
                max_size_chunk = std::max(max_size_chunk, chunk_size(j, c));
            }
        }
        for (const auto & seg : segments) {
            max_size_segment = std::max(max_size_segment, seg.size());
        }
        skip_ready();
    }

    // for the next chunk
    void add_to_segment(uint32_t i_file, size_t offs, size_t size) {
        // the padding between two tensors is read too
        const bool is_next = !segments.empty() && segments.back().file == i_file && offs >= segments.back().end && offs - segments.back().end < LOAD_ALIGN;
        if (!is_next || segments.back().end - segments.back().begin >= LOAD_SEGMENT_SIZE) {
            segments.push_back({ i_file, offs/LOAD_ALIGN*LOAD_ALIGN, offs, chunks.size(), 0 });
        }
        segments.back().end = offs + size;
        segments.back().n_chunks++;
    }

    // not part of the constructor: if a thread cannot be created, the destructor ends the other ones
    void start() {
        {
            std::lock_guard<std::mutex> lock(turn_mutex);
            turn_queue.push_back(this);
        }
        const bool has_mirror = std::any_of(files.begin(), files.end(), [](const file & f) { return !f.mirror.empty(); });

        // all disks take the next segment, so each one reads as much as it can
        n_threads_disk = std::clamp<int>(std::thread::hardware_concurrency()/2, 1, LOAD_MAX_THREADS);
        n_running      = has_mirror ? 2*n_threads_disk : n_threads_disk;
        for (int i = 0, n = n_running; i < n; ++i) {
            threads.emplace_back([this, use_mirror = i >= n_threads_disk] { run(use_mirror); });
        }
    }

    ~impl() {
        stop_work();
        for (auto & t : threads) {
            t.join();
        }
        end_turn();
    }

    void stop_work() {
        {
            // both locks: a thread can be between its check of the flag and its wait
            std::scoped_lock lock(turn_mutex, work_mutex);
            stop = true;
        }
        turn_cv.notify_all();
        work_cv.notify_all();
    }

    // the next stream can start
    void end_turn() {
        {
            std::lock_guard<std::mutex> lock(turn_mutex);
            turn_is_over = true;
            turn_queue.erase(std::remove(turn_queue.begin(), turn_queue.end(), this), turn_queue.end());
        }
        turn_cv.notify_all();
    }

    void skip_ready() {
        while (n_ready < (int32_t) n_left.size() && n_left[n_ready] == 0) {
            n_ready++;
        }
    }

    void run(bool use_mirror) {
        try {
            {
                std::unique_lock<std::mutex> lock(turn_mutex);
                turn_cv.wait(lock, [this] { return stop || turn_is_over || turn_queue.front() == this; });
                if (t_start_us == 0) {
                    t_start_us = ggml_time_us();
                }
            }
            work(use_mirror);
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error) {
                    error = std::current_exception();
                }
            }
            stop_work();
        }

        bool is_last;
        {
            std::lock_guard<std::mutex> lock(mutex);
            is_last = --n_running == 0;
        }
        cv.notify_all();
        if (is_last) {
            if (!stop) {
                LLAMA_LOG_INFO("%s: loaded %.2f GB in %.2f s\n", __func__, n_bytes_done/1e9, (ggml_time_us() - t_start_us)/1e6);
            }
            end_turn();

            // the stream can live as long as the model
            loaded.clear();
            unused.clear();
            buffers.clear();
        }
    }

    // one at a time: some backends have one staging area per buffer without a lock (e.g. SYCL)
    void upload(ggml_tensor * dst, const void * data, size_t offs, size_t size) {
        std::lock_guard<std::mutex> lock(upload_mutex);
        ggml_backend_tensor_set(dst, data, offs, size);
    }

    // gives a disk its next segment if it has none, returns false if no segment is left or no memory is free
    bool start_segment(disk & d) {
        if (d.reading || n_segments_started == segments.size()) {
            return d.reading != nullptr;
        }
        if (unused.empty() && buffers.size() < LOAD_MAX_SEGMENTS) {
            auto buf = std::make_unique<segment_buffer>();
            buf->mem.reset(new (std::nothrow) uint8_t[max_size_segment + LOAD_ALIGN]);
            if (buf->mem) {
                buf->data = (uint8_t *) GGML_PAD((uintptr_t) buf->mem.get(), LOAD_ALIGN);
                unused.push_back(buf.get());
                buffers.push_back(std::move(buf));
            } else if (buffers.empty()) {
                throw std::bad_alloc();
            }
        }
        if (unused.empty()) {
            return false;
        }
        d.reading = unused.back();
        unused.pop_back();

        const auto & seg = segments[n_segments_started++];

        d.reading->seg       = &seg;
        d.reading->n_started = 0;
        d.reading->n_read    = 0;
        d.reading->n_copied  = 0;
        d.reading->n_missing.clear();
        for (size_t i = seg.i_chunk; i < seg.i_chunk + seg.n_chunks; ++i) {
            d.reading->n_missing.push_back(chunk_size(jobs[chunks[i].job], chunks[i]));
        }
        return true;
    }

    // a block of a segment is read
    void add_loaded(segment_buffer * buf, size_t begin, size_t end) {
        const auto & seg = *buf->seg;
        for (size_t i = 0; i < seg.n_chunks; ++i) {
            const auto & c = chunks[seg.i_chunk + i];
            const size_t c_begin = chunk_offs(jobs[c.job], c) - seg.begin;
            const size_t c_end   = c_begin + chunk_size(jobs[c.job], c);
            if (c_begin < end && c_end > begin) {
                buf->n_missing[i] -= std::min(c_end, end) - std::max(c_begin, begin);
                if (buf->n_missing[i] == 0) {
                    loaded.push_back({ seg.i_chunk + i, buf });
                }
            }
        }
        work_cv.notify_all();
    }

    // reads a block of a segment, the original replaces a mirror that cannot be read
    void read(reader & r, bool use_mirror, const segment & seg, size_t pos, size_t size, uint8_t * dst) {
        const auto & f = files[seg.file];

        use_mirror = use_mirror && !f.mirror.empty() && !bad_mirrors[seg.file];
        try {
            if (!r.file || r.i_file != seg.file || r.is_mirror != use_mirror) {
                // the file cache of the system is too slow for two disks, and it does not have to keep the weights twice
                r.file      = std::make_unique<llama_file>((use_mirror ? f.mirror : f.path).c_str(), "rb", use_mirror);
                r.i_file    = seg.file;
                r.is_mirror = use_mirror;
            }
            if (r.file->size() < seg.end) {
                throw std::runtime_error(format("'%s' is too short", (use_mirror ? f.mirror : f.path).c_str()));
            }
            r.file->seek(seg.begin + pos, SEEK_SET);
            r.file->read_raw_unsafe(dst, size);
        } catch (const std::exception & err) {
            r.file.reset();
            if (!use_mirror) {
                throw;
            }
            if (!bad_mirrors[seg.file].exchange(true)) {
                LLAMA_LOG_WARN("%s: '%s' is not used any more: %s\n", __func__, f.mirror.c_str(), err.what());
            }
            read(r, false, seg, pos, size, dst);
        }
    }

    void work(bool use_mirror) {
        reader                  r;
        ggml_backend_buffer_ptr staging;

        std::unique_lock<std::mutex> lock(work_mutex);
        auto & d = disks[use_mirror];
        while (!stop) {
            // All copies can wait up to 0.5 s until new memory of the device is ready.
            // So only a part of the threads copies as long as there is something to read, unless the file is in the memory of the system.
            const bool can_copy = d.n_copying < (n_threads_disk + 1)/2 || d.t_read_us < LOAD_SLOW_READ_US;

            if (!loaded.empty() && (can_copy || !start_segment(d))) {
                auto * cur = loaded.front().buf;
                const auto & c = chunks[loaded.front().i_chunk];
                loaded.pop_front();
                d.n_copying++;

                lock.unlock();
                copy(c, cur->data + chunk_offs(jobs[c.job], c) - cur->seg->begin, staging);
                lock.lock();

                d.n_copying--;
                cur->n_copied++;
                if (cur->is_done()) {
                    unused.push_back(cur);
                    work_cv.notify_all();
                }
            } else if (start_segment(d)) {
                auto *       cur  = d.reading;
                const auto & seg  = *cur->seg;
                const size_t pos  = cur->n_started;
                const size_t size = std::min(LOAD_BLOCK_SIZE, seg.size() - pos);

                cur->n_started += size;
                if (cur->n_started == seg.size()) {
                    d.reading = nullptr;
                }

                lock.unlock();
                const int64_t t_start = ggml_time_us();
                read(r, use_mirror, seg, pos, size, cur->data + pos);
                const int64_t t_read = ggml_time_us() - t_start;
                lock.lock();

                d.t_read_us += (t_read - d.t_read_us)/8;
                cur->n_read += size;
                add_loaded(cur, pos, pos + size);
                if (cur->is_done()) {
                    unused.push_back(cur);
                }
                if (cur->n_read == seg.size() && ++n_segments_read == segments.size()) {
                    end_turn(); // the disks are free
                }
            } else if (n_segments_read == segments.size()) {
                break;
            } else {
                work_cv.wait(lock);
            }
        }
    }

    void copy(const chunk & c, const uint8_t * src, ggml_backend_buffer_ptr & staging) {
        const auto & j = jobs[c.job];

        if (!is_converted(j) && ggml_backend_buffer_is_host(j.dst->buffer)) {
            memcpy((uint8_t *) j.dst->data + c.begin, src, chunk_size(j, c));
        } else {
            if (!staging) {
                // memory that the device can read directly
                auto * dev       = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(j.dst->buffer));
                auto * host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
                staging.reset(ggml_backend_buft_alloc_buffer(host_buft ? host_buft : ggml_backend_cpu_buffer_type(), max_size_chunk));
                if (!staging) {
                    throw std::runtime_error("failed to allocate a staging buffer");
                }
            }
            uint8_t * tmp = (uint8_t *) ggml_backend_buffer_get_base(staging.get());

            if (is_converted(j)) {
                convert(j, c, src, tmp);
            } else {
                memcpy(tmp, src, chunk_size(j, c));
                upload(j.dst, tmp, c.begin, chunk_size(j, c));
            }
        }
        n_bytes_done += chunk_size(j, c);

        bool is_ready = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (--n_left[j.group] == 0) {
                skip_ready();
                is_ready = true;
            }
        }
        if (is_ready) {
            cv.notify_all();
        }
    }

    void convert(const job & j, const chunk & c, const uint8_t * src, uint8_t * tmp) {
        const size_t gb = group_blocks(j);
        const size_t nb = (c.end - c.begin)*gb; // blocks of the chunk
        const size_t ib = c.begin*gb;
        const size_t nt = ggml_nrows(j.dst)/Q4U_GROUP_ROWS*gb;

        uint32_t * xq = (uint32_t *) tmp;
        uint32_t * xd = (uint32_t *) (tmp + nb*128);
        uint8_t  * xm = tmp + nb*132;

        for (int64_t i = 0; i < c.end - c.begin; ++i) {
            if (!q4u_from_q4k(src + i*gb*Q4K_BLOCK_SIZE, gb/Q4U_GROUP_ROWS, xq + i*gb*32, xd + i*gb, xm + i*gb)) {
                throw llama_q4u_error(format("tensor '%s' has blocks with different scales, it needs LLAMA_Q4U=0", j.dst->name));
            }
        }

        upload(j.dst, xq, ib*128,        nb*128);
        upload(j.dst, xd, nt*128 + ib*4, nb*4);
        upload(j.dst, xm, nt*132 + ib,   nb);
    }
};

std::mutex                            llama_load_stream::impl::turn_mutex;
std::condition_variable               llama_load_stream::impl::turn_cv;
std::deque<llama_load_stream::impl *> llama_load_stream::impl::turn_queue;

llama_load_stream::llama_load_stream(std::vector<file> files, std::vector<job> jobs, int32_t n_groups) :
    pimpl(std::make_unique<impl>(std::move(files), std::move(jobs), n_groups)) {
    pimpl->start();
}

llama_load_stream::~llama_load_stream() = default;

float llama_load_stream::progress() const {
    return pimpl->n_bytes == 0 ? 1.0f : (float) ((double) pimpl->n_bytes_done/pimpl->n_bytes);
}

int32_t llama_load_stream::n_ready() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    return pimpl->error ? -1 : pimpl->n_ready;
}

bool llama_load_stream::wait(int32_t n_groups, int32_t timeout_ms) const {
    std::unique_lock<std::mutex> lock(pimpl->mutex);
    n_groups = std::min<int32_t>(n_groups, pimpl->n_left.size());

    const auto is_done = [&] { return pimpl->n_ready >= n_groups || pimpl->error; };
    if (timeout_ms < 0) {
        pimpl->cv.wait(lock, is_done);
    } else if (!pimpl->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), is_done)) {
        return false;
    }
    if (pimpl->error) {
        std::rethrow_exception(pimpl->error);
    }
    return true;
}
