// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, NativeMetal Contributors
//
// Mesa's passes recurse along the uses of a value, so a shader with a long dependency chain needs
// megabytes of stack. Programs create pipelines on threads with 512 KiB.

#pragma once

#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include <cstddef>
#include <exception>
#include <optional>
#include <utility>

namespace nm {

inline constexpr size_t kCompileStackBytes = 64u * 1024u * 1024u; /* only touched pages use memory */

inline bool &on_compile_stack() {
    static thread_local bool value = false;
    return value;
}

/* Runs `compile` on a thread with a large stack and waits for it. Nested calls run in place. */
template <typename Compile>
auto with_compile_stack(Compile &&compile) -> decltype(compile()) {
    struct Job {
        Compile &compile;
        std::optional<decltype(compile())> result;
        std::exception_ptr failure;
    } job{compile, std::nullopt, nullptr};

    if (on_compile_stack()) return compile();
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return compile();
    pthread_t thread;
    int rc = pthread_attr_setstacksize(&attr, kCompileStackBytes);
#ifdef __APPLE__
    if (rc == 0 && qos_class_self() != QOS_CLASS_UNSPECIFIED)
        (void)pthread_attr_set_qos_class_np(&attr, qos_class_self(), 0);
#endif
    if (rc == 0)
        rc = pthread_create(&thread, &attr, [](void *arg) -> void * {
            Job &j = *static_cast<Job *>(arg);
            on_compile_stack() = true;
            try {
                j.result.emplace(j.compile());
            } catch (...) {
                j.failure = std::current_exception();
            }
            return nullptr;
        }, &job);
    pthread_attr_destroy(&attr);
    if (rc != 0) return compile();
    pthread_join(thread, nullptr);
    if (job.failure) std::rethrow_exception(job.failure);
    return std::move(*job.result);
}

} // namespace nm
