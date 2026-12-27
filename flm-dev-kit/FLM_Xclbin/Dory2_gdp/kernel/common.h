#ifndef DORY2_MVM_COMMON_H
#define DORY2_MVM_COMMON_H

#include <aie_api/aie.hpp>
typedef bfloat16 bf16;

inline void _lock_acquire(int lock_id) {
    acquire_greater_equal(lock_id + 48, 1);
}

inline void _lock_release(int lock_id) {
    release(lock_id + 48, 1);
}

template <typename T, int M>
inline void zero_vectorized(T *__restrict c) {
    constexpr int r = 256 / (sizeof(T) * 8);
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    T *__restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}

#endif
