# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import bisect
from functools import cache, lru_cache


@cache
def select_bucket_size(original_batch_size: int, bucket_sizes: tuple) -> int:
    index = bisect.bisect_left(bucket_sizes, original_batch_size)
    return bucket_sizes[index]


@lru_cache(maxsize=1024)
def plan_decode_buckets(
    batch_size: int, bucket_sizes: tuple[int, ...]
) -> tuple[int, ...]:
    """Minimize calls for an exact cover, or use the original padded bucket.

    Buckets can be reused. Never create a graph shape absent from bucket_sizes.
    Oversized batches are rejected, just as in the single-bucket path.
    """
    buckets = tuple(sorted(set(bucket_sizes)))
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError("Decode buckets must be positive and non-empty")
    if batch_size <= 0 or batch_size > buckets[-1]:
        raise ValueError("Batch size must be positive and within the largest bucket")
    if batch_size in buckets:
        return (batch_size,)
    plans: list[tuple[int, ...] | None] = [()] + [None] * batch_size
    for size in range(1, batch_size + 1):
        for bucket in buckets:
            if bucket > size:
                break
            previous = plans[size - bucket]
            if previous is not None:
                candidate = previous + (bucket,)
                current = plans[size]
                if current is None or len(candidate) < len(current):
                    plans[size] = candidate
    plan = plans[batch_size]
    if plan is None:
        return (select_bucket_size(batch_size, buckets),)
    return tuple(sorted(plan, reverse=True))
