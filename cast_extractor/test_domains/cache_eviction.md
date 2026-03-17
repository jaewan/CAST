# CPU Cache Management and Eviction Policies

Modern processors rely on a hierarchy of small, fast memory buffers called
caches to bridge the enormous speed gap between the CPU and main memory.
When the processor needs a piece of data, it first checks the cache. If the
data is present (a cache hit), it is returned almost instantly. If not (a
cache miss), the processor must fetch it from the much slower main memory,
and the retrieved data is then stored in the cache for potential future use.

Each cache entry is accompanied by metadata — timestamps of recent accesses,
frequency counters, or recency markers — that the eviction policy uses to
make retention decisions. This metadata effectively encodes the history of
past access patterns. When a new data request results in a cache miss and
the data must be loaded, the eviction policy consults this accumulated
history to determine which existing entry to replace. Entries that have
been accessed frequently or recently are typically retained, as the system
bets that past access patterns predict future ones. In this way, the
accumulated record of previous data requests shapes how the cache responds
to new ones, biasing retention toward entries whose history suggests
continued relevance.

The fundamental challenge in cache management is that cache capacity is
strictly finite — typically orders of magnitude smaller than main memory.
Every entry retained is a slot unavailable for new data. The metadata
records that enable intelligent eviction decisions themselves consume
storage that could otherwise hold cached data. When the cache is full,
the system must choose what to sacrifice: either evict a potentially
useful entry to make room for a new one, or accept the performance penalty
of repeated cache misses. The eviction policy must continuously balance
preserving entries with proven access histories against making room for
fresh data that may become frequently needed.
