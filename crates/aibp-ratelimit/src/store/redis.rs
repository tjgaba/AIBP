//! Redis-backed shared counter store — the fix for api7/AIBP-Cloud#798.
//!
//! Every DP replica points at the same Redis, so one global window is
//! enforced across the cluster instead of one-per-replica. The counter
//! math mirrors [`super::local::LocalStore`] / [`crate::window`] exactly
//! (wall-clock-aligned fixed windows: `window_start = now - now % window`),
//! so swapping `memory ↔ redis` doesn't change observable limits — only
//! whether the count is shared.
//!
//! Key layout (hash-tagged so every key for a bucket shares one Redis
//! Cluster slot, keeping the per-bucket Lua atomic):
//! - `aibp:rl:{<bucket>}:<rps|rpm|rph|rpd|tpm|tpd>:<window_start>` — plain
//!   `INCR`/`GET` counters, `EXPIRE = window + grace`.
//! - `aibp:rl:{<bucket>}:conc` — a ZSET (`member → last-refresh time`) acting
//!   as a crash-safe distributed semaphore: acquire prunes stale entries then
//!   counts, so a slot leaked by a crashed/hung replica is reclaimed after its
//!   `conc_ttl` (with at most one extra second for rolling-upgrade safety).
//!   Live streams renew their member while their `StreamConcurrencyGuard`
//!   exists, so a deliberately long SSE response is not mistaken for a
//!   crashed replica.
//!
//! `now` is read from `redis.call('TIME')` inside every script so window
//! boundaries are identical across replicas regardless of host clock skew.
//!
//! On any Redis error the store fails **open** to a per-process
//! [`LocalStore`] (logged once): traffic keeps flowing with per-replica
//! enforcement during an outage instead of being blocked. Counts may
//! diverge from Redis until it recovers — availability over strict global
//! enforcement, matching the cache's "Redis error → proceed" stance.
//!
//! The connection is the shared [`aibp_redis::RedisConn`], so `single`,
//! `cluster`, and `sentinel` topologies all work. Because every script
//! touches several keys, each `EVAL` declares the bucket key (carrying the
//! `{<bucket>}` hash tag) so Redis Cluster routes it to the slot that owns
//! every key the script reads/writes; on single/sentinel the declared key
//! is simply ignored by the script body, which still reads the prefix from
//! `ARGV[1]`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use aibp_core::{RateLimit, RedisConnConfig};
use aibp_obs::metrics::Metrics;
use aibp_redis::{ConnSlot, FailurePolicy};
use async_trait::async_trait;
use dashmap::DashMap;
use redis::Script;

use super::{local::LocalStore, token_dims, Dim, RateStore, StreamLeaseRefresh};
use crate::error::{LimitDetail, RateLimitError};
use crate::limiter::RateLimitStatus;

/// Default key namespace, kept distinct from `aibp:cache` so the same
/// Redis can back both the response cache and the rate limiter.
pub const DEFAULT_PREFIX: &str = "aibp:rl";
/// Default concurrency-slot lifetime ceiling. A slot not released within
/// this many seconds (crashed replica, hung upstream) is pruned from the
/// count. Generous enough to cover a long streaming response.
pub const DEFAULT_CONC_TTL_SECS: u64 = 300;
/// Extra seconds added to each window counter's TTL so a counter doesn't
/// expire a hair before its window mathematically closes.
pub const DEFAULT_GRACE_SECS: u64 = 5;
/// How often a gateway that started without its shared backend re-states
/// that it is still counting per replica. Long enough that a Redis which
/// is merely late says nothing beyond the boot WARN, short enough that a
/// permanent misconfiguration is greppable in any retained log window.
const DEGRADED_REMINDER: std::time::Duration = std::time::Duration::from_secs(300);

// Result codes returned by the acquire script's first element.
/// Dimension name reported when the script names an index this build
/// no longer knows — only reachable if the script and the caller ever
/// disagree on the dimension list, which they cannot today (both come
/// from the same `request_dims` / `token_dims` call).
const UNKNOWN_DIMENSION: &str = "unknown";

const CODE_OK: i64 = 0;
const CODE_CONCURRENCY: i64 = 1;
const CODE_TOKENS: i64 = 2;
const CODE_REQUESTS: i64 = 3;

/// What this process knows about one live concurrency member. A Redis command
/// can fail after the server applies its Lua mutation but before the client
/// receives a reply, so "not confirmed" is not always the same as "local
/// only".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseOwnership {
    ConfirmedRedis,
    LocalOnly,
    Unknown,
}

/// Atomic per-bucket acquire: concurrency gate + token check-only +
/// request check-and-increment, all-or-nothing. See module docs for the
/// key layout. Returns `{code, retry_after}`.
const ACQUIRE_LUA: &str = r#"
local prefix = ARGV[1]
local member = ARGV[2]
local conc_max = tonumber(ARGV[3])
local conc_ttl = tonumber(ARGV[4])
local conc_key_ttl = tonumber(ARGV[5])
local grace = tonumber(ARGV[6])
local t = redis.call('TIME')
local now = tonumber(t[1])
-- Keep the score in seconds so rolling upgrades still understand existing
-- integer-second members, but retain Redis TIME's sub-second precision for
-- a live lease.
local conc_now = now + tonumber(t[2]) / 1000000
-- Old nodes wrote integer-second scores. Prune at a whole-second boundary so
-- a new node cannot mistake an old member acquired late in that second for a
-- stale member; the safe cost is at most one extra second of retention.
local conc_prune_before = math.floor(conc_now) - conc_ttl

local conc_key = prefix .. ':conc'
if conc_max >= 0 then
  redis.call('ZREMRANGEBYSCORE', conc_key, 0, '(' .. conc_prune_before)
  local in_flight = redis.call('ZCARD', conc_key)
  if in_flight >= conc_max then
    return {1, 0, 0, conc_max, in_flight}
  end
end

local idx = 7
local nreq = tonumber(ARGV[idx]); idx = idx + 1
local req = {}
for i = 1, nreq do
  req[i] = {ARGV[idx], tonumber(ARGV[idx+1]), tonumber(ARGV[idx+2])}
  idx = idx + 3
end
local ntok = tonumber(ARGV[idx]); idx = idx + 1
local tok = {}
for i = 1, ntok do
  tok[i] = {ARGV[idx], tonumber(ARGV[idx+1]), tonumber(ARGV[idx+2])}
  idx = idx + 3
end

for i = 1, ntok do
  local name, window, limit = tok[i][1], tok[i][2], tok[i][3]
  local ws = now - (now % window)
  local cur = tonumber(redis.call('GET', prefix .. ':' .. name .. ':' .. ws) or '0')
  -- `>=`, matching the local backend: a token window whose committed
  -- usage has reached the cap is spent, not still admissible (#950).
  if cur >= limit then
    local retry = window - (now - ws); if retry < 1 then retry = 1 end
    return {2, retry, i, limit, cur}
  end
end

for i = 1, nreq do
  local name, window, limit = req[i][1], req[i][2], req[i][3]
  local ws = now - (now % window)
  local cur = tonumber(redis.call('GET', prefix .. ':' .. name .. ':' .. ws) or '0')
  if cur + 1 > limit then
    local retry = window - (now - ws); if retry < 1 then retry = 1 end
    return {3, retry, i, limit, cur}
  end
end

for i = 1, nreq do
  local name, window = req[i][1], req[i][2]
  local ws = now - (now % window)
  local k = prefix .. ':' .. name .. ':' .. ws
  if redis.call('INCR', k) == 1 then
    redis.call('EXPIRE', k, window + grace)
  end
end
if conc_max >= 0 then
  redis.call('ZADD', conc_key, conc_now, member)
  redis.call('EXPIRE', conc_key, conc_key_ttl)
end
return {0, 0, 0, 0, 0}
"#;

/// Refresh one live streaming member's concurrency lease. The member must
/// already exist: refresh racing stream teardown must not resurrect a member
/// after `release` removed it. ARGV: prefix, member, conc_key_ttl.
const REFRESH_CONCURRENCY_LUA: &str = r#"
local prefix = ARGV[1]
local member = ARGV[2]
local conc_key_ttl = tonumber(ARGV[3])
local conc_key = prefix .. ':conc'
