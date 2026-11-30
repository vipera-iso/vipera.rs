//! Dynamic MoE expert cache: hot experts stay resident ("pinned" in the fast tier), cold ones
//! fall back to the CPU load path.
//!
//! [`MoEExpertCache::load_expert`] is the dispatch-side entry point a backend calls before
//! computing a token's experts: `true` = the expert was already resident, `false` = it had to be
//! loaded. Capacity comes from `VIPERA_MOE_CACHE_N`; unset or `0` leaves the cache disabled — the
//! baseline behavior before it was added.

use std::cmp::Ordering;
use std::collections::HashMap;

// Re-exported so a backend that depends only on the runtime can drive [`MoeRouter`] through its
// [`MoeOffloader`] contract without adding a dependency edge of its own.
pub use vipera_traits::MoeOffloader;

/// Window of recent accesses kept per expert for [`MoEExpertCache::hotness`].
const FREQ_WINDOW: usize = 64;

/// An LRU cache of hot experts with per-expert rolling-window access frequency tracking.
///
/// Disabled when built with capacity `0`: [`load_expert`](MoEExpertCache::load_expert) then
/// reports every expert as a miss and nothing is held.
pub struct MoEExpertCache {
    /// How many experts the cache holds; `0` disables it.
    capacity: usize,
    /// Resident experts: index → tick of its last use (smallest ticks evicted first).
    resident: HashMap<u32, u64>,
    /// Recent access ticks per expert, trimmed to [`FREQ_WINDOW`] entries.
    history: HashMap<u32, Vec<u64>>,
    /// Monotonic clock the recency ticks come from.
    clock: u64,
}

impl MoEExpertCache {
    /// A cache that holds at most `capacity` experts. Capacity `0` disables the cache: every
    /// load is a miss and nothing is resident.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            resident: HashMap::new(),
            history: HashMap::new(),
            clock: 0,
        }
    }

    /// A cache sized by `VIPERA_MOE_CACHE_N`; unset or `0` disables it (the default).
    pub fn from_env() -> Self {
        Self::new(Self::env_capacity())
    }

    /// `VIPERA_MOE_CACHE_N` parsed as a capacity. Unset or unparseable means `0` (disabled).
    pub fn env_capacity() -> usize {
        Self::env_capacity_from(std::env::var("VIPERA_MOE_CACHE_N").ok())
    }

    /// Capacity for a raw `VIPERA_MOE_CACHE_N` value; `None` or unparseable means `0`.
    pub fn env_capacity_from(value: Option<String>) -> usize {
        value
            .as_deref()
            .map_or(0, |value| value.trim().parse::<usize>().unwrap_or(0))
    }

    /// How many experts the cache holds; `0` when disabled.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the cache holds experts at all.
    pub fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    /// Whether `idx` is currently resident (no load needed).
    pub fn contains(&self, idx: usize) -> bool {
        self.resident.contains_key(&(idx as u32))
    }

    /// Accesses recorded for `idx` in the rolling window; `0` when never loaded.
    pub fn hotness(&self, idx: usize) -> usize {
        self.history.get(&(idx as u32)).map_or(0, Vec::len)
    }

    /// Load `idx` through the cache: `true` when it was already resident, `false` when a load
    /// was needed. On a miss with a full cache, the least recently used expert is evicted.
    pub fn load_expert(&mut self, idx: usize) -> bool {
        let expert = idx as u32;
        self.clock += 1;
        let now = self.clock;

        let history = self.history.entry(expert).or_default();
        history.push(now);
        if history.len() > FREQ_WINDOW {
            history.drain(..history.len() - FREQ_WINDOW);
        }

        if self.capacity == 0 {
            return false;
        }
        if let Some(tick) = self.resident.get_mut(&expert) {
            *tick = now;
            return true;
        }
        if self.resident.len() >= self.capacity {
            let victim = self
                .resident
                .iter()
                .min_by_key(|(_, tick)| **tick)
                .map(|(expert, _)| *expert);
            if let Some(victim) = victim {
                self.resident.remove(&victim);
            }
        }
        self.resident.insert(expert, now);
        false
    }
}

/// Compare two `(logit, index)` pairs so the higher logit ranks first and ties go to the lower
/// index. `NaN` ranks below every other value, including negative infinity, and ties among `NaN`s
/// go to the lower index.
fn logit_rank(a: f32, a_idx: usize, b: f32, b_idx: usize) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => b_idx.cmp(&a_idx),
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a
            .partial_cmp(&b)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b_idx.cmp(&a_idx)),
    }
}

/// Select the experts a token needs from its router logits.
///
/// A configured shared expert is written first when it is in range, then the `top_k` routed
/// experts follow in descending logit order. Ties go to the lower index and `NaN` logits rank
/// below every other value, so the order is total and deterministic. An expert appears at most
/// once: a shared expert that would also be routed is not repeated. `top_k` is clamped to the
/// number of available routed experts, and results are appended to `out`.
pub fn route_topk(logits: &[f32], top_k: usize, shared_expert: Option<usize>, out: &mut Vec<u32>) {
    let shared = shared_expert.filter(|&idx| idx < logits.len());
    if let Some(shared) = shared {
        out.push(shared as u32);
    }

    let mut routed: Vec<usize> = (0..logits.len())
        .filter(|&idx| Some(idx) != shared)
        .collect();
    routed.sort_by(|&a, &b| logit_rank(logits[b], b, logits[a], a));
    for &idx in routed.iter().take(top_k.min(routed.len())) {
        out.push(idx as u32);
    }
}

/// A top-k router with an optional always-on shared expert: the real [`MoeOffloader`] policy.
///
/// Its `select_experts` implementation computes the same selection as [`route_topk`], capped by
/// the caller's fetch `capacity`. The shared expert is fetched first so a tight capacity never
/// drops it in favour of a routed expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeRouter {
    /// Number of routed experts picked per token, before the shared expert is added.
    pub top_k: usize,
    /// Index of the always-on shared expert, when the layer has one.
    pub shared_expert: Option<usize>,
}

impl MoeRouter {
    /// A router selecting `top_k` routed experts, with no shared expert.
    pub const fn new(top_k: usize) -> Self {
        Self {
            top_k,
            shared_expert: None,
        }
    }

    /// A router selecting `top_k` routed experts plus an always-on `shared_expert`.
    pub const fn with_shared(top_k: usize, shared_expert: usize) -> Self {
        Self {
            top_k,
            shared_expert: Some(shared_expert),
        }
    }
}

impl MoeOffloader for MoeRouter {
    fn name(&self) -> &'static str {
        "topk-shared"
    }

    fn select_experts(&self, router_logits: &[f32], capacity: usize, out: &mut Vec<u32>) {
        let start = out.len();
        route_topk(
            router_logits,
            self.top_k.min(capacity),
            self.shared_expert,
            out,
        );
        let selected = out.len() - start;
        if selected > capacity {
            out.truncate(start + capacity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn miss_then_hit_on_resident_expert() {
        let mut cache = MoEExpertCache::new(2);
        assert!(!cache.load_expert(0)); // first load: miss
        assert!(cache.contains(0));
        assert!(cache.load_expert(0)); // resident now: hit
        assert!(!cache.load_expert(7)); // a different expert is a miss
        assert!(cache.load_expert(7));
    }

    #[test]
    fn lru_evicts_least_recently_used_first() {
        let mut cache = MoEExpertCache::new(2);
        assert!(!cache.load_expert(0));
        assert!(!cache.load_expert(1));
        assert!(!cache.load_expert(2)); // capacity 2: 0 is the least recently used
        assert!(!cache.contains(0));
        assert!(cache.contains(1));
        assert!(cache.contains(2));

        assert!(!cache.load_expert(0)); // still a miss — it was evicted
        assert!(!cache.contains(1)); // touching 0 evicted 1, the next least recent
        assert!(cache.contains(0));
        assert!(cache.contains(2));
    }

    #[test]
    fn hotness_tracks_accesses_in_rolling_window() {
        let mut cache = MoEExpertCache::new(4);
        for _ in 0..FREQ_WINDOW + 1 {
            cache.load_expert(3);
        }
        assert_eq!(cache.hotness(3), FREQ_WINDOW);
        cache.load_expert(0);
        assert_eq!(cache.hotness(0), 1);
        assert_eq!(cache.hotness(99), 0);
    }

    #[test]
    fn zero_capacity_disables_the_cache() {
        let mut cache = MoEExpertCache::new(0);
        assert!(!cache.is_enabled());
        for idx in 0..8 {
            assert!(!cache.load_expert(idx));
            assert!(!cache.contains(idx));
        }
        assert_eq!(cache.hotness(4), 1); // frequency tracking still counts
    }

    #[test]
    fn env_capacity_reads_vipera_moe_cache_n() {
        // A missing or unparseable value disables the cache; a number sizes it.
        assert_eq!(MoEExpertCache::env_capacity_from(None), 0);
        assert_eq!(MoEExpertCache::env_capacity_from(Some("0".into())), 0);
        assert_eq!(MoEExpertCache::env_capacity_from(Some("16".into())), 16);
        assert_eq!(MoEExpertCache::env_capacity_from(Some(" 7 ".into())), 7);
        assert_eq!(MoEExpertCache::env_capacity_from(Some("garbage".into())), 0);
        assert_eq!(
            MoEExpertCache::env_capacity(),
            MoEExpertCache::env_capacity_from(std::env::var("VIPERA_MOE_CACHE_N").ok())
        );
        assert_eq!(
            MoEExpertCache::from_env().capacity(),
            MoEExpertCache::env_capacity()
        );
    }

    /// Independent oracle: repeatedly scan for the best remaining expert instead of sorting.
    /// Written from the documented ordering, not from [`route_topk`]'s implementation.
    fn reference_better(a: f32, a_idx: usize, b: f32, b_idx: usize) -> bool {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => a_idx < b_idx,
            (true, false) => false,
            (false, true) => true,
            (false, false) => {
                if a != b {
                    a > b
                } else {
                    a_idx < b_idx
                }
            }
        }
    }

    fn reference_route(logits: &[f32], top_k: usize, shared: Option<usize>) -> Vec<u32> {
        let shared = shared.filter(|&idx| idx < logits.len());
        let mut picked = Vec::new();
        if let Some(shared) = shared {
            picked.push(shared as u32);
        }
        let mut remaining: Vec<usize> = (0..logits.len())
            .filter(|&idx| Some(idx) != shared)
            .collect();
        for _ in 0..top_k.min(remaining.len()) {
            let mut best = 0usize;
            for (pos, &idx) in remaining.iter().enumerate().skip(1) {
                let incumbent = remaining[best];
                if reference_better(logits[idx], idx, logits[incumbent], incumbent) {
                    best = pos;
                }
            }
            picked.push(remaining.remove(best) as u32);
        }
        picked
    }

    #[test]
    fn route_topk_matches_an_independent_reference() {
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };

        for case in 0..256 {
            let n = case % 17 + 1;
            let mut logits = Vec::with_capacity(n);
            for _ in 0..n {
                let pick = next() % 11;
                let magnitude = ((next() % 2001) as i64 - 1000) as f32 / 10.0;
                logits.push(match pick {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    _ => magnitude,
                });
            }
            let top_k = case % (n + 3);
            let shared = if case % 3 == 0 {
                Some(case % (n + 2))
            } else {
                None
            };

            let mut got = Vec::new();
            route_topk(&logits, top_k, shared, &mut got);
            let want = reference_route(&logits, top_k, shared);
            assert_eq!(
                got, want,
                "case {case}: logits={logits:?}, top_k={top_k}, shared={shared:?}"
            );
        }
    }

    #[test]
    fn route_topk_orders_nan_below_everything_and_breaks_ties_by_index() {
        let logits = [f32::NAN, 1.0, 1.0, -2.0, f32::NEG_INFINITY, f32::NAN];
        let mut got = Vec::new();
        route_topk(&logits, logits.len(), None, &mut got);
        assert_eq!(got, vec![1, 2, 3, 4, 0, 5]);
    }

    #[test]
    fn route_topk_includes_the_shared_expert_once_and_first() {
        let logits = [0.1, 0.9, 0.5, 0.7];
        let mut got = Vec::new();
        route_topk(&logits, 2, Some(2), &mut got);
        assert_eq!(got, vec![2, 1, 3]);

        // A shared expert that is also in the top-k is not selected twice.
        got.clear();
        route_topk(&logits, 2, Some(1), &mut got);
        assert_eq!(got, vec![1, 3, 2]);

        // An out-of-range shared expert is ignored.
        got.clear();
        route_topk(&logits, 2, Some(9), &mut got);
        assert_eq!(got, vec![1, 3]);

        // `top_k == 0` still fetches a valid shared expert.
        got.clear();
        route_topk(&logits, 0, Some(2), &mut got);
        assert_eq!(got, vec![2]);
    }

    #[test]
    fn moe_router_is_a_real_offloader_not_an_inert_stub() {
        let router = MoeRouter::with_shared(2, 2);
        let offloader: &dyn MoeOffloader = &router;
        let mut experts = Vec::new();
        offloader.select_experts(&[0.1, 0.9, 0.5, 0.7], 4, &mut experts);
        assert_eq!(experts, vec![2, 1, 3]);
        assert_eq!(offloader.name(), "topk-shared");
    }

    #[test]
    fn select_experts_respects_capacity_and_appends() {
        let router = MoeRouter::with_shared(3, 2);
        let mut experts = vec![99];
        router.select_experts(&[0.1, 0.9, 0.5, 0.7], 2, &mut experts);
        assert_eq!(experts, vec![99, 2, 1]);

        // A zero capacity fetches nothing, even with a shared expert configured.
        let mut none = Vec::new();
        router.select_experts(&[0.1, 0.9], 0, &mut none);
        assert!(none.is_empty());
    }
}
