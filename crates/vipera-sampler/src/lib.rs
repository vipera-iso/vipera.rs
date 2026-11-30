//! Deterministic token sampling.
//!
//! Every source of randomness comes from [`Rng`], which is seeded only from `SamplerConfig::seed`.
//! Two samplers with the same seed, the same config and the same sequence of calls return the same
//! ids on every machine, which is what makes a failing generation reproducible.
//!
//! Policies apply in a fixed order: repetition penalty, temperature, top-k, top-p, min-p. A
//! temperature of `0` means greedy and skips every other filter, matching the CLI contract.
//!
//! Grammar-constrained decoding is a separate layer: [`Grammar`] parses GBNF, [`GrammarState`] is
//! the cursor of one sequence, [`TokenMask`] turns that cursor into a per-id allow list, and
//! [`Sampler::sample_masked`] applies the list before the strategy truncates.

#![warn(missing_docs)]

pub mod rng;

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use vipera_errors::ViperaError;
use vipera_traits::{
    LogitPenalty, Random, Registry, SampleError, SampleRequest, Sampler as Strategy,
};

pub use rng::Rng;

/// How many token ids one request may bias.
pub const MAX_LOGIT_BIAS: usize = 16;

/// A token id and its log-probability.
pub type TokenLogprob = (u32, f32);

/// A draw: chosen token, its log-probability, and the requested alternatives.
pub type SampleDetails = (u32, f32, Vec<TokenLogprob>);

/// Sampling knobs. Defaults are the ones the CLI advertises.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    /// `0` selects greedy decoding.
    pub temperature: f32,
    /// Keep the `k` most likely tokens; `0` disables the cut.
    pub top_k: usize,
    /// Keep the shortest head of the distribution whose mass reaches `top_p`.
    pub top_p: f32,
    /// Drop tokens whose probability is below `min_p` times the best token's.
    pub min_p: f32,
    /// Penalty applied to tokens that already appear in the recent context; `1.0` disables it.
    pub repetition_penalty: f32,
    /// Constant subtracted from the logit of every token already seen; `0.0` disables it.
    pub presence_penalty: f32,
    /// Subtracted per occurrence of a token already seen; `0.0` disables it.
    pub frequency_penalty: f32,
    /// Additive bias by token id, at most [`MAX_LOGIT_BIAS`] entries; `-100` effectively bans one.
    pub logit_bias: [Option<(u32, f32)>; MAX_LOGIT_BIAS],
    /// Seed for every random choice in the run.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: [None; MAX_LOGIT_BIAS],
            seed: 0,
        }
    }
}

impl SamplerConfig {
    /// Reject values that cannot describe a distribution.
    pub fn validate(&self) -> Result<(), ViperaError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(ViperaError::invalid_argument(
                "temperature must be a finite number at or above 0",
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ViperaError::invalid_argument(
                "top_p must be greater than 0 and at most 1",
            ));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p >= 1.0 {
            return Err(ViperaError::invalid_argument(
                "min_p must be at least 0 and below 1",
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(ViperaError::invalid_argument(
                "repetition_penalty must be a finite number above 0",
            ));
        }
        for (name, value) in [
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            if !value.is_finite() || !(-2.0..=2.0).contains(&value) {
                return Err(ViperaError::invalid_argument(format!(
                    "{name} must be a finite number from -2 to 2"
                )));
            }
        }
        for bias in self.logit_bias.iter().flatten() {
            if !bias.1.is_finite() || !(-100.0..=100.0).contains(&bias.1) {
                return Err(ViperaError::invalid_argument(
                    "logit_bias values must be finite numbers from -100 to 100",
                ));
            }
        }
        Ok(())
    }
}

/// Every sampling strategy this build has, in the order help text should list them.
///
/// Adding one is a new [`Strategy`] implementation plus an entry here; a [`Sampler`] finds it by
/// name, so nothing else that samples has to change.
pub static SAMPLERS: Registry = Registry::new(&[&Greedy, &Temperature, &Topp]);

/// Greedy decoding: the best penalized logit, ties to the lowest id.
///
/// One pass, no allocation, and no randomness; it is in the registry so a caller can ask for it by
/// name instead of relying on `temperature == 0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Greedy;

impl Strategy for Greedy {
    fn name(&self) -> &'static str {
        "greedy"
    }

    fn draw(&self, request: &SampleRequest<'_>, _rng: &mut dyn Random) -> Result<u32, SampleError> {
        let mut best: Option<(u32, f32)> = None;
        for (id, logit) in request.logits.iter().enumerate() {
            if !logit.is_finite() {
                continue;
            }
            let value = request.penalty.apply(id, *logit);
            if !value.is_finite() {
                continue;
            }
            let better = match best {
                None => true,
                Some((best_id, best_value)) => {
                    value > best_value || (value == best_value && (id as u32) < best_id)
                }
            };
            if better {
                best = Some((id as u32, value));
            }
        }
        best.map_or(Err(SampleError::NoFiniteLogits), |(id, _)| Ok(id))
    }
}

/// Temperature sampling: penalize, keep a bounded head, cut by mass, draw one.
///
/// The softmax denominator is the mass of every finite logit, in logit order; only the candidates
/// come from the bounded selection, which is what keeps the per-token cost off the whole
/// vocabulary.
#[derive(Debug, Clone, Copy, Default)]
pub struct Temperature;

impl Strategy for Temperature {
    fn name(&self) -> &'static str {
        "temperature"
    }

    fn draw(&self, request: &SampleRequest<'_>, rng: &mut dyn Random) -> Result<u32, SampleError> {
        let logits = request.logits;
        let penalty = request.penalty;
        let scale = 1.0 / request.temperature;
        // `top_k` of 0 turns the cut off, and top-p alone can still keep a large share of the
        // vocabulary. Take a generous bounded head first and sort every logit only when the cut
        // really falls beyond it: for a peaked distribution the answer is inside a few hundred
        // entries, and sorting 151936 to find that is the whole cost of this stage.
        let uncut = request.top_k == 0;
        let bound = if uncut {
            NO_CUT_CANDIDATES
        } else {
            request.top_k
        };
        let mut weights = top_candidates(logits, penalty, bound);
        if weights.is_empty() {
            return Err(SampleError::NoFiniteLogits);
        }

        // The softmax denominator is still the mass of every finite logit, in logit order, which is
        // what the earlier version summed after it had allocated and sorted the whole vector. Only
        // the candidates come from the bounded selection now.
        let peak = weights[0].1 * scale;
        let mut total = 0.0_f32;
        for (id, logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                let penalized = penalty.apply(id, *logit);
                if penalized.is_finite() {
                    total += (penalized * scale - peak).exp();
                }
            }
        }
        // `NaN` compares false against everything, so it is caught by the finiteness check.
        if total <= 0.0 || !total.is_finite() {
            return Err(SampleError::NoMass);
        }

        for (_, weight) in weights.iter_mut() {
            *weight = (*weight * scale - peak).exp();
        }

        // `top_p` is compared against a share of the full mass, which is what the old division by
        // `total` did; keeping the weights unnormalized saves a division per candidate.
        let target_mass = request.top_p * total;
        let mut cut = mass_cut(&weights, target_mass);

        // The bounded head did not reach the cut, so the exact answer needs the tail too. This is
        // the only case that still sorts every logit, and it is the only case where it cannot be
        // avoided: top-p is defined over the whole distribution.
        if uncut && cut.is_none() && weights.len() < logits.len() {
            weights = top_candidates(logits, penalty, 0);
            for (_, weight) in weights.iter_mut() {
                *weight = (*weight * scale - peak).exp();
            }
            cut = mass_cut(&weights, target_mass);
        }

        weights.truncate(cut.unwrap_or(weights.len()));

        let threshold = request.min_p * weights[0].1;
        weights.retain(|(_, weight)| *weight >= threshold);

        let mass: f32 = weights.iter().map(|(_, weight)| *weight).sum();
        let target = rng.next_f64() * f64::from(mass);
        let mut running = 0.0f64;
        for (id, weight) in &weights {
            running += f64::from(*weight);
            if target < running {
                return Ok(*id);
            }
        }
        // Only reachable through floating-point rounding at the last candidate.
        weights
            .last()
            .map_or(Err(SampleError::NoMass), |(id, _)| Ok(*id))
    }
}

/// Top-p sampling: penalize, keep the shortest head of the distribution whose mass reaches
/// `top_p`, and draw one.
///
/// The [`Temperature`] shape with a smaller head: the candidate set is capped at [`TOPP_HEAD`], so
/// when the mass cut lands inside the head nothing is sorted, and the full vocabulary sort runs
/// only when the head is exhausted without the cut.
#[derive(Debug, Clone, Copy, Default)]
pub struct Topp;

impl Strategy for Topp {
    fn name(&self) -> &'static str {
        "topp"
    }

    fn draw(&self, request: &SampleRequest<'_>, rng: &mut dyn Random) -> Result<u32, SampleError> {
        let logits = request.logits;
        let penalty = request.penalty;
        let scale = 1.0 / request.temperature;
        let mut weights = top_candidates(logits, penalty, TOPP_HEAD);
        if weights.is_empty() {
            return Err(SampleError::NoFiniteLogits);
        }

        // The softmax denominator is the mass of every finite logit, in logit order, which is
        // what the earlier version summed after it had allocated and sorted the whole vector. Only
        // the candidates come from the bounded selection now.
        let peak = weights[0].1 * scale;
        let mut total = 0.0_f32;
        for (id, logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                let penalized = penalty.apply(id, *logit);
                if penalized.is_finite() {
                    total += (penalized * scale - peak).exp();
                }
            }
        }
        // `NaN` compares false against everything, so it is caught by the finiteness check.
        if total <= 0.0 || !total.is_finite() {
            return Err(SampleError::NoMass);
        }

        for (_, weight) in weights.iter_mut() {
            *weight = (*weight * scale - peak).exp();
        }

        // `top_p` is compared against a share of the full mass, which is what the old division by
        // `total` did; keeping the weights unnormalized saves a division per candidate.
        let target_mass = request.top_p * total;
        let mut cut = mass_cut(&weights, target_mass);

        // The bounded head did not reach the cut and is not the whole vocabulary, so the exact
        // answer needs the tail too. Unlike `Temperature`, the head here is a real cap, so this is
        // the only case where the sort happens.
        if cut.is_none() && weights.len() < logits.len() {
            weights = top_candidates(logits, penalty, 0);
            for (_, weight) in weights.iter_mut() {
                *weight = (*weight * scale - peak).exp();
            }
            cut = mass_cut(&weights, target_mass);
        }

        weights.truncate(cut.unwrap_or(weights.len()));

        let threshold = request.min_p * weights[0].1;
        weights.retain(|(_, weight)| *weight >= threshold);

        let mass: f32 = weights.iter().map(|(_, weight)| *weight).sum();
        let target = rng.next_f64() * f64::from(mass);
        let mut running = 0.0f64;
        for (id, weight) in &weights {
            running += f64::from(*weight);
            if target < running {
                return Ok(*id);
            }
        }
        // Only reachable through floating-point rounding at the last candidate.
        weights
            .last()
            .map_or(Err(SampleError::NoMass), |(id, _)| Ok(*id))
    }
}

/// Stateful sampler: holds the config, the generator, and the strategy they resolve to.
#[derive(Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: Rng,
    /// Resolved once at construction, from [`SAMPLERS`], so a build without the named strategy
    /// fails here rather than per token.
    strategy: &'static dyn Strategy,
}

impl fmt::Debug for Sampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sampler")
            .field("config", &self.config)
            .field("strategy", &self.strategy.name())
            .finish()
    }
}

impl Sampler {
    /// Build a sampler, rejecting an invalid config.
    pub fn new(config: SamplerConfig) -> Result<Self, ViperaError> {
        config.validate()?;
        // A temperature of 0 asks for greedy and skips every filter; anything else filters and
        // draws. The name is resolved against the registry so this build's list is the one truth
        // about which strategies exist.
        let name = if config.temperature == 0.0 {
            "greedy"
        } else {
            "temperature"
        };
        let strategy = SAMPLERS.find(name).ok_or_else(|| {
            ViperaError::internal(format!("this build has no {name} sampling strategy"))
        })?;
        Ok(Self {
            rng: Rng::from_seed(config.seed),
            config,
            strategy,
        })
    }

    /// The config in use.
    pub const fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Restart the random stream at `seed`, keeping the rest of the config.
    pub fn reseed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng.reseed(seed);
    }

    /// Pick the next token id and its log-probability under the same distribution.
    ///
    /// This costs one extra pass over the vocabulary to build the softmax denominator, so the
    /// engine only takes this path when a caller asked for logprobs.
    pub fn sample_with_logprob(
        &mut self,
        logits: &[f32],
        recent: &[u32],
    ) -> Result<(u32, f32), ViperaError> {
        let (token, logprob, _) = self.sample_with_details(logits, recent, 0)?;
        Ok((token, logprob))
    }

    /// Draw, and also return the `top_n` most likely tokens with their log-probabilities.
    ///
    /// `top_n = 0` skips the candidate scan. The chosen token is included when it ranks inside the
    /// cut, as OpenAI's `top_logprobs` expects.
    pub fn sample_with_details(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        top_n: usize,
    ) -> Result<SampleDetails, ViperaError> {
        let token = self.sample(logits, recent)?;
        let penalty = RepetitionPenalty::new(
            recent,
            self.config.repetition_penalty,
            self.config.presence_penalty,
            self.config.frequency_penalty,
            &self.config.logit_bias,
        );
        let temperature = if self.config.temperature > 0.0 {
            self.config.temperature
        } else {
            1.0
        };
        let scaled = |id: usize, logit: f32| penalty.apply(id, logit) / temperature;
        let mut max = f32::NEG_INFINITY;
        for (id, logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                max = max.max(scaled(id, *logit));
            }
        }
        if !max.is_finite() {
            return Err(ViperaError::invalid_argument(
                "every logit is NaN or infinite",
            ));
        }
        let mut mass = 0.0f32;
        for (id, logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                mass += (scaled(id, *logit) - max).exp();
            }
        }
        let log_mass = mass.ln();
        let chosen = scaled(token as usize, logits[token as usize]);
        let chosen = chosen - max - log_mass;
        let mut top = Vec::new();
        if top_n > 0 {
            for (id, logit) in logits.iter().enumerate() {
                if !logit.is_finite() {
                    continue;
                }
                let logprob = scaled(id, *logit) - max - log_mass;
                if !logprob.is_finite() {
                    continue;
                }
                let at = top
                    .iter()
                    .position(|(_, value): &(u32, f32)| logprob > *value)
                    .unwrap_or(top.len());
                top.insert(at, (id as u32, logprob));
                top.truncate(top_n);
            }
        }
        Ok((token, chosen, top))
    }

    /// Pick the next token id.
    ///
    /// `recent` is the context used by the repetition penalty; pass the most recent ids in any
    /// order. Non-finite logits are skipped rather than poisoning the distribution.
    pub fn sample(&mut self, logits: &[f32], recent: &[u32]) -> Result<u32, ViperaError> {
        if logits.is_empty() {
            return Err(ViperaError::invalid_argument(
                "cannot sample from empty logits",
            ));
        }

        let penalty = RepetitionPenalty::new(
            recent,
            self.config.repetition_penalty,
            self.config.presence_penalty,
            self.config.frequency_penalty,
            &self.config.logit_bias,
        );
        let request = SampleRequest {
            logits,
            penalty: &penalty,
            temperature: self.config.temperature,
            top_k: self.config.top_k,
            top_p: self.config.top_p,
            min_p: self.config.min_p,
        };
        let strategy = self.strategy;
        strategy
            .draw(&request, &mut self.rng)
            .map_err(|error| match error {
                SampleError::NoFiniteLogits => {
                    ViperaError::invalid_argument("every logit is NaN or infinite")
                }
                SampleError::NoMass => {
                    ViperaError::internal("softmax produced no usable probability mass")
                }
            })
    }

    /// Pick the next token, banning every id outside `mask`.
    ///
    /// The ban is applied to the logits before the strategy runs, so top-k, top-p and min-p only
    /// ever rank allowed tokens; a token banned after truncation would defeat the point.
    pub fn sample_masked(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        mask: &TokenMask,
    ) -> Result<u32, ViperaError> {
        let logits = mask.apply(logits)?;
        self.sample(&logits, recent)
    }

    /// Constrained draw for one sequence: build the mask from `state`, sample, return the next
    /// state. Each sequence keeps its own state, so nothing here is shared between requests.
    ///
    /// `vocab` maps token ids to their byte strings and must have one entry per logit.
    pub fn sample_with_grammar<V: AsRef<[u8]>>(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        vocab: &[V],
        state: &GrammarState,
    ) -> Result<(u32, GrammarState), ViperaError> {
        if logits.len() != vocab.len() {
            return Err(ViperaError::invalid_argument(
                "vocabulary length does not match the logits",
            ));
        }
        let mask = TokenMask::from_grammar(vocab, state);
        let token = self.sample_masked(logits, recent, &mask)?;
        let bytes = <V as AsRef<[u8]>>::as_ref(&vocab[token as usize]);
        let next = state
            .consume(bytes)
            .ok_or_else(|| ViperaError::internal("grammar rejected the sampled token"))?;
        Ok((token, next))
    }
}

/// How many of the leading candidates `target` mass needs, or `None` when the whole set falls short.
fn mass_cut(weights: &[(u32, f32)], target: f32) -> Option<usize> {
    let mut cumulative = 0.0;
    for (index, (_, weight)) in weights.iter().enumerate() {
        cumulative += weight;
        if cumulative >= target {
            return Some(index + 1);
        }
    }
    None
}

/// How many candidates the no-cut path keeps before deciding it has to sort the vocabulary.
///
/// 4096 is far more than top-p ever keeps on a language model — the head that reaches 0.95 of the
/// mass is usually under a hundred tokens — while staying small enough that the bounded selection
/// and the sort of the head together cost less than a millisecond.
const NO_CUT_CANDIDATES: usize = 4096;

/// How many leading candidates the [`Topp`] strategy holds before it decides the top-p cut is
/// beyond them and falls back to sorting the vocabulary.
///
/// 2048 keeps the bounded selection and the rare full sort together well under the cost the
/// no-cut head of [`Temperature`] pays.
const TOPP_HEAD: usize = 2048;

/// Descending by logit, then ascending by id, so the order is total and reproducible.
fn by_probability(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or(Ordering::Equal)
        .then(a.0.cmp(&b.0))
}

/// One logit with the ordering the sampler ranks by: higher first, ties to the lower id.
///
/// `Ord` rather than a comparator closure because the bounded selection below compares this key
/// once per logit, and a closure passed through a generic comes out cheaper than one through a
/// function pointer.
struct Ranked {
    value: f32,
    id: u32,
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.value
            .total_cmp(&other.value)
            .then(other.id.cmp(&self.id))
    }
}

/// The `top_k` best finite logits, best first, with the repetition penalty already applied.
///
/// `top_k` of 0 means no cut and falls back to sorting every logit, which is the honest reading of
/// that setting. Otherwise a heap of exactly `k` entries walks the vector once: each logit costs
/// one comparison against the worst kept entry, and an entry leaves the heap only when a better one
/// arrives, so the heap operations are `O(k log n)` in total instead of `O(n)`.
fn top_candidates(logits: &[f32], penalty: &dyn LogitPenalty, top_k: usize) -> Vec<(u32, f32)> {
    if top_k == 0 || top_k >= logits.len() {
        let mut all: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(id, logit)| {
                if !logit.is_finite() {
                    return None;
                }
                let value = penalty.apply(id, *logit);
                value.is_finite().then_some((id as u32, value))
            })
            .collect();
        all.sort_unstable_by(by_probability);
        return all;
    }

    let mut heap: BinaryHeap<Reverse<Ranked>> = BinaryHeap::with_capacity(top_k + 1);
    for (id, logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            continue;
        }
        let value = penalty.apply(id, *logit);
        if !value.is_finite() {
            continue;
        }
        let ranked = Ranked {
            value,
            id: id as u32,
        };
        if heap.len() < top_k {
            heap.push(Reverse(ranked));
        } else if heap.peek().is_some_and(|Reverse(worst)| ranked > *worst) {
            heap.pop();
            heap.push(Reverse(ranked));
        }
    }
    let mut best: Vec<(u32, f32)> = heap
        .into_iter()
        .map(|Reverse(ranked)| (ranked.id, ranked.value))
        .collect();
    best.sort_unstable_by(by_probability);
    best
}

/// The repetition penalty, applied in one binary search per logit.
///
/// The obvious loop over `recent` costs a scan of the whole logit vector per recent id, which is
/// tens of scans per token once the context is long. Sorting the handful of recent ids once turns
/// that into a `log n` lookup on the single pass that already visits every logit.
struct RepetitionPenalty {
    /// The penalized ids with their occurrence counts, sorted by id; empty when disabled.
    counts: Vec<(u32, u32)>,
    /// Additive per-id biases, sorted by id and deduplicated.
    bias: Vec<(u32, f32)>,
    factor: f32,
    presence: f32,
    frequency: f32,
}

impl LogitPenalty for RepetitionPenalty {
    fn apply(&self, id: usize, logit: f32) -> f32 {
        // The inherent method below, so the arithmetic exists once.
        RepetitionPenalty::apply(self, id, logit)
    }
}

impl Random for Rng {
    fn next_f64(&mut self) -> f64 {
        Rng::next_f64(self)
    }
}

impl RepetitionPenalty {
    fn new(
        recent: &[u32],
        factor: f32,
        presence: f32,
        frequency: f32,
        logit_bias: &[Option<(u32, f32)>],
    ) -> Self {
        let mut bias: Vec<(u32, f32)> = logit_bias.iter().flatten().copied().collect();
        bias.sort_unstable_by_key(|(id, _)| *id);
        bias.dedup_by_key(|(id, _)| *id);
        let disabled = factor == 1.0 && presence == 0.0 && frequency == 0.0;
        if recent.is_empty() || disabled {
            return Self {
                counts: Vec::new(),
                bias,
                factor,
                presence,
                frequency,
            };
        }
        let mut sorted = recent.to_vec();
        sorted.sort_unstable();
        let mut counts: Vec<(u32, u32)> = Vec::new();
        for id in sorted {
            match counts.last_mut() {
                Some((last, count)) if *last == id => *count += 1,
                _ => counts.push((id, 1)),
            }
        }
        Self {
            counts,
            bias,
            factor,
            presence,
            frequency,
        }
    }

    fn apply(&self, id: usize, logit: f32) -> f32 {
        let mut value = logit;
        if let Ok(at) = self
            .counts
            .binary_search_by_key(&(id as u32), |(id, _)| *id)
        {
            let count = self.counts[at].1;
            if self.factor != 1.0 {
                value = if value > 0.0 {
                    value / self.factor
                } else {
                    value * self.factor
                };
            }
            value -= self.presence + self.frequency * count as f32;
        }
        if let Ok(at) = self.bias.binary_search_by_key(&(id as u32), |(id, _)| *id) {
            value += self.bias[at].1;
        }
        value
    }
}

/// Why GBNF text could not be parsed into a grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarError {
    offset: usize,
    message: String,
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid GBNF at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for GrammarError {}

/// One node of a parsed GBNF expression.
///
/// The language is over raw bytes, which is what a tokenizer's vocabulary is made of; the grammar
/// never needs to know how bytes are grouped into tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Expr {
    /// The language containing only the empty string.
    Epsilon,
    /// The empty language.
    Dead,
    /// An exact byte string.
    Literal(Vec<u8>),
    /// One byte out of a set of inclusive ranges.
    Class(CharClass),
    /// A reference to a named rule.
    Ref(String),
    /// Every part, in order.
    Seq(Vec<Expr>),
    /// Any one branch.
    Alt(Vec<Expr>),
    /// `inner` repeated between `min` and `max` times; `None` means unbounded.
    Repeat(Box<Expr>, usize, Option<usize>),
}

/// A set of allowed bytes, optionally inverted.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CharClass {
    negated: bool,
    ranges: Vec<(u8, u8)>,
}

impl CharClass {
    fn matches(&self, byte: u8) -> bool {
        let inside = self
            .ranges
            .iter()
            .any(|&(low, high)| byte >= low && byte <= high);
        inside != self.negated
    }
}

/// Collapse a sequence, dropping empty parts and making any dead part fatal.
fn seq(parts: Vec<Expr>) -> Expr {
    let mut flat = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            Expr::Epsilon => {}
            Expr::Dead => return Expr::Dead,
            Expr::Seq(more) => flat.extend(more),
            other => flat.push(other),
        }
    }
    match flat.len() {
        0 => Expr::Epsilon,
        1 => flat.pop().expect("length was checked"),
        _ => Expr::Seq(flat),
    }
}

/// Collapse an alternation, dropping dead branches and duplicates.
fn alt(branches: Vec<Expr>) -> Expr {
    let mut flat: Vec<Expr> = Vec::with_capacity(branches.len());
    for branch in branches {
        match branch {
            Expr::Dead => {}
            Expr::Alt(more) => {
                for nested in more {
                    if !flat.contains(&nested) {
                        flat.push(nested);
                    }
                }
            }
            other => {
                if !flat.contains(&other) {
                    flat.push(other);
                }
            }
        }
    }
    match flat.len() {
        0 => Expr::Dead,
        1 => flat.pop().expect("length was checked"),
        _ => Expr::Alt(flat),
    }
}

/// Build a repetition, folding the two degenerate cases into `Epsilon` / `Alt`.
fn repeat_expr(inner: Expr, min: usize, max: Option<usize>) -> Expr {
    if max == Some(0) || inner == Expr::Epsilon {
        return Expr::Epsilon;
    }
    if min == 0 && max == Some(1) {
        return alt(vec![Expr::Epsilon, inner]);
    }
    Expr::Repeat(Box::new(inner), min, max)
}

/// Can `expr` match the empty byte string? Cyclic references are treated as non-nullable: a cycle
/// that can end has a non-cyclic branch that says so, and a cycle that cannot end must not spin.
fn nullable(expr: &Expr, rules: &HashMap<String, Expr>, seen: &mut HashSet<String>) -> bool {
    match expr {
        Expr::Epsilon => true,
        Expr::Dead | Expr::Literal(_) | Expr::Class(_) => false,
        Expr::Ref(name) => {
            if !seen.insert(name.clone()) {
                return false;
            }
            let result = rules
                .get(name)
                .is_some_and(|rule| nullable(rule, rules, seen));
            seen.remove(name);
            result
        }
        Expr::Seq(parts) => parts.iter().all(|part| nullable(part, rules, seen)),
        Expr::Alt(branches) => branches.iter().any(|branch| nullable(branch, rules, seen)),
        Expr::Repeat(inner, min, _) => *min == 0 || nullable(inner, rules, seen),
    }
}

/// Does `expr` accept no byte string at all? Used to drop branches that cannot continue.
fn is_dead(expr: &Expr, rules: &HashMap<String, Expr>, seen: &mut HashSet<String>) -> bool {
    match expr {
        Expr::Dead => true,
        Expr::Epsilon | Expr::Literal(_) | Expr::Class(_) => false,
        Expr::Ref(name) => {
            if !seen.insert(name.clone()) {
                return false;
            }
            let result = rules
                .get(name)
                .is_some_and(|rule| is_dead(rule, rules, seen));
            seen.remove(name);
            result
        }
        Expr::Seq(parts) => parts.iter().any(|part| is_dead(part, rules, seen)),
        Expr::Alt(branches) => branches.iter().all(|branch| is_dead(branch, rules, seen)),
        Expr::Repeat(inner, min, _) => *min > 0 && is_dead(inner, rules, seen),
    }
}

/// The residual expression after one byte: Brzozowski's derivative, restricted to bytes.
const DERIVE_DEPTH_LIMIT: usize = 64;

fn derive(expr: &Expr, byte: u8, rules: &HashMap<String, Expr>, depth: usize) -> Expr {
    if depth > DERIVE_DEPTH_LIMIT {
        return Expr::Dead;
    }
    match expr {
        Expr::Epsilon | Expr::Dead => Expr::Dead,
        Expr::Literal(bytes) => match bytes.split_first() {
            Some((first, rest)) if *first == byte => {
                if rest.is_empty() {
                    Expr::Epsilon
                } else {
                    Expr::Literal(rest.to_vec())
                }
            }
            _ => Expr::Dead,
        },
        Expr::Class(class) => {
            if class.matches(byte) {
                Expr::Epsilon
            } else {
                Expr::Dead
            }
        }
        Expr::Ref(name) => rules
            .get(name)
            .map_or(Expr::Dead, |rule| derive(rule, byte, rules, depth + 1)),
        Expr::Alt(branches) => alt(branches
            .iter()
            .map(|branch| derive(branch, byte, rules, depth))
            .collect()),
        Expr::Seq(parts) => match parts.split_first() {
            None => Expr::Dead,
            Some((first, rest)) => {
                let tail = seq(rest.to_vec());
                let mut options = Vec::with_capacity(2);
                // Consume this byte in the first part, then keep the rest of the sequence.
                let headed = seq(vec![derive(first, byte, rules, depth), tail.clone()]);
                if !is_dead(&headed, rules, &mut HashSet::new()) {
                    options.push(headed);
                }
                // The first part may also match empty, in which case this byte goes to the rest.
                if nullable(first, rules, &mut HashSet::new()) {
                    let continued = derive(&tail, byte, rules, depth);
                    if !is_dead(&continued, rules, &mut HashSet::new()) {
                        options.push(continued);
                    }
                }
                alt(options)
            }
        },
        Expr::Repeat(inner, min, max) => seq(vec![
            derive(inner, byte, rules, depth),
            repeat_expr(
                inner.as_ref().clone(),
                min.saturating_sub(1),
                max.map(|bound| bound.saturating_sub(1)),
            ),
        ]),
    }
}

/// A recursive-descent parser for the GBNF subset the sampler constrains: rules, alternation,
/// sequences, quoted literals, byte classes, groups, and `*`, `+`, `?` repetition.
struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn err(&self, message: impl Into<String>) -> GrammarError {
        GrammarError {
            offset: self.pos,
            message: message.into(),
        }
    }

    fn expect(&mut self, token: &[u8], what: &str) -> Result<(), GrammarError> {
        if self.src.get(self.pos..self.pos + token.len()) == Some(token) {
            self.pos += token.len();
            Ok(())
        } else {
            Err(self.err(format!("expected {what}")))
        }
    }

    fn identifier(&mut self) -> Result<String, GrammarError> {
        let start = self.pos;
        match self.peek() {
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => self.pos += 1,
            _ => return Err(self.err("expected a rule name")),
        }
        while self
            .peek()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        {
            self.pos += 1;
        }
        Ok(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
    }

    /// A new rule starts at the beginning of a line. Indented lines continue the previous rule, so
    /// a rule reference on a continuation line is not mistaken for a definition.
    fn at_rule_start(&self) -> bool {
        let mut at = self.pos;
        while self
            .src
            .get(at)
            .is_some_and(|byte| *byte == b' ' || *byte == b'\t')
        {
            at += 1;
        }
        if at != 0 && self.src.get(at - 1) != Some(&b'\n') {
            return false;
        }
        let start = at;
        if !self
            .src
            .get(at)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
        {
            return false;
        }
        while self
            .src
            .get(at)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'-')
        {
            at += 1;
        }
        if at == start {
            return false;
        }
        while self
            .src
            .get(at)
            .is_some_and(|byte| *byte == b' ' || *byte == b'\t')
        {
            at += 1;
        }
        self.src.get(at..at + 3) == Some(b"::=".as_slice())
    }

    fn hex_digit(&mut self) -> Option<u8> {
        match self.bump()? {
            byte @ b'0'..=b'9' => Some(byte - b'0'),
            byte @ b'a'..=b'f' => Some(byte - b'a' + 10),
            byte @ b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }

    fn hex_byte(&mut self) -> Result<u8, GrammarError> {
        let high = self
            .hex_digit()
            .ok_or_else(|| self.err("expected a hex digit"))?;
        let low = self
            .hex_digit()
            .ok_or_else(|| self.err("expected a hex digit"))?;
        Ok((high << 4) | low)
    }

    fn escaped_byte(&mut self) -> Result<u8, GrammarError> {
        match self.bump() {
            Some(b'n') => Ok(b'\n'),
            Some(b'r') => Ok(b'\r'),
            Some(b't') => Ok(b'\t'),
            Some(b'\\') => Ok(b'\\'),
            Some(b'"') => Ok(b'"'),
            Some(b']') => Ok(b']'),
            Some(b'-') => Ok(b'-'),
            Some(b'^') => Ok(b'^'),
            Some(b'x') => self.hex_byte(),
            Some(other) => Err(GrammarError {
                offset: self.pos - 1,
                message: format!("unknown escape \\{}", other as char),
            }),
            None => Err(self.err("unterminated escape")),
        }
    }

    fn literal(&mut self) -> Result<Expr, GrammarError> {
        self.pos += 1; // opening quote
        let mut bytes = Vec::new();
        loop {
            match self.bump() {
                Some(b'"') => {
                    return Ok(if bytes.is_empty() {
                        Expr::Epsilon
                    } else {
                        Expr::Literal(bytes)
                    });
                }
                Some(b'\\') => bytes.push(self.escaped_byte()?),
                Some(byte) => bytes.push(byte),
                None => return Err(self.err("unterminated literal")),
            }
        }
    }

    fn char_class(&mut self) -> Result<Expr, GrammarError> {
        self.pos += 1; // '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while self.peek().is_some_and(|byte| byte != b']') {
            let first = self.escaped_or_plain()?;
            if self.peek() == Some(b'-') && self.src.get(self.pos + 1) != Some(&b']') {
                self.pos += 1;
                let last = self.escaped_or_plain()?;
                if first > last {
                    return Err(self.err("reversed character range"));
                }
                ranges.push((first, last));
            } else {
                ranges.push((first, first));
            }
        }
        if self.bump() != Some(b']') {
            return Err(self.err("unterminated character class"));
        }
        if ranges.is_empty() {
            return Err(self.err("empty character class"));
        }
        Ok(Expr::Class(CharClass { negated, ranges }))
    }

    fn escaped_or_plain(&mut self) -> Result<u8, GrammarError> {
        match self.bump() {
            Some(b'\\') => self.escaped_byte(),
            Some(byte) => Ok(byte),
            None => Err(self.err("unterminated character class")),
        }
    }

    fn primary(&mut self) -> Result<Expr, GrammarError> {
        match self.peek() {
            Some(b'"') => self.literal(),
            Some(b'[') => self.char_class(),
            Some(b'(') => {
                self.pos += 1;
                let inner = self.alternation()?;
                self.skip_ws();
                self.expect(b")", "')'")?;
                Ok(inner)
            }
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => {
                Ok(Expr::Ref(self.identifier()?))
            }
            _ => Err(self.err("expected a literal, class, group, or rule name")),
        }
    }

    fn repetition(&mut self) -> Result<Expr, GrammarError> {
        let primary = self.primary()?;
        match self.peek() {
            Some(b'*') => {
                self.pos += 1;
                Ok(repeat_expr(primary, 0, None))
            }
            Some(b'+') => {
                self.pos += 1;
                Ok(repeat_expr(primary, 1, None))
            }
            Some(b'?') => {
                self.pos += 1;
                Ok(repeat_expr(primary, 0, Some(1)))
            }
            _ => Ok(primary),
        }
    }

    fn sequence(&mut self) -> Result<Expr, GrammarError> {
        let mut parts = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                None | Some(b'|' | b')') => break,
                _ if self.at_rule_start() => break,
                _ => parts.push(self.repetition()?),
            }
        }
        Ok(seq(parts))
    }

    fn alternation(&mut self) -> Result<Expr, GrammarError> {
        let mut branches = vec![self.sequence()?];
        loop {
            self.skip_ws();
            if self.peek() == Some(b'|') {
                self.pos += 1;
                branches.push(self.sequence()?);
            } else {
                break;
            }
        }
        Ok(alt(branches))
    }

    fn grammar(mut self) -> Result<Grammar, GrammarError> {
        let mut rules = HashMap::new();
        loop {
            self.skip_ws();
            if self.peek().is_none() {
                break;
            }
            let name = self.identifier()?;
            self.skip_ws();
            self.expect(b"::=", "'::='")?;
            let expr = self.alternation()?;
            rules.insert(name, expr);
        }
        if !rules.contains_key("root") {
            return Err(self.err("a grammar needs a `root` rule"));
        }
        Ok(Grammar {
            rules: Arc::new(rules),
        })
    }
}

/// A parsed GBNF grammar. The rules are shared, so a state per sequence is just a cursor plus a
/// reference to this grammar.
#[derive(Debug, Clone)]
pub struct Grammar {
    rules: Arc<HashMap<String, Expr>>,
}

impl Grammar {
    /// Parse GBNF text. A rule named `root` is required; each rule must start a line, and indented
    /// lines continue the rule above them.
    pub fn parse(src: &str) -> Result<Self, GrammarError> {
        Parser::new(src).grammar()
    }

    /// A fresh cursor for one sequence, at the grammar's `root` rule.
    pub fn start(&self) -> GrammarState {
        GrammarState {
            rules: Arc::clone(&self.rules),
            expr: Expr::Ref("root".to_owned()),
        }
    }
}

/// The grammar cursor of one sequence. Clone it to fork a beam; advancing one clone never touches
/// another.
#[derive(Debug, Clone)]
pub struct GrammarState {
    rules: Arc<HashMap<String, Expr>>,
    expr: Expr,
}

impl GrammarState {
    /// Whether the bytes consumed so far form a complete match.
    pub fn is_complete(&self) -> bool {
        nullable(&self.expr, &self.rules, &mut HashSet::new())
    }

    /// Whether `bytes` is a valid continuation from this state.
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        self.consume(bytes).is_some()
    }

    /// The state after consuming `bytes`, or `None` when they break the grammar.
    pub fn consume(&self, bytes: &[u8]) -> Option<Self> {
        let mut expr = self.expr.clone();
        for &byte in bytes {
            expr = derive(&expr, byte, &self.rules, 0);
            if is_dead(&expr, &self.rules, &mut HashSet::new()) {
                return None;
            }
        }
        Some(Self {
            rules: Arc::clone(&self.rules),
            expr,
        })
    }

    /// The 256 possible next bytes, marked with whether each can start a continuation.
    pub fn allowed_bytes(&self) -> [bool; 256] {
        let mut allowed = [false; 256];
        for (index, slot) in allowed.iter_mut().enumerate() {
            // `index` is in 0..256 by construction, so the cast is exact.
            let next = derive(&self.expr, index as u8, &self.rules, 0);
            *slot = !is_dead(&next, &self.rules, &mut HashSet::new());
        }
        allowed
    }
}

/// A per-token allow list, indexed by token id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    allowed: Vec<bool>,
}

impl TokenMask {
    /// Allow every id of a vocabulary with `len` entries.
    pub fn allow_all(len: usize) -> Self {
        Self {
            allowed: vec![true; len],
        }
    }

    /// Build a mask from an explicit allow list.
    pub fn from_allowed(allowed: Vec<bool>) -> Self {
        Self { allowed }
    }

    /// Keep only the tokens that `state` can consume as a continuation.
    pub fn from_grammar<V: AsRef<[u8]>>(vocab: &[V], state: &GrammarState) -> Self {
        Self {
            allowed: vocab
                .iter()
                .map(|token| state.accepts(<V as AsRef<[u8]>>::as_ref(token)))
                .collect(),
        }
    }

    /// How many token ids the mask covers.
    pub fn len(&self) -> usize {
        self.allowed.len()
    }

    /// Whether the mask covers no token ids at all.
    pub fn is_empty(&self) -> bool {
        self.allowed.is_empty()
    }

    /// Whether `id` may be sampled.
    pub fn is_allowed(&self, id: u32) -> bool {
        self.allowed.get(id as usize).copied().unwrap_or(false)
    }

    /// The logits with every banned id set to negative infinity. Non-finite logits are skipped by
    /// every strategy, so the ban happens before any truncation.
    pub fn apply(&self, logits: &[f32]) -> Result<Vec<f32>, ViperaError> {
        if logits.len() != self.allowed.len() {
            return Err(ViperaError::invalid_argument(
                "token mask length does not match the logits",
            ));
        }
        Ok(logits
            .iter()
            .zip(&self.allowed)
            .map(|(&logit, &allowed)| if allowed { logit } else { f32::NEG_INFINITY })
            .collect())
    }
}

/// Shared test fixture: both `tests` and `grammar_tests` build samplers with the same knobs.
#[cfg(test)]
fn sampler(temperature: f32, top_k: usize, top_p: f32, min_p: f32, penalty: f32) -> Sampler {
    Sampler::new(SamplerConfig {
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty: penalty,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        logit_bias: [None; MAX_LOGIT_BIAS],
        seed: 1234,
    })
    .expect("config is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strategy that exists only in this test, to prove the registry needs no change for a new
    /// policy: it is looked up and drawn from exactly like the ones the build ships.
    #[derive(Debug)]
    struct Lowest;

    impl Strategy for Lowest {
        fn name(&self) -> &'static str {
            "lowest"
        }

        fn draw(
            &self,
            request: &SampleRequest<'_>,
            _rng: &mut dyn Random,
        ) -> Result<u32, SampleError> {
            request
                .logits
                .iter()
                .enumerate()
                .min_by(|left, right| left.1.total_cmp(right.1))
                .map_or(Err(SampleError::NoFiniteLogits), |(id, _)| Ok(id as u32))
        }
    }

    static TEST_ONLY: Registry = Registry::new(&[&Lowest]);

    fn request<'a>(logits: &'a [f32], penalty: &'a RepetitionPenalty) -> SampleRequest<'a> {
        SampleRequest {
            logits,
            penalty,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
        }
    }

    #[test]
    fn a_strategy_that_only_exists_in_a_test_is_found_by_the_same_lookup() {
        let found = TEST_ONLY.find("lowest").expect("the test lists it");
        assert_eq!(found.name(), "lowest");
        let penalty = RepetitionPenalty::new(&[], 1.0, 0.0, 0.0, &[]);
        let logits = [1.0_f32, -2.0, 3.0];
        assert_eq!(
            found.draw(&request(&logits, &penalty), &mut Rng::from_seed(0)),
            Ok(1)
        );
    }

    #[test]
    fn the_registry_names_the_strategies_the_build_ships() {
        assert_eq!(
            SAMPLERS.names().collect::<Vec<_>>(),
            vec!["greedy", "temperature", "topp"]
        );
        assert_eq!(SAMPLERS.len(), 3);
    }

    #[test]
    fn topp_draws_a_valid_token_from_its_bounded_head() {
        // A synthetic vocabulary long enough that the top-p cut is not always inside the head.
        let logits: Vec<f32> = (0..20_000)
            .map(|at| (((at * 13) % 97) as f32) / 5.0)
            .collect();
        let penalty = RepetitionPenalty::new(&[], 1.0, 0.0, 0.0, &[]);
        let request = SampleRequest {
            logits: &logits,
            penalty: &penalty,
            temperature: 0.8,
            top_k: 0,
            top_p: 0.5,
            min_p: 0.0,
        };
        let token = SAMPLERS
            .find("topp")
            .expect("the build ships topp")
            .draw(&request, &mut Rng::from_seed(11))
            .expect("a token id");
        assert!(
            (token as usize) < logits.len(),
            "token {token} outside the vocabulary"
        );
    }

    #[test]
    fn the_registry_draws_the_same_token_as_a_configured_sampler() {
        let logits: Vec<f32> = (0..512).map(|at| ((at * 7) % 23) as f32 / 5.0).collect();
        for temperature in [0.0_f32, 0.8] {
            let config = SamplerConfig {
                temperature,
                seed: 99,
                ..SamplerConfig::default()
            };
            let mut sampler = Sampler::new(config).expect("config is valid");
            let expected = sampler.sample(&logits, &[]).expect("a token");

            let name = if temperature == 0.0 {
                "greedy"
            } else {
                "temperature"
            };
            let strategy = SAMPLERS.find(name).expect("the build ships it");
            let penalty = RepetitionPenalty::new(
                &[],
                config.repetition_penalty,
                config.presence_penalty,
                config.frequency_penalty,
                &config.logit_bias,
            );
            let request = SampleRequest {
                logits: &logits,
                penalty: &penalty,
                temperature: config.temperature,
                top_k: config.top_k,
                top_p: config.top_p,
                min_p: config.min_p,
            };
            assert_eq!(
                strategy.draw(&request, &mut Rng::from_seed(config.seed)),
                Ok(expected),
                "{name} disagreed with the sampler the engine uses"
            );
        }
    }

    #[test]
    fn zero_temperature_is_greedy() {
        let mut s = sampler(0.0, 0, 1.0, 0.0, 1.0);
        for _ in 0..50 {
            assert_eq!(s.sample(&[0.1, 5.0, 0.2], &[]).unwrap(), 1);
        }
    }

    #[test]
    fn greedy_breaks_ties_towards_the_lowest_id() {
        let mut s = sampler(0.0, 0, 1.0, 0.0, 1.0);
        assert_eq!(s.sample(&[2.0, 2.0, 2.0], &[]).unwrap(), 0);
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = sampler(1.0, 1, 1.0, 0.0, 1.0);
        for _ in 0..50 {
            assert_eq!(s.sample(&[0.3, 0.9, 0.6], &[]).unwrap(), 1);
        }
    }

    #[test]
    fn top_p_keeps_only_the_head_of_the_distribution() {
        let mut s = sampler(1.0, 0, 0.5, 0.0, 1.0);
        for _ in 0..200 {
            assert_eq!(s.sample(&[10.0, 0.0, 0.0], &[]).unwrap(), 0);
        }
    }

    #[test]
    fn min_p_drops_the_tail() {
        // The second token keeps roughly 0.47 of the mass, so a 0.95 floor removes it.
        let mut s = sampler(1.0, 0, 1.0, 0.95, 1.0);
        for _ in 0..200 {
            assert_eq!(s.sample(&[5.0, 4.9, -5.0], &[]).unwrap(), 0);
        }
    }

    #[test]
    fn non_finite_penalized_logits_are_skipped() {
        // -5 * 1e38 overflows to -inf after penalization; it must be skipped,
        // not treated as a finite (very negative) candidate that still wins
        // or poisons the softmax.
        let mut s = sampler(0.0, 0, 1.0, 0.0, 1e38);
        assert_eq!(s.sample(&[-5.0, 1.0], &[0]).unwrap(), 1);
        let mut t = sampler(1.0, 0, 1.0, 0.0, 1e38);
        assert_eq!(t.sample(&[-5.0, 1.0], &[0]).unwrap(), 1);
    }

    #[test]
    fn repetition_penalty_pushes_a_repeated_token_down() {
        let mut s = sampler(0.0, 0, 1.0, 0.0, 2.0);
        assert_eq!(s.sample(&[5.0, 4.0], &[]).unwrap(), 0);
        assert_eq!(s.sample(&[5.0, 4.0], &[0]).unwrap(), 1);
    }

    #[test]
    fn top_logprobs_returns_the_ranked_candidates() {
        let mut s = sampler(1.0, 0, 1.0, 0.0, 1.0);
        let (token, logprob, top) = s.sample_with_details(&[0.0, 0.0, 0.0], &[], 3).unwrap();
        assert_eq!(top.len(), 3);
        assert!(top.iter().any(|(id, _)| *id == token));
        let expected = (1.0f32 / 3.0).ln();
        for (_, probability) in &top {
            assert!((probability - expected).abs() < 1e-6, "{probability}");
        }
        assert!((logprob - expected).abs() < 1e-6);
    }

    #[test]
    fn the_chosen_token_logprob_matches_the_distribution() {
        let mut s = sampler(1.0, 0, 1.0, 0.0, 1.0);
        let (_token, logprob) = s.sample_with_logprob(&[0.0, 0.0], &[]).unwrap();
        assert!((logprob - 0.5f32.ln()).abs() < 1e-6, "{logprob}");
        // A token that dominates the distribution has a logprob close to zero.
        let (_token, logprob) = s.sample_with_logprob(&[20.0, 0.0], &[]).unwrap();
        assert!(logprob > -1e-6, "{logprob}");
    }

    #[test]
    fn presence_penalty_shifts_every_seen_token_once() {
        let config = SamplerConfig {
            temperature: 0.0,
            presence_penalty: 1.0,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(config).expect("config is valid");
        // 5.0 wins by 0.5; seeing it once costs 1.0, so the unseen token wins instead.
        assert_eq!(s.sample(&[5.0, 4.5], &[0]).unwrap(), 1);
        assert_eq!(s.sample(&[5.0, 4.5], &[]).unwrap(), 0);
    }

    #[test]
    fn frequency_penalty_scales_with_occurrences() {
        let config = SamplerConfig {
            temperature: 0.0,
            frequency_penalty: 0.6,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(config).expect("config is valid");
        // One occurrence costs 0.6, not enough to lose; five cost 3.0, which flips the argmax.
        assert_eq!(s.sample(&[6.0, 3.5], &[0]).unwrap(), 0);
        assert_eq!(s.sample(&[6.0, 3.5], &[0, 0, 0, 0, 0]).unwrap(), 1);
    }

    #[test]
    fn logit_bias_moves_one_token_without_touching_its_neighbours() {
        let mut biases = [None; MAX_LOGIT_BIAS];
        biases[0] = Some((1, 5.0));
        let config = SamplerConfig {
            temperature: 0.0,
            logit_bias: biases,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(config).expect("config is valid");
        // Equal logits; the bias alone decides the argmax.
        assert_eq!(s.sample(&[1.0, 1.0], &[]).unwrap(), 1);
        // A strong enough negative bias bans a token that would otherwise win.
        biases[0] = Some((0, -100.0));
        let config = SamplerConfig {
            temperature: 0.0,
            logit_bias: biases,
            ..SamplerConfig::default()
        };
        let mut s = Sampler::new(config).expect("config is valid");
        assert_eq!(s.sample(&[5.0, 4.0], &[]).unwrap(), 1);
    }

    #[test]
    fn a_long_logit_vector_is_cut_to_its_head() {
        // 200000 entries is the size of a real vocabulary, and the size at which selecting the
        // candidates costs less than sorting all of them.
        let mut logits = vec![-10.0_f32; 200_000];
        logits[123_456] = 8.0;
        logits[7] = 7.0;

        let mut ranked = sampler(1.0, 2, 1.0, 0.0, 1.0);
        for _ in 0..100 {
            assert!(matches!(ranked.sample(&logits, &[]).unwrap(), 123_456 | 7));
        }

        // Greedy reads the same maximum in one pass, with no vector and no sort.
        let mut greedy = sampler(0.0, 0, 1.0, 0.0, 1.0);
        assert_eq!(greedy.sample(&logits, &[]).unwrap(), 123_456);
    }

    #[test]
    fn without_top_k_top_p_cuts_the_head_of_a_long_vector() {
        let mut logits = vec![-20.0_f32; 200_000];
        logits[1] = 10.0;
        logits[199_999] = 9.9;
        let mut s = sampler(1.0, 0, 0.5, 0.0, 1.0);
        for _ in 0..100 {
            assert_eq!(s.sample(&logits, &[]).unwrap(), 1);
        }
    }

    #[test]
    fn without_top_k_a_flat_distribution_reaches_past_the_bounded_head() {
        // Equal logits put half the mass in the first 100000 ids, far beyond the 4096 candidates the
        // bounded head holds, so the whole vocabulary has to be ordered before the cut.
        let logits = vec![0.0_f32; 200_000];
        let mut s = sampler(1.0, 0, 0.5, 0.0, 1.0);
        for _ in 0..50 {
            let id = s.sample(&logits, &[]).unwrap();
            assert!(id < 100_000, "id {id} came from beyond the top-p half");
        }
    }

    #[test]
    fn non_finite_logits_are_skipped() {
        let mut s = sampler(0.0, 0, 1.0, 0.0, 1.0);
        assert_eq!(s.sample(&[f32::NAN, 1.0, f32::INFINITY], &[]).unwrap(), 1);
    }

    #[test]
    fn empty_or_unusable_logits_are_rejected() {
        let mut s = sampler(1.0, 0, 1.0, 0.0, 1.0);
        assert!(s.sample(&[], &[]).is_err());
        assert!(s.sample(&[f32::NAN, f32::NEG_INFINITY], &[]).is_err());
    }

    #[test]
    fn the_same_seed_replays_the_same_run() {
        let mut a = sampler(0.9, 40, 0.95, 0.0, 1.0);
        let mut b = sampler(0.9, 40, 0.95, 0.0, 1.0);
        let logits = [0.5, 0.4, 0.3, 0.2, 0.1];
        for _ in 0..64 {
            assert_eq!(
                a.sample(&logits, &[]).unwrap(),
                b.sample(&logits, &[]).unwrap()
            );
        }
    }

    #[test]
    fn a_different_seed_produces_a_different_run() {
        let mut a = sampler(1.0, 0, 1.0, 0.0, 1.0);
        let mut b = sampler(1.0, 0, 1.0, 0.0, 1.0);
        b.reseed(4321);
        let logits = [0.0, 0.0, 0.0];
        let run_a: Vec<u32> = (0..40).map(|_| a.sample(&logits, &[]).unwrap()).collect();
        let run_b: Vec<u32> = (0..40).map(|_| b.sample(&logits, &[]).unwrap()).collect();
        assert_ne!(run_a, run_b);
    }

    #[test]
    fn sampling_follows_the_distribution() {
        // log(3) versus 0 gives 0.75 / 0.25 at temperature 1.
        let mut s = sampler(1.0, 0, 1.0, 0.0, 1.0);
        let logits = [3.0f32.ln(), 0.0];
        let draws = 4_000;
        let first = (0..draws)
            .filter(|_| s.sample(&logits, &[]).unwrap() == 0)
            .count();
        let ratio = first as f32 / draws as f32;
        assert!((ratio - 0.75).abs() < 0.05, "ratio was {ratio}");
    }

    #[test]
    fn an_invalid_config_is_rejected() {
        for config in [
            SamplerConfig {
                temperature: -0.1,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                temperature: f32::NAN,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                top_p: 0.0,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                top_p: 1.5,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                min_p: 1.0,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                repetition_penalty: 0.0,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                presence_penalty: 2.1,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                frequency_penalty: -2.1,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                presence_penalty: f32::NAN,
                ..SamplerConfig::default()
            },
            SamplerConfig {
                logit_bias: [Some((0, 200.0)); MAX_LOGIT_BIAS],
                ..SamplerConfig::default()
            },
        ] {
            assert!(Sampler::new(config).is_err(), "accepted {config:?}");
        }
        assert!(Sampler::new(SamplerConfig::default()).is_ok());
    }
}

#[cfg(test)]
mod grammar_tests {
    use super::*;

    fn grammar(src: &str) -> Grammar {
        Grammar::parse(src).expect("the test grammar is valid")
    }

    fn vocab(tokens: &[&str]) -> Vec<Vec<u8>> {
        tokens
            .iter()
            .map(|token| token.as_bytes().to_vec())
            .collect()
    }

    #[test]
    fn gbnf_parses_rules_alternations_and_sequences() {
        let state = grammar("root ::= \"yes\" | \"no\"\n").start();
        assert!(state.accepts(b"yes"));
        assert!(state.accepts(b"no"));
        assert!(!state.accepts(b"maybe"));
        assert!(state.consume(b"yes").expect("a valid token").is_complete());
    }

    #[test]
    fn gbnf_char_class_handles_ranges_and_negation() {
        let state = grammar("root ::= [a-c]+\n").start();
        assert!(!state.is_complete());
        assert!(state.accepts(b"abc"));
        assert!(!state.accepts(b"abd"));

        let inverted = grammar("root ::= [^0-9]\n").start();
        assert!(inverted.accepts(b"x"));
        assert!(!inverted.accepts(b"5"));
        assert!(!inverted.accepts(b"xy"));
    }

    #[test]
    fn gbnf_repetition_enforces_bounds() {
        let any = grammar("root ::= \"a\"*\n").start();
        assert!(any.is_complete());
        assert!(any.accepts(b"aaa"));

        let some = grammar("root ::= \"a\"+\n").start();
        assert!(!some.is_complete());
        assert!(some.accepts(b"a"));

        let optional = grammar("root ::= \"a\"? \"b\"\n").start();
        assert!(optional.accepts(b"b"));
        assert!(optional.accepts(b"ab"));
        assert!(!optional.accepts(b"bb"));
    }

    #[test]
    fn gbnf_recursive_rules_consume_without_looping() {
        let state = grammar("root ::= \"a\" root | \"b\"\n").start();
        assert!(state.accepts(b"aaab"));
        assert!(!state.accepts(b"aaac"));
        assert!(state.consume(b"aaab").expect("a valid token").is_complete());
    }

    #[test]
    fn nullable_left_recursion_terminates() {
        // A cycle with a finite branch still derives; a cycle without one must not spin forever.
        let state = grammar("root ::= root | \"x\"\n").start();
        assert!(state.accepts(b"x"));
        assert!(!state.accepts(b"y"));
    }

    #[test]
    fn grammar_state_is_independent_per_sequence() {
        let grammar = grammar("root ::= \"a\" \"b\" | \"c\"\n");
        let first = grammar.start().consume(b"a").expect("a valid prefix");
        let second = grammar.start();
        assert!(first.accepts(b"b"));
        assert!(!first.accepts(b"c"));
        assert!(second.accepts(b"c"));
        assert!(second.consume(b"c").expect("a valid token").is_complete());
    }

    #[test]
    fn allowed_bytes_tracks_the_next_grammar_position() {
        let state = grammar("root ::= \"ab\"\n").start();
        let allowed = state.allowed_bytes();
        assert!(allowed[b'a' as usize]);
        assert!(!allowed[b'b' as usize]);

        let after_a = state.consume(b"a").expect("a valid prefix");
        let allowed = after_a.allowed_bytes();
        assert!(allowed[b'b' as usize]);
        assert!(!allowed[b'a' as usize]);
    }

    #[test]
    fn token_mask_keeps_only_tokens_the_grammar_allows() {
        let state = grammar("root ::= \"yes\" | \"no\"\n").start();
        let words = vocab(&["yes", "no", "maybe", "y", "es"]);
        let mask = TokenMask::from_grammar(&words, &state);
        assert!(mask.is_allowed(0));
        assert!(mask.is_allowed(1));
        assert!(!mask.is_allowed(2));
        assert!(mask.is_allowed(3));
        assert!(!mask.is_allowed(4));

        let after_y = state.consume(b"y").expect("a valid prefix");
        let mask = TokenMask::from_grammar(&words, &after_y);
        assert!(mask.is_allowed(4));
        assert!(!mask.is_allowed(0));
        assert!(!mask.is_allowed(1));
        assert!(!mask.is_allowed(3));
    }

    #[test]
    fn a_token_mask_is_applied_before_top_k_truncation() {
        // With top_k = 1 the unmasked draw is id 0. Banning it must let id 1 through, which is only
        // possible if the mask is applied before the head is cut.
        let mut sampler = sampler(1.0, 1, 1.0, 0.0, 1.0);
        let mask = TokenMask::from_allowed(vec![false, true, true]);
        for _ in 0..50 {
            assert_eq!(
                sampler
                    .sample_masked(&[10.0, 9.0, 0.0], &[], &mask)
                    .unwrap(),
                1
            );
        }
    }

    #[test]
    fn a_token_mask_changes_a_greedy_draw() {
        let mut sampler = sampler(0.0, 0, 1.0, 0.0, 1.0);
        let mask = TokenMask::from_allowed(vec![false, true, true]);
        assert_eq!(
            sampler
                .sample_masked(&[10.0, 9.0, 0.0], &[], &mask)
                .unwrap(),
            1
        );
    }

    #[test]
    fn a_token_mask_of_the_wrong_length_is_rejected() {
        let mut sampler = sampler(0.0, 0, 1.0, 0.0, 1.0);
        let mask = TokenMask::from_allowed(vec![true]);
        assert!(mask.apply(&[1.0]).is_ok());
        assert!(sampler.sample_masked(&[1.0, 2.0], &[], &mask).is_err());
    }

    #[test]
    fn constrained_sampling_advances_the_sequence_state() {
        let grammar = grammar("root ::= \"yes\" | \"no\"\n");
        let words = vocab(&["yes", "no", "maybe"]);
        let mut sampler = sampler(0.0, 0, 1.0, 0.0, 1.0);
        let state = grammar.start();
        // "maybe" has the highest logit but no grammar continuation, so "yes" must win.
        let (token, next) = sampler
            .sample_with_grammar(&[5.0, 4.0, 100.0], &[], &words, &state)
            .expect("a constrained draw");
        assert_eq!(token, 0);
        assert!(next.is_complete());
        assert!(grammar.start().accepts(b"no"));
    }

    #[test]
    fn vocab_length_must_match_the_logits() {
        let mut sampler = sampler(0.0, 0, 1.0, 0.0, 1.0);
        let words = vocab(&["yes", "no"]);
        let state = grammar("root ::= \"yes\"\n").start();
        assert!(
            sampler
                .sample_with_grammar(&[1.0], &[], &words, &state)
                .is_err()
        );
    }

    #[test]
    fn malformed_grammars_are_rejected() {
        for source in [
            "root \"a\"",
            "root ::= \"unterminated",
            "root ::= [a-",
            "root ::= [z-a]",
            "root ::= \"a\" \\q",
            "other ::= \"a\"",
            "root ::= ( \"a\" ",
        ] {
            assert!(Grammar::parse(source).is_err(), "accepted {source:?}");
        }
    }

    #[test]
    fn rule_references_are_not_mistaken_for_new_rules() {
        let state = grammar("root ::= word \"!\"\nword ::= \"hi\" | \"yo\"\n").start();
        assert!(state.accepts(b"hi!"));
        assert!(state.accepts(b"yo!"));
        assert!(!state.consume(b"hi").expect("a valid prefix").is_complete());
    }

    #[test]
    fn escapes_and_hex_bytes_are_decoded() {
        let state = grammar("root ::= \"\\n\" [\\x30-\\x39]\n").start();
        assert!(state.accepts(b"\n5"));
        assert!(!state.accepts(b"\nA"));
    }
}
