package main

import "strings"

// plrMinSamples is the minimum number of completed episodes a chain_*
// task must have had in the most recent round (success+failure+truncated,
// not a lifetime total - see taskOutcomeDelta) before plrChainWeights
// trusts its truncation rate enough to adjust its weight. Below this,
// one or two episodes could swing the rate from 0 to 1 and back on pure
// noise.
const plrMinSamples = 10

// plrMaxMultiplier caps how much a single round's truncation rate can
// inflate a chain_* task's base weight, so one bad round can never make a
// task dominate every episode - docs/plans/26 Phase 1's "capped, so it
// can't starve a task to zero or let one pathological task dominate"
// requirement.
const plrMaxMultiplier = 2.0

// plrChainWeights returns a new TaskWeights map: every chain_* key in
// base is scaled up by how often it truncated during delta (the most
// recently completed round's own outcome counts - see
// taskOutcomeDelta/snapshotTaskOutcomeCounts), every other key is passed
// through unchanged. docs/plans/26 Phase 1's first, narrowest increment -
// oversample the one task family this run already has rich per-stage
// truncation diagnostics for (rsi_chain_truncation_stage_total), before
// extending the same idea to every task kind's plain success/failure
// rate.
//
// base itself is never mutated and must stay the operator's original,
// hand-tuned curriculum.json weights - the floor this adjusts around,
// recomputed from that same floor every round rather than compounding
// round over round, so a struggling task's weight tracks its *current*
// difficulty, not an ever-growing multiplier chain from past rounds it
// may have since gotten easier at (e.g. after a search-radius bump).
//
// The multiplier only ever increases a chain_* task's weight, never
// decreases it (1 + truncationRate, clamped to [1, plrMaxMultiplier]):
// that keeps the mechanism one-directional and easy to reason about,
// and - combined with recomputing from base every round rather than
// compounding - means it can never drive any task's weight toward zero
// on its own.
func plrChainWeights(base map[string]float64, delta map[string]map[string]int) map[string]float64 {
	out := make(map[string]float64, len(base))
	for kind, weight := range base {
		out[kind] = weight
		if !strings.HasPrefix(kind, "chain_") {
			continue
		}
		outcomes := delta[kind]
		total := outcomes["success"] + outcomes["failure"] + outcomes["truncated"]
		if total < plrMinSamples {
			continue
		}
		truncationRate := float64(outcomes["truncated"]) / float64(total)
		multiplier := 1 + truncationRate
		if multiplier > plrMaxMultiplier {
			multiplier = plrMaxMultiplier
		}
		out[kind] = weight * multiplier
	}
	return out
}

// taskOutcomeDelta returns, for every task present in after, after's
// counts minus before's - the outcome mix from whatever happened between
// the two snapshots (one round, in every current caller), isolated from
// the lifetime totals both snapshots are themselves drawn from. A
// negative difference (only possible across a restart, if the lifetime
// total seeded back in was for some reason lower than what this process
// already had in memory) is clamped to 0 rather than subtracted, since a
// shrinking total only ever means "the counters were reset/reseeded,"
// never "episodes were un-run."
func taskOutcomeDelta(before, after map[string]map[string]int) map[string]map[string]int {
	out := make(map[string]map[string]int, len(after))
	for task, afterOutcomes := range after {
		beforeOutcomes := before[task]
		inner := make(map[string]int, len(afterOutcomes))
		for outcome, n := range afterOutcomes {
			d := n - beforeOutcomes[outcome]
			if d < 0 {
				d = 0
			}
			inner[outcome] = d
		}
		out[task] = inner
	}
	return out
}

// copyTaskWeights returns an independent copy of weights, so a caller can
// hold onto the operator's original curriculum.json values (base, for
// plrChainWeights) even after curriculumPool.TaskWeights is later
// overwritten with an adjusted map.
func copyTaskWeights(weights map[string]float64) map[string]float64 {
	out := make(map[string]float64, len(weights))
	for k, v := range weights {
		out[k] = v
	}
	return out
}
