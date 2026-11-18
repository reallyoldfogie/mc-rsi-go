package main

// docs/plans/26 Phase 2: bounded, automatic tuning of curriculum
// parameters that have historically needed a human reading
// rsi_chain_truncation_stage_total and hand-editing curriculum.json
// (chain_search_radius 8 -> 12, 2026-11-17, was exactly this: 78% of
// that round's chain_mine truncations were stuck at the goal_crafted
// stage, meaning the post-craft ore search was running out of search
// radius, not time, the same way mine_buried_search_radius had already
// been deliberately tuned). This automates that one specific judgment
// call, narrowly - it is not the fuller POET/PAIRED environment-
// population idea the plan also discusses, which stays unbuilt for now.

const (
	// chainSearchRadiusStep is how much chainSearchRadius grows in one
	// adjustment.
	chainSearchRadiusStep = 2
	// chainSearchRadiusMax bounds how far automatic growth can go.
	// Unlike Phase 1's task weights (recomputed from the operator's
	// floor every round), this ratchets - each bump is permanent, never
	// reset - so a hard ceiling matters more here: an unbounded search
	// radius would make every chain_* episode's ore search arbitrarily
	// expensive.
	chainSearchRadiusMax = 20
	// chainSearchRadiusMinTruncations is the minimum number of truncated
	// chain_mine episodes a round needs before trusting the
	// goal_crafted share enough to act on it - only truncated episodes
	// carry a stage at all (success/failure ones never reach
	// ChainProgress), so this is a count of truncations, not of total
	// episodes.
	chainSearchRadiusMinTruncations = 5
	// chainSearchRadiusGoalCraftedShareThreshold is how dominant the
	// goal_crafted stage must be among a round's truncations before
	// that's judged a search-radius problem specifically, rather than
	// truncations spread across earlier stages (a different kind of
	// problem a wider search radius wouldn't fix).
	chainSearchRadiusGoalCraftedShareThreshold = 0.5
)

// adjustChainSearchRadius returns current, or current+chainSearchRadiusStep
// (capped at chainSearchRadiusMax), based on stageDelta - one chain_*
// task's truncation-stage counts from the most recently completed round
// only, not a lifetime total (see taskOutcomeDelta, reused for this same
// isolate-one-round purpose at this function's only call site) - if
// those truncations are dominated by the goal_crafted stage.
//
// Never decreases current: a radius that's already wide enough for a
// hard round stays wide enough for an easier one, and this run's own
// history (mine_buried_search_radius was tuned once by hand and left
// alone ever since) is the evidence a value like this doesn't need to
// shrink back down on its own once raised.
func adjustChainSearchRadius(current int, stageDelta map[string]int) int {
	if current >= chainSearchRadiusMax {
		return current
	}
	total := 0
	for _, n := range stageDelta {
		total += n
	}
	if total < chainSearchRadiusMinTruncations {
		return current
	}
	share := float64(stageDelta["goal_crafted"]) / float64(total)
	if share < chainSearchRadiusGoalCraftedShareThreshold {
		return current
	}
	next := current + chainSearchRadiusStep
	if next > chainSearchRadiusMax {
		next = chainSearchRadiusMax
	}
	return next
}
