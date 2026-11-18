package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestPlrChainWeightsLeavesNonChainTasksUntouched(t *testing.T) {
	base := map[string]float64{"goto": 1, "mine_buried": 8, "chain_mine": 2}
	delta := map[string]map[string]int{
		"mine_buried": {"success": 0, "failure": 0, "truncated": 100},
	}
	out := plrChainWeights(base, delta)
	assert.Equal(t, 1.0, out["goto"])
	assert.Equal(t, 8.0, out["mine_buried"], "mine_buried is not a chain_* task, so its truncation rate must never move its weight")
	assert.Equal(t, 2.0, out["chain_mine"], "no delta recorded for chain_mine, so it must stay at its base weight")
}

func TestPlrChainWeightsIgnoresASmallSample(t *testing.T) {
	base := map[string]float64{"chain_mine": 2}
	delta := map[string]map[string]int{
		"chain_mine": {"success": 0, "failure": 0, "truncated": plrMinSamples - 1},
	}
	out := plrChainWeights(base, delta)
	assert.Equal(t, 2.0, out["chain_mine"], "a sample below plrMinSamples must not move the weight at all")
}

func TestPlrChainWeightsScalesUpByTruncationRate(t *testing.T) {
	base := map[string]float64{"chain_mine": 2}
	delta := map[string]map[string]int{
		// 50% truncation rate, well above plrMinSamples.
		"chain_mine": {"success": 10, "failure": 10, "truncated": 20},
	}
	out := plrChainWeights(base, delta)
	assert.InDelta(t, 3.0, out["chain_mine"], 1e-9, "weight 2 * (1 + 0.5 truncation rate) = 3")
}

func TestPlrChainWeightsClampsAtMaxMultiplier(t *testing.T) {
	base := map[string]float64{"chain_mine": 2}
	delta := map[string]map[string]int{
		// 100% truncation rate - would be 1+1=2x uncapped, which happens
		// to equal plrMaxMultiplier here, so use a rate that would
		// overshoot a lower cap to prove the clamp, not just coincide
		// with it.
		"chain_mine": {"success": 0, "failure": 0, "truncated": plrMinSamples},
	}
	out := plrChainWeights(base, delta)
	assert.LessOrEqual(t, out["chain_mine"], base["chain_mine"]*plrMaxMultiplier+1e-9)
}

func TestPlrChainWeightsNeverDecreasesAWeight(t *testing.T) {
	base := map[string]float64{"chain_mine": 2}
	// No truncation at all - the best possible outcome for this task.
	delta := map[string]map[string]int{
		"chain_mine": {"success": 20, "failure": 0, "truncated": 0},
	}
	out := plrChainWeights(base, delta)
	assert.GreaterOrEqual(t, out["chain_mine"], base["chain_mine"], "a 0%% truncation rate must never push the weight below its base")
}

func TestPlrChainWeightsRecomputesFromBaseNotFromThePreviousAdjustment(t *testing.T) {
	base := map[string]float64{"chain_mine": 2}
	badDelta := map[string]map[string]int{"chain_mine": {"truncated": plrMinSamples}}
	adjusted := plrChainWeights(base, badDelta)
	assert.Greater(t, adjusted["chain_mine"], base["chain_mine"])

	// A later round where chain_mine stops truncating must return to
	// exactly base, not compound on top of the previous round's already-
	// adjusted weight - the caller always passes the original base map,
	// never plrChainWeights' own previous output.
	goodDelta := map[string]map[string]int{"chain_mine": {"success": plrMinSamples}}
	recovered := plrChainWeights(base, goodDelta)
	assert.Equal(t, base["chain_mine"], recovered["chain_mine"])
}

func TestTaskOutcomeDeltaSubtractsTheEarlierSnapshot(t *testing.T) {
	before := map[string]map[string]int{"chain_mine": {"success": 5, "truncated": 2}}
	after := map[string]map[string]int{"chain_mine": {"success": 8, "truncated": 9}}
	delta := taskOutcomeDelta(before, after)
	assert.Equal(t, 3, delta["chain_mine"]["success"])
	assert.Equal(t, 7, delta["chain_mine"]["truncated"])
}

func TestTaskOutcomeDeltaClampsANegativeDifferenceToZero(t *testing.T) {
	// Simulates a restart reseeding a lower lifetime total than this
	// process already had in memory - must never be read as "episodes
	// were un-run."
	before := map[string]map[string]int{"chain_mine": {"success": 50}}
	after := map[string]map[string]int{"chain_mine": {"success": 3}}
	delta := taskOutcomeDelta(before, after)
	assert.Equal(t, 0, delta["chain_mine"]["success"])
}

func TestTaskOutcomeDeltaHandlesATaskMissingFromTheEarlierSnapshot(t *testing.T) {
	before := map[string]map[string]int{}
	after := map[string]map[string]int{"chain_mine": {"success": 4}}
	delta := taskOutcomeDelta(before, after)
	assert.Equal(t, 4, delta["chain_mine"]["success"])
}

func TestCopyTaskWeightsIsIndependentOfItsSource(t *testing.T) {
	src := map[string]float64{"chain_mine": 2}
	cp := copyTaskWeights(src)
	cp["chain_mine"] = 99
	assert.Equal(t, 2.0, src["chain_mine"], "mutating the copy must never affect the source map")
}
