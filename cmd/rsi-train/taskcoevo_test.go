package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAdjustChainSearchRadiusBumpsWhenGoalCraftedDominates(t *testing.T) {
	// 8 of 10 truncations stuck at goal_crafted - matches the real
	// 78% figure that triggered the 2026-11-17 manual bump.
	delta := map[string]int{"goal_crafted": 8, "table_placed": 2}
	got := adjustChainSearchRadius(12, delta)
	assert.Equal(t, 12+chainSearchRadiusStep, got)
}

func TestAdjustChainSearchRadiusIgnoresASmallSample(t *testing.T) {
	delta := map[string]int{"goal_crafted": chainSearchRadiusMinTruncations - 1}
	got := adjustChainSearchRadius(12, delta)
	assert.Equal(t, 12, got, "fewer truncations than the minimum sample must not move the radius")
}

func TestAdjustChainSearchRadiusIgnoresTruncationsSpreadAcrossEarlyStages(t *testing.T) {
	// Plenty of samples, but goal_crafted is a minority - the plan's own
	// distinction between a search-radius problem and some other kind.
	delta := map[string]int{"got_log": 5, "got_planks": 5, "table_placed": 5, "goal_crafted": 3}
	got := adjustChainSearchRadius(12, delta)
	assert.Equal(t, 12, got)
}

func TestAdjustChainSearchRadiusNeverExceedsTheCap(t *testing.T) {
	delta := map[string]int{"goal_crafted": 100}
	got := adjustChainSearchRadius(chainSearchRadiusMax-1, delta)
	assert.Equal(t, chainSearchRadiusMax, got)

	got = adjustChainSearchRadius(chainSearchRadiusMax, delta)
	assert.Equal(t, chainSearchRadiusMax, got, "already at the cap must stay at the cap, not error or overshoot")
}

func TestAdjustChainSearchRadiusNeverDecreases(t *testing.T) {
	// No truncations at all this round - the best possible signal - must
	// still never lower an already-raised radius.
	got := adjustChainSearchRadius(12, map[string]int{})
	assert.Equal(t, 12, got)
}
