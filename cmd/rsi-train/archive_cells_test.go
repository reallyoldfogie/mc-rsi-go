package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestFamilySuccessRateSeparatesGatherFromOtherTasks(t *testing.T) {
	outcomes := map[string]map[string]int{
		"chain_mine":  {"success": 8, "failure": 2},
		"mine_buried": {"success": 6, "failure": 4},
		"goto":        {"success": 20, "failure": 0},
	}
	assert.InDelta(t, 0.7, familySuccessRate(outcomes, true), 1e-9, "gather = (8+6)/(10+10)")
	assert.InDelta(t, 1.0, familySuccessRate(outcomes, false), 1e-9, "other = 20/20 (goto only)")
}

func TestFamilySuccessRateIsZeroForAnEmptyFamily(t *testing.T) {
	outcomes := map[string]map[string]int{"goto": {"success": 20}}
	assert.Equal(t, 0.0, familySuccessRate(outcomes, true), "no gather episodes recorded yet must read as 0, not NaN or a panic")
}

func TestFamilySuccessRateCountsTruncatedAsAnAttemptNotASuccess(t *testing.T) {
	outcomes := map[string]map[string]int{"chain_mine": {"success": 0, "failure": 0, "truncated": 10}}
	assert.Equal(t, 0.0, familySuccessRate(outcomes, true))
}

func TestArchiveCellIDIsStableAndDiscriminatesGatherCompetence(t *testing.T) {
	strongGather := map[string]map[string]int{
		"chain_mine": {"success": 19, "failure": 1},
		"goto":       {"success": 10, "failure": 10},
	}
	weakGather := map[string]map[string]int{
		"chain_mine": {"success": 1, "failure": 19},
		"goto":       {"success": 10, "failure": 10},
	}
	idA := archiveCellID(strongGather)
	idB := archiveCellID(strongGather)
	assert.Equal(t, idA, idB, "the same outcome data must always produce the same cell ID")
	assert.NotEqual(t, idA, archiveCellID(weakGather), "a very different gather success rate must land in a different cell")
}
