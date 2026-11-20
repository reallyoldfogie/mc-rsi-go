package main

import (
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/archive"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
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

func TestArchiveStudentIfBetterSavesAnEmptyCellUnconditionally(t *testing.T) {
	dir := t.TempDir()
	params := actorcritic.NewParams(rand.New(rand.NewPCG(1, 2)), 4, 8, 3, 2)
	outcomes := map[string]map[string]int{"goto": {"success": 10}}

	archiveStudentIfBetter(dir, params, outcomes, "mc:test-v1", 5, 10, lineage.PlainCodec)

	id := archiveCellID(outcomes)
	cell, ok, err := archive.LoadRecord(dir, id)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, float32(10), cell.Metadata.BestReturn)
}

func TestArchiveStudentIfBetterOverwritesOnlyWhenStrictlyBetter(t *testing.T) {
	dir := t.TempDir()
	params := actorcritic.NewParams(rand.New(rand.NewPCG(1, 2)), 4, 8, 3, 2)
	outcomes := map[string]map[string]int{"goto": {"success": 10}}
	id := archiveCellID(outcomes)

	archiveStudentIfBetter(dir, params, outcomes, "mc:test-v1", 1, 50, lineage.PlainCodec)

	// A worse reward must not overwrite the existing, better cell.
	archiveStudentIfBetter(dir, params, outcomes, "mc:test-v1", 2, 10, lineage.PlainCodec)
	cell, ok, err := archive.LoadRecord(dir, id)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, float32(50), cell.Metadata.BestReturn, "a lower reward must never overwrite a higher-scoring cell")

	// A better reward must overwrite it.
	archiveStudentIfBetter(dir, params, outcomes, "mc:test-v1", 3, 99, lineage.PlainCodec)
	cell, ok, err = archive.LoadRecord(dir, id)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, float32(99), cell.Metadata.BestReturn)
}

// TestArchiveStudentIfBetterIgnoresNilParams guards the live
// 2026-11-19 crash: result.StudentParams is nil on a losing round
// (leapfrog.Round's own "only a winner's params are ever returned"
// convention), and every caller passes it straight through
// unconditionally - archiveStudentIfBetter must treat that as "no
// winner to consider archiving" and do nothing, not panic trying to
// save a nil *Params.
func TestArchiveStudentIfBetterIgnoresNilParams(t *testing.T) {
	dir := t.TempDir()
	outcomes := map[string]map[string]int{"goto": {"success": 10}}

	assert.NotPanics(t, func() {
		archiveStudentIfBetter[*actorcritic.Params](dir, nil, outcomes, "mc:test-v1", 5, 10, lineage.PlainCodec)
	})

	id := archiveCellID(outcomes)
	_, ok, err := archive.LoadRecord(dir, id)
	require.NoError(t, err)
	assert.False(t, ok, "a nil params must never be saved to the archive")
}
