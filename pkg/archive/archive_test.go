package archive

import (
	"math/rand/v2"
	"testing"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
)

// plainTestParams builds a ppo.ActorCriticParams for tests exercising
// the plain (non-recurrent) archive path - Policy and Value share the
// same underlying *actorcritic.Params here, which is fine since these
// tests only exercise Save/Load/List's own mechanics.
func plainTestParams(rng *rand.Rand, observationSize, hiddenSize, actionSpace, numHiddenLayers int) *ppo.ActorCriticParams {
	p := actorcritic.NewParams(rng, observationSize, hiddenSize, actionSpace, numHiddenLayers)
	return &ppo.ActorCriticParams{Policy: p, Value: p}
}

func TestDescriptorIsStableRegardlessOfMapIterationOrder(t *testing.T) {
	a := Descriptor(map[string]float64{"gather": 0.9, "other": 0.1}, 2)
	b := Descriptor(map[string]float64{"other": 0.1, "gather": 0.9}, 2)
	assert.Equal(t, a, b)
}

func TestDescriptorBinsDistinctValuesIntoDistinctCells(t *testing.T) {
	high := Descriptor(map[string]float64{"gather": 0.9}, 2)
	low := Descriptor(map[string]float64{"gather": 0.1}, 2)
	assert.NotEqual(t, high, low)
}

func TestDescriptorClampsOutOfRangeValues(t *testing.T) {
	assert.Equal(t, Descriptor(map[string]float64{"gather": 1.0}, 2), Descriptor(map[string]float64{"gather": 5.0}, 2))
	assert.Equal(t, Descriptor(map[string]float64{"gather": 0.0}, 2), Descriptor(map[string]float64{"gather": -5.0}, 2))
}

func TestDescriptorNeverPutsTheTopValueInAnOutOfRangeBucket(t *testing.T) {
	// v=1.0 with bins=2 would compute bucket=2 without the "bucket>=bins"
	// clamp - this guards that edge directly.
	id := Descriptor(map[string]float64{"gather": 1.0}, 2)
	assert.Equal(t, "gather=1", id)
}

func TestArchiveSaveLoadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 8, 3, 2)
	cell := Cell{
		ID:            "gather=1,other=0",
		Generation:    5,
		CreatedAt:     time.Now(),
		EnvironmentID: "mc:test-v1",
		Metadata:      checkpoint.Metadata{Epoch: 10, BestReturn: 42.5, TotalUpdates: 100},
	}
	require.NoError(t, Save(dir, params, cell, lineage.PlainCodec))

	loaded, loadedCell, ok, err := Load(dir, cell.ID, cell.EnvironmentID, lineage.PlainCodec)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, cell.Metadata, loadedCell.Metadata)
	assert.Equal(t, params.Policy.InputSize(), loaded.Policy.InputSize())
	assert.Equal(t, params.Policy.OutputSize(), loaded.Policy.OutputSize())
}

func TestArchiveLoadReportsNotOkForAMissingCell(t *testing.T) {
	dir := t.TempDir()
	_, _, ok, err := Load(dir, "never-saved", "mc:test-v1", lineage.PlainCodec)
	require.NoError(t, err)
	assert.False(t, ok)
}

func TestArchiveLoadRecordAlsoReportsNotOkForAMissingCell(t *testing.T) {
	dir := t.TempDir()
	_, ok, err := LoadRecord(dir, "never-saved")
	require.NoError(t, err)
	assert.False(t, ok)
}

func TestArchiveSaveOverwritesAnExistingCell(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 8, 3, 2)
	cell := Cell{ID: "gather=1", EnvironmentID: "mc:test-v1", Metadata: checkpoint.Metadata{BestReturn: 1}}
	require.NoError(t, Save(dir, params, cell, lineage.PlainCodec))

	cell.Metadata.BestReturn = 99
	require.NoError(t, Save(dir, params, cell, lineage.PlainCodec))

	_, loadedCell, ok, err := Load(dir, cell.ID, cell.EnvironmentID, lineage.PlainCodec)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, float32(99), loadedCell.Metadata.BestReturn)
}

func TestListReturnsNilForAnArchiveThatHasNeverBeenWrittenTo(t *testing.T) {
	cells, err := List(t.TempDir())
	require.NoError(t, err)
	assert.Nil(t, cells)
}

func TestListReturnsEveryCellAndOnlyCells(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 8, 3, 2)
	require.NoError(t, Save(dir, params, Cell{ID: "gather=0,other=0", EnvironmentID: "mc:test-v1"}, lineage.PlainCodec))
	require.NoError(t, Save(dir, params, Cell{ID: "gather=1,other=0", EnvironmentID: "mc:test-v1"}, lineage.PlainCodec))

	cells, err := List(dir)
	require.NoError(t, err)
	ids := make([]string, len(cells))
	for i, c := range cells {
		ids[i] = c.ID
	}
	assert.ElementsMatch(t, []string{"gather=0,other=0", "gather=1,other=0"}, ids)
}

func TestArchiveSaveRejectsAnEmptyCellID(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 8, 3, 2)
	err := Save(dir, params, Cell{EnvironmentID: "mc:test-v1"}, lineage.PlainCodec)
	assert.Error(t, err)
}
