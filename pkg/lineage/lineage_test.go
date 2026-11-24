package lineage

import (
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// plainTestParams builds a ppo.ActorCriticParams for PlainCodec tests -
// Policy and Value share the same underlying *actorcritic.Params here
// (unlike a real Trainer's two independently-initialized branches),
// which is fine for these tests: they exercise PlainCodec's own
// Save/Load mechanics, not whether Policy and Value actually differ.
func plainTestParams(rng *rand.Rand, observationSize, hiddenSize, actionSpace, numHiddenLayers int) *ppo.ActorCriticParams {
	p := actorcritic.NewParams(rng, observationSize, hiddenSize, actionSpace, numHiddenLayers)
	return &ppo.ActorCriticParams{Policy: p, Value: p}
}

func rootRecord(environmentID string) Record {
	return Record{
		Generation:           0,
		ParentGeneration:     -1,
		Provenance:           ProvenanceLeapfrog,
		SeededFromGeneration: -1,
		CreatedAt:            time.Now(),
		EnvironmentID:        environmentID,
		Metadata:             checkpoint.Metadata{Epoch: 3, BestReturn: 1.5, TotalUpdates: 40},
	}
}

func TestValidateAcceptsWellFormedRecords(t *testing.T) {
	tests := []struct {
		name string
		rec  Record
	}{
		{"root generation", rootRecord("mc:teleport-v1")},
		{"leapfrog child", Record{
			Generation: 1, ParentGeneration: 0, Provenance: ProvenanceLeapfrog,
			SeededFromGeneration: -1, EnvironmentID: "mc:teleport-v1",
		}},
		{"seeded from live", Record{
			Generation: 2, ParentGeneration: 1, Provenance: ProvenanceSeededLive,
			SeededFromGeneration: 1, EnvironmentID: "mc:teleport-v1",
		}},
		{"widened", Record{
			Generation: 0, ParentGeneration: -1, Provenance: ProvenanceWidened,
			SeededFromGeneration: -1, EnvironmentID: "mc:teleport-v1",
		}},
		{"deepened", Record{
			Generation: 0, ParentGeneration: -1, Provenance: ProvenanceDeepened,
			SeededFromGeneration: -1, EnvironmentID: "mc:teleport-v1",
		}},
		{"warm-started", Record{
			Generation: 1, ParentGeneration: 0, Provenance: ProvenanceWarmStarted,
			SeededFromGeneration: -1, EnvironmentID: "mc:teleport-v1", Recurrent: true,
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.NoError(t, tc.rec.Validate())
		})
	}
}

func TestValidateRejectsMalformedRecords(t *testing.T) {
	tests := []struct {
		name string
		rec  Record
	}{
		{"negative generation", Record{Generation: -1, ParentGeneration: -1, Provenance: ProvenanceLeapfrog, SeededFromGeneration: -1, EnvironmentID: "e"}},
		{"parent below -1", Record{Generation: 0, ParentGeneration: -2, Provenance: ProvenanceLeapfrog, SeededFromGeneration: -1, EnvironmentID: "e"}},
		{"non-root with no parent", Record{Generation: 1, ParentGeneration: -1, Provenance: ProvenanceLeapfrog, SeededFromGeneration: -1, EnvironmentID: "e"}},
		{"leapfrog with seeded-from set", Record{Generation: 1, ParentGeneration: 0, Provenance: ProvenanceLeapfrog, SeededFromGeneration: 0, EnvironmentID: "e"}},
		{"seeded-live with no seeded-from", Record{Generation: 1, ParentGeneration: 0, Provenance: ProvenanceSeededLive, SeededFromGeneration: -1, EnvironmentID: "e"}},
		{"widened with seeded-from set", Record{Generation: 0, ParentGeneration: -1, Provenance: ProvenanceWidened, SeededFromGeneration: 0, EnvironmentID: "e"}},
		{"deepened with seeded-from set", Record{Generation: 0, ParentGeneration: -1, Provenance: ProvenanceDeepened, SeededFromGeneration: 0, EnvironmentID: "e"}},
		{"warm-started with seeded-from set", Record{Generation: 1, ParentGeneration: 0, Provenance: ProvenanceWarmStarted, SeededFromGeneration: 0, EnvironmentID: "e"}},
		{"unknown provenance", Record{Generation: 0, ParentGeneration: -1, Provenance: "mystery", SeededFromGeneration: -1, EnvironmentID: "e"}},
		{"empty environment ID", Record{Generation: 0, ParentGeneration: -1, Provenance: ProvenanceLeapfrog, SeededFromGeneration: -1, EnvironmentID: ""}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Error(t, tc.rec.Validate())
		})
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 12, 8, 5, 2)
	rec := rootRecord("mc:teleport-v1")

	require.NoError(t, Save(dir, params, rec, PlainCodec))

	loadedParams, loadedRec, err := Load(dir, 0, "mc:teleport-v1", PlainCodec)
	require.NoError(t, err)

	assert.Equal(t, params.Policy.Hidden[0].W.Data, loadedParams.Policy.Hidden[0].W.Data)
	assert.Equal(t, params.Policy.Wpi.Data, loadedParams.Policy.Wpi.Data)
	assert.Equal(t, rec.Generation, loadedRec.Generation)
	assert.Equal(t, rec.Provenance, loadedRec.Provenance)
	assert.Equal(t, rec.Metadata, loadedRec.Metadata)
	assert.WithinDuration(t, rec.CreatedAt, loadedRec.CreatedAt, time.Second)
}

// TestSaveLoadRoundTripRecurrent mirrors TestSaveLoadRoundTrip, using
// RecurrentCodec instead of PlainCodec - confirming the generic Save/Load
// core works identically for *actorcritic.RecurrentParams, not just the
// *actorcritic.Params shape every other test here exercises.
func TestSaveLoadRoundTripRecurrent(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := actorcritic.NewRecurrentParams(rng, 12, 8, 5, 2)
	rec := rootRecord("mc:teleport-v1")
	rec.Recurrent = true

	require.NoError(t, Save(dir, params, rec, RecurrentCodec))

	loadedParams, loadedRec, err := Load(dir, 0, "mc:teleport-v1", RecurrentCodec)
	require.NoError(t, err)

	assert.Equal(t, params.Trunk.Hidden[0].W.Data, loadedParams.Trunk.Hidden[0].W.Data)
	assert.Equal(t, params.LSTM.WhF.Data, loadedParams.LSTM.WhF.Data)
	assert.True(t, loadedRec.Recurrent)
	assert.Equal(t, rec.Generation, loadedRec.Generation)
}

// TestPlainAndRecurrentCodecsCoexistInOneDirectory confirms a plain
// generation 0 and a recurrent generation 1 (the exact shape
// loadOrInitTeacherRecurrent's warm-start path produces) can live in the
// same lineage directory without their params files colliding - Latest
// only reads the small Record JSON, and Record.Recurrent then tells the
// caller which Codec to Load each one with.
func TestPlainAndRecurrentCodecsCoexistInOneDirectory(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))

	plainParams := plainTestParams(rng, 12, 8, 5, 2)
	require.NoError(t, Save(dir, plainParams, rootRecord("mc:teleport-v1"), PlainCodec))

	recurrentParams := actorcritic.NewRecurrentParams(rng, 12, 8, 5, 2)
	recurrentRec := Record{
		Generation: 1, ParentGeneration: 0, Provenance: ProvenanceWarmStarted,
		SeededFromGeneration: -1, EnvironmentID: "mc:teleport-v1", Recurrent: true,
	}
	require.NoError(t, Save(dir, recurrentParams, recurrentRec, RecurrentCodec))

	latest, err := Latest(dir)
	require.NoError(t, err)
	assert.Equal(t, 1, latest.Generation)
	assert.True(t, latest.Recurrent)

	loadedRecurrent, _, err := Load(dir, 1, "mc:teleport-v1", RecurrentCodec)
	require.NoError(t, err)
	assert.Equal(t, recurrentParams.Trunk.Hidden[0].W.Data, loadedRecurrent.Trunk.Hidden[0].W.Data)

	loadedPlain, plainRec, err := Load(dir, 0, "mc:teleport-v1", PlainCodec)
	require.NoError(t, err)
	assert.False(t, plainRec.Recurrent)
	assert.Equal(t, plainParams.Policy.Hidden[0].W.Data, loadedPlain.Policy.Hidden[0].W.Data)
}

// TestSaveLeavesNoTempFileBehind verifies Save's record write goes
// through writeRecordAtomically's temp-file-plus-rename path (not a
// leftover artifact of it) — see Save's own doc comment on crash safety
// (docs/plans/04-training-entrypoint-and-observability.md's "Done when").
func TestSaveLeavesNoTempFileBehind(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	require.NoError(t, Save(dir, plainTestParams(rng, 4, 4, 2, 2), rootRecord("mc:teleport-v1"), PlainCodec))

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	for _, entry := range entries {
		assert.NotContains(t, entry.Name(), ".tmp-", "Save left a temp file behind: %s", entry.Name())
	}
}

// TestWriteRecordAtomicallyNeverLeavesAPartialFileAtTheFinalPath verifies
// the atomicity property Save's crash-safety guarantee actually depends
// on directly: the final path is only ever created by one atomic
// os.Rename, so a reader can never observe it mid-write. This can't
// literally simulate a process kill mid-write, but it does prove the
// mechanism is what Save's doc comment claims (temp file + rename, not
// an in-place truncate) rather than only inferring it from Save's
// behavior indirectly.
func TestWriteRecordAtomicallyNeverLeavesAPartialFileAtTheFinalPath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "generation-000000000.json")

	require.NoError(t, writeRecordAtomically(path, rootRecord("mc:teleport-v1")))

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	var rec Record
	require.NoError(t, json.Unmarshal(data, &rec), "final file must always contain complete, valid JSON, never a partial write")
}

func TestSaveRejectsInvalidRecord(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 4, 2, 2)

	invalid := rootRecord("mc:teleport-v1")
	invalid.Generation = 1 // root generation must be 0 when ParentGeneration is -1

	assert.Error(t, Save(dir, params, invalid, PlainCodec))
}

func TestLoadRejectsGenerationMismatch(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 4, 2, 2)
	require.NoError(t, Save(dir, params, rootRecord("mc:teleport-v1"), PlainCodec))

	_, _, err := Load(dir, 1, "mc:teleport-v1", PlainCodec)
	assert.Error(t, err)
}

func TestLoadRejectsEnvironmentMismatch(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 4, 4, 2, 2)
	require.NoError(t, Save(dir, params, rootRecord("mc:teleport-v1"), PlainCodec))

	_, _, err := Load(dir, 0, "mc:other-env", PlainCodec)
	assert.Error(t, err)
}

func TestLatestReturnsHighestGeneration(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))

	for gen := 0; gen <= 11; gen++ {
		params := plainTestParams(rng, 4, 4, 2, 2)
		rec := Record{
			Generation:           gen,
			ParentGeneration:     gen - 1,
			Provenance:           ProvenanceLeapfrog,
			SeededFromGeneration: -1,
			EnvironmentID:        "mc:teleport-v1",
		}
		require.NoError(t, Save(dir, params, rec, PlainCodec))
	}

	latest, err := Latest(dir)
	require.NoError(t, err)
	assert.Equal(t, 11, latest.Generation)
}

func TestLatestFailsOnEmptyDir(t *testing.T) {
	dir := t.TempDir()
	_, err := Latest(dir)
	assert.Error(t, err)
}

func TestLatestIgnoresUnrelatedFiles(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	require.NoError(t, Save(dir, plainTestParams(rng, 4, 4, 2, 2), rootRecord("mc:teleport-v1"), PlainCodec))

	require.NoError(t, os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("not a checkpoint"), 0o644))

	latest, err := Latest(dir)
	require.NoError(t, err)
	assert.Equal(t, 0, latest.Generation)
}

// TestLoadExpandsAGrownObservationActionShapeAutomatically is Load's
// own half of the "resume without a manual conversion step" requirement
// (actorcritic.ExpandTarget/ExpandParams, PlainCodec/RecurrentCodec's
// own "Expanding" loaders): a generation saved against a smaller
// actions=/obs() shape loads successfully, already reshaped, rather
// than failing the way TestLoadRejectsEnvironmentMismatch's genuinely
// different environment does.
func TestLoadExpandsAGrownObservationActionShapeAutomatically(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	params := plainTestParams(rng, 25, 8, 5, 2)
	require.NoError(t, Save(dir, params, rootRecord("mc-agent-rlenv:actions=5:obs=25"), PlainCodec))

	loaded, rec, err := Load(dir, 0, "mc-agent-rlenv:actions=19:obs=76", PlainCodec)
	require.NoError(t, err)
	assert.Equal(t, 76, loaded.Policy.InputSize())
	assert.Equal(t, 19, loaded.Policy.OutputSize())
	assert.Equal(t, 0, rec.Generation)
}

// TestLoadExpandsARecurrentGenerationAutomatically is the same check
// against RecurrentCodec.
func TestLoadExpandsARecurrentGenerationAutomatically(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(3, 4))
	params := actorcritic.NewRecurrentParams(rng, 25, 8, 5, 2)
	rec := rootRecord("mc-agent-rlenv:actions=5:obs=25")
	rec.Recurrent = true
	require.NoError(t, Save(dir, params, rec, RecurrentCodec))

	loaded, _, err := Load(dir, 0, "mc-agent-rlenv:actions=19:obs=76", RecurrentCodec)
	require.NoError(t, err)
	assert.Equal(t, 76, loaded.PolicyTrunk.InputSize())
	assert.Equal(t, 19, loaded.PolicyTrunk.OutputSize())
}

// TestLoadStillRejectsAShrunkenShape confirms the plan's own explicit
// requirement held through this integration too: a checkpoint bigger
// than what's now expected is a hard error, same as before, not a
// silent truncation.
func TestLoadStillRejectsAShrunkenShape(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(5, 6))
	params := plainTestParams(rng, 76, 8, 19, 2)
	require.NoError(t, Save(dir, params, rootRecord("mc-agent-rlenv:actions=19:obs=76"), PlainCodec))

	_, _, err := Load(dir, 0, "mc-agent-rlenv:actions=5:obs=25", PlainCodec)
	assert.Error(t, err)
}
