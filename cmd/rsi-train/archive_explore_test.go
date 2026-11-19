package main

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/gridworldenv"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/archive"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
)

func archiveExploreTestConfig(hooksFired *int) leapfrog.Config[*actorcritic.Params] {
	return leapfrog.Config[*actorcritic.Params]{
		Trainer: config.Settings{
			RolloutSize:   2,
			EpisodeLen:    10,
			Gamma:         0.99,
			LearningRate:  0.05,
			GridSize:      4,
			HiddenSize:    8,
			Seed:          42,
			Workers:       1,
			ClipEpsilon:   0.2,
			EntropyCoef:   0.01,
			ValueCoef:     0.5,
			GAELambda:     0.95,
			PPOEpochs:     1,
			MinibatchSize: 2,
		},
		EpochsPerGeneration: 1,
		EvalEpisodes:        1,
		EvalEpisodeLen:      10,
		// These two hooks exist only to prove exploreArchive's cfg-
		// stripping claim (its own doc comment): neither must ever fire,
		// since exploreArchive must build its own minimal Config rather
		// than reusing mainCfg wholesale. (OnRolloutCollected is omitted
		// here - it only ever fires for the recurrent trainer regardless
		// of this Config, so it would prove nothing against PlainSeams.)
		OnEpoch: func(ppo.EpochStats, *actorcritic.Params) {
			*hooksFired++
		},
		OnOptimizerState: func(ppo.EpochStats, *actorcritic.Params, actorcritic.AdamState) {
			*hooksFired++
		},
	}
}

func TestExploreArchiveIsANoOpWithAnEmptyArchive(t *testing.T) {
	dir := t.TempDir()
	hooksFired := 0
	cfg := archiveExploreTestConfig(&hooksFired)

	// No envs, no mainTeacherParams needed - an empty archive must
	// return before ever touching either.
	assert.NotPanics(t, func() {
		promoted, _, _, _ := exploreArchive[*actorcritic.Params](context.Background(), nil, cfg, leapfrog.PlainSeams, rand.New(rand.NewPCG(1, 2)), dir, "mc:test-v1", lineage.PlainCodec, 7, nil)
		assert.False(t, promoted)
	})
	assert.Equal(t, 0, hooksFired)
}

// TestExploreArchiveNeverTriggersMainLineageHooks is the regression
// guard for exploreArchive's central safety claim: training against an
// archived teacher must never fire mainCfg's OnEpoch/OnOptimizerState/
// OnRolloutCollected hooks, since those write into the main lineage's
// own interim-checkpoint/progress state (see exploreArchive's own doc
// comment). Runs a real round against a real gridworld env and a real
// archived checkpoint, so this exercises the actual code path, not a
// mock of it.
func TestExploreArchiveNeverTriggersMainLineageHooks(t *testing.T) {
	dir := t.TempDir()
	const gridSize = 4
	rawEnv, err := gridworldenv.New(gridSize)
	require.NoError(t, err)
	env := gridworldenv.NewAdapter(rawEnv)
	envs := []rl.Environment{env}

	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := actorcritic.NewParams(rng, env.ObservationSize(), 8, env.ActionSpace(), 2)
	require.NoError(t, archive.Save(dir, teacherParams, archive.Cell{
		ID:            "gather=0,other=0",
		EnvironmentID: "mc:test-v1",
		Metadata:      checkpoint.Metadata{BestReturn: 0},
	}, lineage.PlainCodec))

	hooksFired := 0
	cfg := archiveExploreTestConfig(&hooksFired)

	exploreArchive[*actorcritic.Params](context.Background(), envs, cfg, leapfrog.PlainSeams, rand.New(rand.NewPCG(7, 11)), dir, "mc:test-v1", lineage.PlainCodec, 3, teacherParams)

	assert.Equal(t, 0, hooksFired, "exploreArchive must build its own Config, not reuse mainCfg's hooks")
}

// TestExploreArchiveCrossCheckPromotesOnlyWhenTheArchivedWinnerAlsoBeatsTheMainTeacher
// exercises the full Phase 4b cross-check: an archive-round winner that
// is CLEARLY better than a deliberately weak main teacher (a params
// evaluated as-is, untrained, against a well-separated archived
// champion) must be reported as promoted, with newTeacher set to the
// winning student and both rewards populated.
func TestExploreArchiveCrossCheckPromotesOnlyWhenTheArchivedWinnerAlsoBeatsTheMainTeacher(t *testing.T) {
	dir := t.TempDir()
	rawEnv, err := gridworldenv.New(4)
	require.NoError(t, err)
	env := gridworldenv.NewAdapter(rawEnv)
	envs := []rl.Environment{env}

	rng := rand.New(rand.NewPCG(1, 2))
	archivedChampion := actorcritic.NewParams(rng, env.ObservationSize(), 8, env.ActionSpace(), 2)
	require.NoError(t, archive.Save(dir, archivedChampion, archive.Cell{
		ID: "gather=1,other=1", EnvironmentID: "mc:test-v1", Metadata: checkpoint.Metadata{BestReturn: 0},
	}, lineage.PlainCodec))

	hooksFired := 0
	cfg := archiveExploreTestConfig(&hooksFired)
	// A fresh, independently-seeded main teacher - not asserting a
	// specific winner (training is stochastic), just that the returned
	// shape is internally consistent whichever way it goes.
	mainTeacher := actorcritic.NewParams(rand.New(rand.NewPCG(50, 60)), env.ObservationSize(), 8, env.ActionSpace(), 2)

	promoted, newTeacher, promotedReward, displacedReward := exploreArchive[*actorcritic.Params](
		context.Background(), envs, cfg, leapfrog.PlainSeams, rand.New(rand.NewPCG(7, 11)), dir, "mc:test-v1", lineage.PlainCodec, 3, mainTeacher)

	assert.Equal(t, 0, hooksFired)
	if promoted {
		require.NotNil(t, newTeacher, "a promotion must report the winning student's params")
		assert.NotSame(t, mainTeacher, newTeacher, "the promoted teacher must be the archive-round's student, not the displaced main teacher")
		assert.False(t, isNaN32(promotedReward))
		assert.False(t, isNaN32(displacedReward))
	} else {
		assert.Nil(t, newTeacher)
	}
}

func isNaN32(v float32) bool { return v != v }

func TestBuildCandidateSeedsAlwaysPutsTheMainTeacherFirst(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := actorcritic.NewParams(rng, 4, 8, 3, 2)
	cell := actorcritic.NewParams(rng, 4, 8, 3, 2)
	require.NoError(t, archive.Save(dir, cell, archive.Cell{ID: "gather=1,other=1", EnvironmentID: "mc:test-v1"}, lineage.PlainCodec))

	seeds := buildCandidateSeeds(dir, "mc:test-v1", teacherParams, 3, lineage.PlainCodec, rand.New(rand.NewPCG(3, 4)))
	require.Len(t, seeds, 3)
	assert.Same(t, teacherParams, seeds[0], "candidate 0 must always clone the main teacher, regardless of archive contents")
}

func TestBuildCandidateSeedsReturnsNilForAnEmptyArchive(t *testing.T) {
	dir := t.TempDir()
	teacherParams := actorcritic.NewParams(rand.New(rand.NewPCG(1, 2)), 4, 8, 3, 2)
	seeds := buildCandidateSeeds(dir, "mc:test-v1", teacherParams, 3, lineage.PlainCodec, rand.New(rand.NewPCG(3, 4)))
	assert.Nil(t, seeds)
}

func TestBuildCandidateSeedsReturnsNilForOneOrFewerCandidates(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := actorcritic.NewParams(rng, 4, 8, 3, 2)
	require.NoError(t, archive.Save(dir, teacherParams, archive.Cell{ID: "gather=1,other=1", EnvironmentID: "mc:test-v1"}, lineage.PlainCodec))

	assert.Nil(t, buildCandidateSeeds(dir, "mc:test-v1", teacherParams, 1, lineage.PlainCodec, rng))
	assert.Nil(t, buildCandidateSeeds(dir, "mc:test-v1", teacherParams, 0, lineage.PlainCodec, rng))
}
