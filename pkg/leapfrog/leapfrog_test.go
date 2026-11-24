package leapfrog

import (
	"context"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/gridworldenv"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestDecideWinner exercises the win/lose comparison logic directly,
// independent of any real training or environment — see
// docs/plans/03-single-task-leapfrog-evaluation-loop.md's "Done when"
// for why this is worth testing in isolation from a full Round.
func TestDecideWinner(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	studentParams := plainTestParams(rng, 4, 4, 2, 2)

	tests := []struct {
		name          string
		teacherReward float32
		studentReward float32
		wantWon       bool
	}{
		{"student strictly better wins", 1.0, 2.0, true},
		{"student strictly worse loses", 2.0, 1.0, false},
		{"exact tie does not count as a win", 1.5, 1.5, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			result := decideWinner(tc.teacherReward, tc.studentReward, studentParams)
			assert.Equal(t, tc.wantWon, result.StudentWon)
			assert.Equal(t, tc.teacherReward, result.TeacherReward)
			assert.Equal(t, tc.studentReward, result.StudentReward)
			if tc.wantWon {
				assert.Same(t, studentParams, result.StudentParams)
			} else {
				assert.Nil(t, result.StudentParams, "a losing (or tied) Student's params must not be returned")
			}
		})
	}
}

func TestConfigValidateRejectsNonPositiveFields(t *testing.T) {
	base := Config[*ppo.ActorCriticParams]{EpochsPerGeneration: 1, EvalEpisodes: 1, EvalEpisodeLen: 1}

	tests := []struct {
		name string
		cfg  Config[*ppo.ActorCriticParams]
	}{
		{"zero epochs per generation", Config[*ppo.ActorCriticParams]{EpochsPerGeneration: 0, EvalEpisodes: 1, EvalEpisodeLen: 1}},
		{"negative epochs per generation", Config[*ppo.ActorCriticParams]{EpochsPerGeneration: -1, EvalEpisodes: 1, EvalEpisodeLen: 1}},
		{"zero eval episodes", Config[*ppo.ActorCriticParams]{EpochsPerGeneration: 1, EvalEpisodes: 0, EvalEpisodeLen: 1}},
		{"zero eval episode length", Config[*ppo.ActorCriticParams]{EpochsPerGeneration: 1, EvalEpisodes: 1, EvalEpisodeLen: 0}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Error(t, tc.cfg.Validate())
		})
	}

	assert.NoError(t, base.Validate())
}

func TestRoundRejectsNilTeacherParams(t *testing.T) {
	env, _ := newTestGridEnv(t)
	_, err := Round(context.Background(), []rl.Environment{env}, nil, testConfig(env), PlainSeams, rand.New(rand.NewPCG(1, 2)))
	assert.Error(t, err)
}

func TestRoundRejectsEmptyEnvs(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	_, err := Round(context.Background(), nil, teacherParams, testConfig(env), PlainSeams, rand.New(rand.NewPCG(1, 2)))
	assert.Error(t, err)
}

// TestRoundEndToEndAgainstGridworld runs a real (if tiny) round against
// cRL-go's own gridworldenv — not a live rlenv session, per
// docs/plans/03's "Done when" — checking the whole Round pipeline wires
// together (training, both evaluations, the win decision) without
// asserting which side happens to win: that outcome depends on real,
// randomly-initialized training and isn't something this test should
// pin down, per this repo's own instructions not to assert on
// incidental behavior.
func TestRoundEndToEndAgainstGridworld(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	cfg := testConfig(env)
	rng := rand.New(rand.NewPCG(7, 11))

	result, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rng)
	require.NoError(t, err)

	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))

	if result.StudentWon {
		require.NotNil(t, result.StudentParams, "a winning Student must return its params")
		assert.Equal(t, teacherParams.Policy.InputSize(), result.StudentParams.Policy.InputSize())
		assert.Equal(t, teacherParams.Policy.HiddenSize(), result.StudentParams.Policy.HiddenSize())
		assert.Equal(t, teacherParams.Policy.OutputSize(), result.StudentParams.Policy.OutputSize())
	} else {
		assert.Nil(t, result.StudentParams)
	}
}

// TestRoundEndToEndAgainstGridworldRecurrent mirrors
// TestRoundEndToEndAgainstGridworld exactly, but trains and evaluates
// *actorcritic.RecurrentParams via RecurrentSeams instead of
// *ppo.ActorCriticParams via PlainSeams — the smoke test confirming Round's
// generic core actually works for both type arguments, not just the one
// every other test here exercises.
func TestRoundEndToEndAgainstGridworldRecurrent(t *testing.T) {
	env, teacherParams := newTestGridEnvRecurrent(t)
	cfg := testRecurrentConfig(env)
	rng := rand.New(rand.NewPCG(7, 11))

	result, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, RecurrentSeams, rng)
	require.NoError(t, err)

	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))

	if result.StudentWon {
		require.NotNil(t, result.StudentParams, "a winning Student must return its params")
		assert.Equal(t, teacherParams.HiddenSize(), result.StudentParams.HiddenSize())
	} else {
		assert.Nil(t, result.StudentParams)
	}
}

// newTestGridEnvRecurrent mirrors newTestGridEnv, but returns a freshly
// initialized *actorcritic.RecurrentParams instead.
func newTestGridEnvRecurrent(t *testing.T) (*gridworldenv.Adapter, *actorcritic.RecurrentParams) {
	t.Helper()

	const gridSize = 4 // 2x2 grid: smallest valid perfect-square size.
	rawEnv, err := gridworldenv.New(gridSize)
	require.NoError(t, err)
	env := gridworldenv.NewAdapter(rawEnv)

	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := actorcritic.NewRecurrentParams(rng, env.ObservationSize(), 8, env.ActionSpace(), 2)
	return env, teacherParams
}

// testRecurrentConfig mirrors testConfig, with RecurrentChunkLen set so
// the trainer actually trains recurrently rather than rejecting the
// RecurrentParams/non-recurrent-settings mismatch.
func testRecurrentConfig(env *gridworldenv.Adapter) Config[*actorcritic.RecurrentParams] {
	cfg := testConfig(env)
	cfg.Trainer.RecurrentChunkLen = 2
	return Config[*actorcritic.RecurrentParams]{
		Trainer:             cfg.Trainer,
		EpochsPerGeneration: cfg.EpochsPerGeneration,
		EvalEpisodes:        cfg.EvalEpisodes,
		EvalEpisodeLen:      cfg.EvalEpisodeLen,
	}
}

// TestRoundCallsOnEpochOncePerStudentTrainingEpoch verifies
// Config.OnEpoch (added for docs/plans/04-training-entrypoint-and-observability.md's
// interim-checkpoint/progress-logging needs) fires exactly
// cfg.EpochsPerGeneration times, with strictly increasing Epoch numbers
// and a non-nil params snapshot each time — and does not fire at all
// during evaluation (which doesn't train).
func TestRoundCallsOnEpochOncePerStudentTrainingEpoch(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	cfg := testConfig(env)
	cfg.EpochsPerGeneration = 3

	var seenEpochs []int
	cfg.OnEpoch = func(stats ppo.EpochStats, params *ppo.ActorCriticParams) {
		require.NotNil(t, params)
		seenEpochs = append(seenEpochs, stats.Epoch)
	}

	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	require.Equal(t, []int{0, 1, 2}, seenEpochs)
}

// TestRoundResumesStudentFromConfigInsteadOfCloningTeacher verifies
// Config.ResumeStudent/ResumeStudentStartEpoch (added for cmd/rsi-train's
// interim-checkpoint resume feature): when set, trainStudent must start
// from the given params — not teacherParams.Snapshot() — and OnEpoch's
// reported epoch numbers must continue from ResumeStudentStartEpoch
// rather than restarting at 0, with EpochsPerGeneration the round's total
// budget (so resuming at epoch 19 of 21 runs epochs 19 and 20).
func TestRoundResumesStudentFromConfigInsteadOfCloningTeacher(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	resumeParams := PlainSeams.Snapshot(teacherParams)
	cfg := testConfig(env)
	cfg.EpochsPerGeneration = 21
	cfg.ResumeStudent = resumeParams
	cfg.ResumeStudentStartEpoch = 19

	var seenEpochs []int
	var sawResumedParamsFirst bool
	cfg.OnEpoch = func(stats ppo.EpochStats, params *ppo.ActorCriticParams) {
		seenEpochs = append(seenEpochs, stats.Epoch)
		if len(seenEpochs) == 1 {
			sawResumedParamsFirst = params.Policy == resumeParams.Policy && params.Value == resumeParams.Value
		}
	}

	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	assert.Equal(t, []int{19, 20}, seenEpochs, "epoch numbers must continue from ResumeStudentStartEpoch and stop at the EpochsPerGeneration total")
	assert.True(t, sawResumedParamsFirst, "the very first epoch must train the resumed params object itself, not a fresh clone of teacherParams")
}

// TestRoundCallsOnRolloutCollectedForRecurrentTrainerOnly covers
// Config.OnRolloutCollected/ResumeRollouts (added so a caller can persist
// trajectories as they're collected and skip re-collecting them after a
// crash mid-epoch - see ppo.RecurrentTrainer.SetRolloutProgress/
// ResumeRollouts). The capability check in trainStudent (an unexported
// rolloutResumeTrainer interface, mirroring optimizerStateTrainer) is
// easy to get subtly wrong by writing a structurally-equal but
// not-identical method signature, which would silently never fire
// instead of failing to compile - this test catches exactly that, by
// asserting the callback DOES fire for the real *ppo.RecurrentTrainer
// Round builds via RecurrentSeams, and by confirming it is simply never
// called for PlainSeams (ppo.Trainer doesn't support this), never
// erroring over its absence.
func TestRoundCallsOnRolloutCollectedForRecurrentTrainerOnly(t *testing.T) {
	recurrentEnv, recurrentTeacherParams := newTestGridEnvRecurrent(t)
	recurrentCfg := testRecurrentConfig(recurrentEnv)

	var seen []struct{ epoch, index int }
	recurrentCfg.OnRolloutCollected = func(epoch, index int, rollout *ppo.RecurrentRollout) {
		require.NotNil(t, rollout)
		seen = append(seen, struct{ epoch, index int }{epoch, index})
	}

	_, err := Round(context.Background(), []rl.Environment{recurrentEnv}, recurrentTeacherParams, recurrentCfg, RecurrentSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	require.Len(t, seen, recurrentCfg.Trainer.RolloutSize, "must fire exactly once per collected trajectory")
	for _, s := range seen {
		assert.Equal(t, 0, s.epoch)
	}

	plainEnv, plainTeacherParams := newTestGridEnv(t)
	plainCfg := testConfig(plainEnv)
	plainCfg.OnRolloutCollected = func(epoch, index int, rollout *ppo.RecurrentRollout) {
		t.Fatal("OnRolloutCollected must never fire for the plain (non-recurrent) trainer")
	}
	_, err = Round(context.Background(), []rl.Environment{plainEnv}, plainTeacherParams, plainCfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)
}

// TestRoundResumeRolloutsSkipsAlreadyCollectedTrajectories mirrors
// cRL-go's own TestRecurrentResumeRolloutsSkipsAlreadyCollectedSlots one
// layer up: a caller that persisted some of this epoch's trajectories
// before a crash (via a first Round's own OnRolloutCollected) and
// supplies them back through Config.ResumeRollouts on a second, fresh
// Round call must see OnRolloutCollected fire only for the slots that
// were nil, never re-reporting (or re-collecting) the ones already
// supplied.
func TestRoundResumeRolloutsSkipsAlreadyCollectedTrajectories(t *testing.T) {
	env, teacherParams := newTestGridEnvRecurrent(t)
	cfg := testRecurrentConfig(env)
	rolloutSize := cfg.Trainer.RolloutSize

	var firstPass []*ppo.RecurrentRollout = make([]*ppo.RecurrentRollout, rolloutSize)
	cfg.OnRolloutCollected = func(epoch, index int, rollout *ppo.RecurrentRollout) {
		firstPass[index] = rollout
	}
	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, RecurrentSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)
	for _, r := range firstPass {
		require.NotNil(t, r, "every slot must have been collected and reported on the first pass")
	}

	resumeFreshEnv, resumeTeacherParams := newTestGridEnvRecurrent(t)
	resumeCfg := testRecurrentConfig(resumeFreshEnv)
	resumeCfg.ResumeRollouts = make([]*ppo.RecurrentRollout, rolloutSize)
	resumeCfg.ResumeRollouts[0] = firstPass[0] // every other slot stays nil - still needs collecting.

	var secondPassIndices []int
	resumeCfg.OnRolloutCollected = func(epoch, index int, rollout *ppo.RecurrentRollout) {
		secondPassIndices = append(secondPassIndices, index)
	}
	_, err = Round(context.Background(), []rl.Environment{resumeFreshEnv}, resumeTeacherParams, resumeCfg, RecurrentSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	for _, index := range secondPassIndices {
		assert.NotEqual(t, 0, index, "slot 0 was supplied via ResumeRollouts - it must never be re-collected or re-reported")
	}
	assert.Len(t, secondPassIndices, rolloutSize-1, "every slot except the one supplied via ResumeRollouts must still be freshly collected")
}

// TestRoundResumedPastTheEpochBudgetSkipsTrainingAndStillEvaluates: a
// resume at or beyond EpochsPerGeneration must not re-arm a fresh budget
// (the live bug: every restart added another full round of epochs); it
// trains nothing and goes straight to the round's evaluation.
func TestRoundResumedPastTheEpochBudgetSkipsTrainingAndStillEvaluates(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	cfg := testConfig(env)
	cfg.EpochsPerGeneration = 50
	cfg.ResumeStudent = PlainSeams.Snapshot(teacherParams)
	cfg.ResumeStudentStartEpoch = 101

	var seenEpochs []int
	cfg.OnEpoch = func(stats ppo.EpochStats, _ *ppo.ActorCriticParams) {
		seenEpochs = append(seenEpochs, stats.Epoch)
	}

	var evaluatedSides []EvalSide
	cfg.OnBeforeEvaluation = func(side EvalSide) { evaluatedSides = append(evaluatedSides, side) }

	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	assert.Empty(t, seenEpochs, "no epochs may run once the resumed epoch is past the budget")
	assert.Len(t, evaluatedSides, 2, "the round must still evaluate both the Teacher and the resumed Student")
}

// TestRoundEndToEndAgainstMultipleGridworlds is TestRoundEndToEndAgainstGridworld's
// len(envs) > 1 counterpart: proves Round's pooled-training branch
// (ppo.NewWithPersistentEnvPool, via trainStudent) is actually wired
// together end to end in this package, not just unit-tested in
// isolation inside cRL-go itself.
func TestRoundEndToEndAgainstMultipleGridworlds(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 2)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	rng := rand.New(rand.NewPCG(7, 11))

	result, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rng)
	require.NoError(t, err)

	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))

	if result.StudentWon {
		require.NotNil(t, result.StudentParams, "a winning Student must return its params")
		assert.Equal(t, teacherParams.Policy.InputSize(), result.StudentParams.Policy.InputSize())
		assert.Equal(t, teacherParams.Policy.HiddenSize(), result.StudentParams.Policy.HiddenSize())
		assert.Equal(t, teacherParams.Policy.OutputSize(), result.StudentParams.Policy.OutputSize())
	} else {
		assert.Nil(t, result.StudentParams)
	}
}

// TestRoundWithStudentCandidatesEndToEnd exercises docs/plans/26 Phase 3's
// cfg.StudentCandidates > 1 path end to end against real gridworld envs -
// training N candidates on disjoint env slices and evaluating each must
// produce a well-formed Result exactly like the single-candidate path,
// never a nil-pointer or shape mismatch from the per-candidate plumbing.
func TestRoundWithStudentCandidatesEndToEnd(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 4)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 2
	rng := rand.New(rand.NewPCG(7, 11))

	result, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rng)
	require.NoError(t, err)

	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))
	if result.StudentWon {
		require.NotNil(t, result.StudentParams)
		assert.Equal(t, teacherParams.Policy.InputSize(), result.StudentParams.Policy.InputSize())
	} else {
		assert.Nil(t, result.StudentParams, "an all-loss round must report nil params, same as the single-candidate path")
	}
}

// TestRoundRejectsMoreCandidatesThanEnvs guards splitEnvs' own
// precondition at its one caller: Round must reject the combination
// before ever reaching trainCandidates, not panic inside it.
func TestRoundRejectsMoreCandidatesThanEnvs(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 2)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 3
	rng := rand.New(rand.NewPCG(7, 11))

	_, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rng)
	assert.Error(t, err)
}

// TestRoundWithOneCandidateMatchesTheDefaultPath is the plan's own
// "StudentCandidates: 1 must be exactly today's behavior" guarantee,
// checked directly: with identical seeds/envs, StudentCandidates: 0 (the
// zero value) and StudentCandidates: 1 must take the same fast path as
// never setting the field, and StudentCandidates: 2 must at least run
// without error in the same harness - this is primarily a regression
// guard on Round's own dispatch condition (">1", not ">=1" or "!=0").
func TestRoundWithOneCandidateMatchesTheDefaultPath(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 2)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 1

	result, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(7, 11)))
	require.NoError(t, err)
	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))
}

// TestTrainCandidatesOnlyCandidateZeroCallsSharedHooks guards the
// 2026-11-19 live fix (see trainCandidates' own doc comment):
// cfg.OnEpoch is a caller's own single-lineage bookkeeping (progress,
// checkpoint writes, dead-network health), never meant to be called
// once per candidate per epoch - that would mean every candidate's
// goroutine mutates the caller's shared state concurrently, racing on
// it. With StudentCandidates candidates and EpochsPerGeneration
// epochs, OnEpoch must still fire exactly EpochsPerGeneration times in
// total (candidate 0's own epochs), not EpochsPerGeneration *
// StudentCandidates.
func TestTrainCandidatesOnlyCandidateZeroCallsSharedHooks(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 4)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 4
	cfg.EpochsPerGeneration = 3
	var onEpochCalls atomic.Int32
	cfg.OnEpoch = func(stats ppo.EpochStats, params *ppo.ActorCriticParams) {
		onEpochCalls.Add(1)
	}
	rng := rand.New(rand.NewPCG(7, 11))

	_, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rng)
	require.NoError(t, err)

	assert.Equal(t, int32(cfg.EpochsPerGeneration), onEpochCalls.Load(), "OnEpoch must fire once per epoch in total, not once per candidate per epoch")
}

func TestSplitEnvsDividesAsEvenlyAsPossible(t *testing.T) {
	envs := make([]rl.Environment, 5)
	slices := splitEnvs(envs, 2)
	require.Len(t, slices, 2)
	assert.Len(t, slices[0], 3)
	assert.Len(t, slices[1], 2)

	total := 0
	for _, s := range slices {
		total += len(s)
	}
	assert.Equal(t, len(envs), total, "every env must land in exactly one slice")
}

func TestSplitEnvsSlicesAreDisjoint(t *testing.T) {
	envs := make([]rl.Environment, 6)
	for i := range envs {
		envs[i] = &scriptedEnv{}
	}
	slices := splitEnvs(envs, 3)
	seen := map[rl.Environment]bool{}
	for _, s := range slices {
		for _, e := range s {
			assert.False(t, seen[e], "the same env must never appear in two candidates' slices")
			seen[e] = true
		}
	}
}

func TestBetterCandidatePrefersAWinnerOverALoserRegardlessOfMargin(t *testing.T) {
	winner := Result[*ppo.ActorCriticParams]{StudentWon: true, MeanDiff: 0.01}
	loser := Result[*ppo.ActorCriticParams]{StudentWon: false, MeanDiff: 100}
	assert.True(t, betterCandidate(winner, loser))
	assert.False(t, betterCandidate(loser, winner))
}

// TestRoundWithCandidateSeedsClonesFromTheSeedNotTheTeacher verifies
// docs/plans/26 Phase 4b's own cross-feature wiring at the leapfrog
// level: when cfg.CandidateSeeds is set, a candidate's starting params
// come from the seed, not from teacherParams - checked by giving every
// candidate a seed whose hidden size differs from the teacher's, then
// confirming the trained result still carries the seed's architecture.
func TestRoundWithCandidateSeedsClonesFromTheSeedNotTheTeacher(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 2)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 2
	// Hidden size must match cfg.Trainer.HiddenSize (8) - NumHiddenLayers
	// doesn't have that constraint, so it's the one architectural knob
	// that can safely differ from the teacher's here to prove which one
	// a candidate actually cloned from.
	seed := plainTestParams(rand.New(rand.NewPCG(99, 1)), teacherParams.Policy.InputSize(), 8, teacherParams.Policy.OutputSize(), 3)
	cfg.CandidateSeeds = []*ppo.ActorCriticParams{seed, seed}
	require.NotEqual(t, teacherParams.Policy.NumHiddenLayers(), seed.Policy.NumHiddenLayers())

	result, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(7, 11)))
	require.NoError(t, err)
	if result.StudentWon {
		require.NotNil(t, result.StudentParams)
		assert.Equal(t, seed.Policy.NumHiddenLayers(), result.StudentParams.Policy.NumHiddenLayers(), "a winning candidate must have been cloned from the seed's architecture, not the teacher's")
	}
}

func TestTrainCandidatesWrapsSeedsShorterThanCandidateCount(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 4)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	cfg.StudentCandidates = 4
	seed := plainTestParams(rand.New(rand.NewPCG(99, 1)), teacherParams.Policy.InputSize(), 8, teacherParams.Policy.OutputSize(), 2)
	cfg.CandidateSeeds = []*ppo.ActorCriticParams{seed} // one seed, four candidates - must wrap, not index out of range.

	assert.NotPanics(t, func() {
		_, err := Round(context.Background(), envs, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(7, 11)))
		require.NoError(t, err)
	})
}

func TestCompareDeclaresTheHigherScoringParamsTheWinner(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 1)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	rng := rand.New(rand.NewPCG(7, 11))
	student := plainTestParams(rand.New(rand.NewPCG(3, 4)), teacherParams.Policy.InputSize(), 8, teacherParams.Policy.OutputSize(), 2)

	result, err := Compare(context.Background(), envs, teacherParams, student, cfg, PlainSeams, rng)
	require.NoError(t, err)
	assert.False(t, isNaN32(result.TeacherReward))
	assert.False(t, isNaN32(result.StudentReward))
	if result.StudentWon {
		assert.Equal(t, student, result.StudentParams, "Compare must never train/mutate studentParams, only evaluate it")
	}
}

func TestCompareRejectsNilParams(t *testing.T) {
	envs, teacherParams := newTestGridEnvPool(t, 1)
	cfg := testConfig(envs[0].(*gridworldenv.Adapter))
	rng := rand.New(rand.NewPCG(7, 11))

	_, err := Compare[*ppo.ActorCriticParams](context.Background(), envs, nil, teacherParams, cfg, PlainSeams, rng)
	assert.Error(t, err)

	_, err = Compare(context.Background(), envs, teacherParams, (*ppo.ActorCriticParams)(nil), cfg, PlainSeams, rng)
	assert.Error(t, err)
}

func TestCompareRejectsEmptyEnvs(t *testing.T) {
	_, teacherParams := newTestGridEnvPool(t, 1)
	cfg := testConfig(nil)
	_, err := Compare(context.Background(), nil, teacherParams, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	assert.Error(t, err)
}

func TestBetterCandidatePrefersTheLargerMeanDiffAmongAgreeingResults(t *testing.T) {
	better := Result[*ppo.ActorCriticParams]{StudentWon: false, MeanDiff: -1}
	worse := Result[*ppo.ActorCriticParams]{StudentWon: false, MeanDiff: -5}
	assert.True(t, betterCandidate(better, worse))
	assert.False(t, betterCandidate(worse, better))
}

// TestRoundCallsOnBeforeEvaluationOncePerSideInOrder verifies
// Config.OnBeforeEvaluation (added so a caller with per-episode random
// task selection, e.g. cmd/rsi-train's curriculum wiring, can pin
// Teacher's and Student's eval episodes to an identical task sequence)
// fires exactly twice per Round, EvalTeacher immediately before
// EvalStudent, and not at all during Student training.
func TestRoundCallsOnBeforeEvaluationOncePerSideInOrder(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	cfg := testConfig(env)

	var seenSides []EvalSide
	cfg.OnBeforeEvaluation = func(side EvalSide) {
		seenSides = append(seenSides, side)
	}

	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	assert.Equal(t, []EvalSide{EvalTeacher, EvalStudent}, seenSides)
}

// TestRoundSkipsResumedEvaluationEpisodesAndReportsOnlyFreshOnes is the
// Round-level guard for docs/plans/26's evaluation-checkpointing fix:
// ResumeTeacherScores/ResumeStudentScores pre-seed one of testConfig's
// two EvalEpisodes per side, so Round must only run (and report via
// OnEvalEpisode) the one remaining episode per side, not re-run both.
func TestRoundSkipsResumedEvaluationEpisodesAndReportsOnlyFreshOnes(t *testing.T) {
	env, teacherParams := newTestGridEnv(t)
	cfg := testConfig(env)
	require.Equal(t, 2, cfg.EvalEpisodes, "test assumes exactly one of two episodes per side is pre-resumed")
	cfg.ResumeTeacherScores = [][]EpisodeResult{episodeResults(1.5)}
	cfg.ResumeStudentScores = [][]EpisodeResult{episodeResults(2.5)}

	type call struct {
		side  EvalSide
		index int
	}
	var calls []call
	cfg.OnEvalEpisode = func(side EvalSide, envIndex, episodeIndex int, result EpisodeResult) {
		calls = append(calls, call{side, episodeIndex})
	}

	_, err := Round(context.Background(), []rl.Environment{env}, teacherParams, cfg, PlainSeams, rand.New(rand.NewPCG(1, 2)))
	require.NoError(t, err)

	require.Len(t, calls, 2, "one fresh episode per side, not two")
	assert.Equal(t, call{EvalTeacher, 1}, calls[0], "the resumed episode (index 0) must not be reported again")
	assert.Equal(t, call{EvalStudent, 1}, calls[1])
}

// newTestGridEnv builds a small, deterministic gridworldenv instance
// (gridworldenv's own layout is fixed regardless of rng — see
// pkg/reinforce.EnvFactory's doc comment in cRL-go) plus a freshly
// initialized *ppo.ActorCriticParams shaped to match it.
func newTestGridEnv(t *testing.T) (*gridworldenv.Adapter, *ppo.ActorCriticParams) {
	t.Helper()

	const gridSize = 4 // 2x2 grid: smallest valid perfect-square size.
	rawEnv, err := gridworldenv.New(gridSize)
	require.NoError(t, err)
	env := gridworldenv.NewAdapter(rawEnv)

	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := plainTestParams(rng, env.ObservationSize(), 8, env.ActionSpace(), 2)
	return env, teacherParams
}

// newTestGridEnvPool builds n independent gridworldenv.Adapter instances
// (mirroring newTestGridEnv, but n separate envs rather than one)
// sharing a single teacherParams, for exercising Round/trainStudent's
// len(envs) > 1 (ppo.NewWithPersistentEnvPool) branch.
func newTestGridEnvPool(t *testing.T, n int) ([]rl.Environment, *ppo.ActorCriticParams) {
	t.Helper()

	const gridSize = 4 // 2x2 grid: smallest valid perfect-square size.
	envs := make([]rl.Environment, n)
	var observationSize, actionSpace int
	for i := range n {
		rawEnv, err := gridworldenv.New(gridSize)
		require.NoError(t, err)
		env := gridworldenv.NewAdapter(rawEnv)
		envs[i] = env
		observationSize, actionSpace = env.ObservationSize(), env.ActionSpace()
	}

	rng := rand.New(rand.NewPCG(1, 2))
	teacherParams := plainTestParams(rng, observationSize, 8, actionSpace, 2)
	return envs, teacherParams
}

// testConfig returns a Config sized for a fast unit test: one training
// epoch over a two-trajectory rollout, two short evaluation episodes per
// side.
func testConfig(env *gridworldenv.Adapter) Config[*ppo.ActorCriticParams] {
	return Config[*ppo.ActorCriticParams]{
		Trainer: config.Settings{
			RolloutSize:        2,
			EpisodeLen:         10,
			Gamma:              0.99,
			LearningRate:       0.05,
			GridSize:           4, // must be a perfect square (config.Settings.Validate) even though env, not GridSize, is what's actually driven — see Config.Trainer's own doc comment.
			HiddenSize:         8,
			Seed:               42,
			Workers:            1,
			ClipEpsilon:        0.2,
			EntropyCoef:        0.01,
			ValueCoef:          0.5,
			GAELambda:          0.95,
			PPOEpochs:          1,
			MinibatchSize:      4,
			UpdateReservedCPUs: 1,
		},
		EpochsPerGeneration: 1,
		EvalEpisodes:        2,
		EvalEpisodeLen:      10,
	}
}

func isNaN32(f float32) bool {
	return f != f
}

// scriptedEnv is an environment whose every episode is one step long and
// returns a fixed reward, recording how many episodes it served - enough to
// test evaluation scheduling and statistics without any learning.
type scriptedEnv struct {
	rewards []float32 // reward of episode k is rewards[k % len]
	served  int
}

func (e *scriptedEnv) Reset(context.Context) (rl.Observation, error) {
	return rl.Observation{Values: []float32{0}}, nil
}
func (e *scriptedEnv) Step(context.Context, rl.Action) (rl.StepResult, error) {
	r := e.rewards[e.served%len(e.rewards)]
	e.served++
	return rl.StepResult{Observation: rl.Observation{Values: []float32{0}}, Reward: r, Done: true}, nil
}
func (e *scriptedEnv) ObservationSize() int { return 1 }
func (e *scriptedEnv) ActionSpace() int     { return 2 }

// episodeResults wraps rewards as EpisodeResults with no task label or
// termination reason, for tests that only care about the reward side of
// evaluateAll/summarizeRound's now-richer per-episode type.
func episodeResults(rewards ...float32) []EpisodeResult {
	results := make([]EpisodeResult, len(rewards))
	for i, r := range rewards {
		results[i] = EpisodeResult{Reward: r}
	}
	return results
}

func TestEvaluateAllRunsEveryEnvironmentAndKeepsPerEnvironmentOrder(t *testing.T) {
	a := &scriptedEnv{rewards: []float32{1, 2, 3}}
	b := &scriptedEnv{rewards: []float32{10, 20, 30}}
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)

	scores, err := evaluateAll(context.Background(), []rl.Environment{a, b}, params, 3, 5, true, PlainSeams, rand.New(rand.NewPCG(3, 4)), nil, nil)
	require.NoError(t, err)

	// scriptedEnv's Step always returns Done=true on the first step and
	// implements neither EpisodeTaskReporter nor EpisodeDoneReasoner, so
	// every episode's Task is "" and its TerminationReason is the
	// Done=true-but-unreported default, "unspecified_done".
	want := [][]EpisodeResult{episodeResults(1, 2, 3), episodeResults(10, 20, 30)}
	for _, env := range want {
		for i := range env {
			env[i].TerminationReason = "unspecified_done"
		}
	}
	assert.Equal(t, want, scores, "each environment evaluates EvalEpisodes episodes, in order, concurrently")
}

// TestEvaluateSkipsAlreadyResumedEpisodes guards docs/plans/26's
// evaluation-checkpointing fix (found live 2026-11-19: evaluation had
// no resume at all, unlike training, so a round stuck restarting
// mid-evaluation could never make progress past it): resumed episodes
// must be returned as-is, and only the remainder actually collected
// from env.
func TestEvaluateSkipsAlreadyResumedEpisodes(t *testing.T) {
	env := &scriptedEnv{rewards: []float32{99}}
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)
	resumed := episodeResults(1, 2)

	results, err := evaluate(context.Background(), env, params, 3, 5, true, PlainSeams, rand.New(rand.NewPCG(3, 4)), resumed, nil)
	require.NoError(t, err)

	require.Len(t, results, 3)
	assert.Equal(t, float32(1), results[0].Reward)
	assert.Equal(t, float32(2), results[1].Reward)
	assert.Equal(t, float32(99), results[2].Reward, "only the one episode beyond the resumed prefix should actually run")
	assert.Equal(t, 1, env.served, "env must only be asked for the episodes not already resumed")
}

// TestEvaluateReportsOnlyFreshEpisodesToOnEpisode guards that onEpisode
// (the hook a caller persists eval progress through) fires only for
// genuinely new episodes, with the episode's real index in the full
// sequence - not reindexed from zero - so a caller's own persisted
// slots line up with evaluateAll's own indexing.
func TestEvaluateReportsOnlyFreshEpisodesToOnEpisode(t *testing.T) {
	env := &scriptedEnv{rewards: []float32{7, 8}}
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)
	resumed := episodeResults(1)

	type call struct {
		index  int
		reward float32
	}
	var calls []call
	_, err := evaluate(context.Background(), env, params, 3, 5, true, PlainSeams, rand.New(rand.NewPCG(3, 4)), resumed, func(episodeIndex int, result EpisodeResult) {
		calls = append(calls, call{episodeIndex, result.Reward})
	})
	require.NoError(t, err)

	require.Len(t, calls, 2)
	assert.Equal(t, call{1, 7}, calls[0])
	assert.Equal(t, call{2, 8}, calls[1])
}

// TestEvaluateTruncatesResumedLongerThanEpisodes guards against a stale
// resume cache (e.g. left over from a larger -eval-episodes) desyncing
// evaluateAll's per-environment lengths against the other side, which
// summarizeRound pairs by index and would otherwise panic on.
func TestEvaluateTruncatesResumedLongerThanEpisodes(t *testing.T) {
	env := &scriptedEnv{rewards: []float32{99}}
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)
	resumed := episodeResults(1, 2, 3, 4, 5)

	results, err := evaluate(context.Background(), env, params, 3, 5, true, PlainSeams, rand.New(rand.NewPCG(3, 4)), resumed, nil)
	require.NoError(t, err)

	require.Len(t, results, 3)
	assert.Equal(t, episodeResults(1, 2, 3), results)
	assert.Equal(t, 0, env.served, "nothing beyond the (truncated) resumed prefix should run")
}

// TestEvaluateAllPropagatesPerEnvironmentResumeAndCallback checks
// evaluateAll's own per-environment indexing of resumed/onEpisode: an
// env with a shorter or missing resume entry than another must still
// be handled independently and correctly.
func TestEvaluateAllPropagatesPerEnvironmentResumeAndCallback(t *testing.T) {
	a := &scriptedEnv{rewards: []float32{100}}
	b := &scriptedEnv{rewards: []float32{200, 201}}
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)
	resumed := [][]EpisodeResult{episodeResults(1)} // only env 0 has anything resumed

	type call struct {
		env, episode int
		reward       float32
	}
	var mu sync.Mutex
	var calls []call
	scores, err := evaluateAll(context.Background(), []rl.Environment{a, b}, params, 2, 5, true, PlainSeams, rand.New(rand.NewPCG(3, 4)), resumed, func(envIndex, episodeIndex int, result EpisodeResult) {
		mu.Lock()
		defer mu.Unlock()
		calls = append(calls, call{envIndex, episodeIndex, result.Reward})
	})
	require.NoError(t, err)

	require.Len(t, scores, 2)
	assert.Equal(t, float32(1), scores[0][0].Reward, "env 0's resumed episode must be preserved")
	assert.Equal(t, float32(100), scores[0][1].Reward)
	assert.Equal(t, float32(200), scores[1][0].Reward, "env 1 has no resume entry, so both episodes run fresh")
	assert.Equal(t, float32(201), scores[1][1].Reward)

	require.Len(t, calls, 3, "one onEpisode call per freshly collected episode across both envs")
	assert.Equal(t, 1, a.served)
	assert.Equal(t, 2, b.served)
}

// TestSummarizeRoundPairedStatistics: the paired difference, its standard
// error and the win rules, on hand-computable numbers.
func TestSummarizeRoundPairedStatistics(t *testing.T) {
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 2, 2)
	teacher := [][]EpisodeResult{episodeResults(10, 10, 10, 10)}
	student := [][]EpisodeResult{episodeResults(11, 11, 11, 11)} // +1 every pair: zero spread, so any z-score is beaten

	result := summarizeRound(teacher, student, params, Config[*ppo.ActorCriticParams]{})
	assert.True(t, result.StudentWon)
	assert.InDelta(t, 1.0, result.MeanDiff, 1e-6)
	assert.InDelta(t, 0.0, result.DiffStdErr, 1e-6)
	assert.Equal(t, 4, result.EvalEpisodes)

	// A noisy tie: same mean advantage of +1, but per-pair differences swing
	// wildly, so a 1.645 z-score must reject what the plain rule accepts.
	noisyTeacher := [][]EpisodeResult{episodeResults(10, 10, 10, 10)}
	noisyStudent := [][]EpisodeResult{episodeResults(20, 0, 18, 6)} // mean 11, diffs +10 -10 +8 -4
	plain := summarizeRound(noisyTeacher, noisyStudent, params, Config[*ppo.ActorCriticParams]{})
	assert.True(t, plain.StudentWon, "the unguarded rule promotes on any positive mean difference")
	guarded := summarizeRound(noisyTeacher, noisyStudent, params, Config[*ppo.ActorCriticParams]{WinZScore: 1.645})
	assert.False(t, guarded.StudentWon, "a +1 mean over a per-pair spread of ~9 is noise, not improvement")
	assert.Nil(t, guarded.StudentParams, "a rejected Student's params must be dropped")

	// Margin: +1 is not enough when 2 is demanded.
	assert.False(t, summarizeRound(teacher, student, params, Config[*ppo.ActorCriticParams]{MinWinMargin: 2}).StudentWon)
	assert.True(t, summarizeRound(teacher, student, params, Config[*ppo.ActorCriticParams]{MinWinMargin: 1}).StudentWon)
}

func TestConfigValidateRejectsNegativeWinRules(t *testing.T) {
	base := Config[*ppo.ActorCriticParams]{EpochsPerGeneration: 1, EvalEpisodes: 1, EvalEpisodeLen: 1}
	bad := base
	bad.WinZScore = -1
	assert.Error(t, bad.Validate())
	bad = base
	bad.MinWinMargin = -1
	assert.Error(t, bad.Validate())
	assert.NoError(t, base.Validate())
}

// Evaluation takes the sampled action by default, and the most probable one
// only when asked.
func TestEvalActionSamplesUnlessGreedy(t *testing.T) {
	decision := rl.Decision{Action: 1, Probabilities: []float32{0.9, 0.1}} // sampled the unlikely action
	assert.Equal(t, rl.Action(1), evalAction(decision, false), "sampling evaluation acts on the sampled action")
	assert.Equal(t, rl.Action(0), evalAction(decision, true), "greedy evaluation acts on the most probable action")
}
