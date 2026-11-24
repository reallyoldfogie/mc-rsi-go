package leapfrog

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/stretchr/testify/require"
)

type trainStudentTestEnv struct{}

func (trainStudentTestEnv) Reset(context.Context) (rl.Observation, error) {
	return rl.Observation{Values: []float32{0}}, nil
}

func (trainStudentTestEnv) Step(context.Context, rl.Action) (rl.StepResult, error) {
	return rl.StepResult{Observation: rl.Observation{Values: []float32{0}}, Reward: 1, Done: true}, nil
}

func (trainStudentTestEnv) ObservationSize() int { return 1 }
func (trainStudentTestEnv) ActionSpace() int     { return 1 }

func TestTrainStudentExposesTrainingWithoutEvaluation(t *testing.T) {
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 1, 2)
	settings := config.Default()
	settings.HiddenSize = 4
	settings.RolloutSize = 1
	settings.EpisodeLen = 1
	settings.MinibatchSize = 1
	settings.PPOEpochs = 1
	settings.Workers = 1
	cfg := Config[*ppo.ActorCriticParams]{Trainer: settings, EpochsPerGeneration: 1, EvalEpisodes: 1, EvalEpisodeLen: 1}
	student, err := TrainStudent(context.Background(), []rl.Environment{trainStudentTestEnv{}}, params, cfg, PlainSeams)
	require.NoError(t, err)
	require.NotNil(t, student)
	require.Equal(t, params.Policy.InputSize(), student.Policy.InputSize())
}

// TestTrainStudentSurvivesAnIncompatibleResumeOptimizerState guards against
// a regression to the old behavior (found live 2026-11-18, docs/plans/26):
// a ResumeOptimizerState that no longer matches the resumed params' shape
// used to abort training entirely with a hard error, turning one stale
// optimizer-state file into a permanent crash loop on every resume attempt.
// It must instead be reported through OnOptimizerRestoreFailed and
// training must still complete, continuing with a fresh optimizer - the
// resumed weights (ResumeStudent, not exercised directly by this test but
// by the same fallback path) are never affected by this failure.
func TestTrainStudentSurvivesAnIncompatibleResumeOptimizerState(t *testing.T) {
	params := plainTestParams(rand.New(rand.NewPCG(1, 2)), 1, 4, 1, 2)
	settings := config.Default()
	settings.HiddenSize = 4
	settings.RolloutSize = 1
	settings.EpisodeLen = 1
	settings.MinibatchSize = 1
	settings.PPOEpochs = 1
	settings.Workers = 1
	badState := &actorcritic.AdamState{
		StepCount: 1,
		Moment1:   [][]float32{{1, 2, 3}},
		Moment2:   [][]float32{{1, 2, 3}},
	}
	var gotErr error
	cfg := Config[*ppo.ActorCriticParams]{
		Trainer: settings, EpochsPerGeneration: 1, EvalEpisodes: 1, EvalEpisodeLen: 1,
		ResumeOptimizerState:     badState,
		OnOptimizerRestoreFailed: func(err error) { gotErr = err },
	}
	student, err := TrainStudent(context.Background(), []rl.Environment{trainStudentTestEnv{}}, params, cfg, PlainSeams)
	require.NoError(t, err, "an incompatible ResumeOptimizerState must not fail the whole round")
	require.NotNil(t, student)
	require.Error(t, gotErr, "OnOptimizerRestoreFailed must still be told about the rejected state")
}
