// Package leapfrog implements the single-task Teacher/Student leapfrog
// evaluation loop described in
// docs/plans/03-single-task-leapfrog-evaluation-loop.md: clone a Teacher
// into a Student, keep training the Student, then compare both against
// a live rl.Environment and report whether the Student won.
//
// Round accepts one or more rl.Environment instances (see
// docs/plans/08-parallel-environments-and-scaling.md). A single
// environment (the original v1 design — see that document's "Why
// sequential, not concurrent" for the mc-agent concurrency bugs, since
// fixed via docs/plans/05-mc-agent-concurrency-fixes.md, that originally
// motivated this) still trains and evaluates entirely sequentially,
// unchanged from before this package supported more than one. Multiple
// environments train the Student concurrently across all of them (one
// real bot session driving each, via ppo.NewWithPersistentEnvPool) for
// throughput, while evaluation stays sequential against envs[0] only —
// see trainStudent's own doc comment for why concurrency is bounded to
// len(envs) rather than some other worker count, and Round's for why
// evaluation isn't parallelized too.
//
// Round does not persist anything: pkg/lineage.Save, called by the
// caller (docs/plans/04), owns turning a winning Result into a saved
// generation, keeping this package free of filesystem concerns exactly
// like pkg/lineage stays free of "when to create a generation"
// decisions.
//
// Round is generic over the params type (RecurrentOrNot: either
// *actorcritic.Params or *actorcritic.RecurrentParams) rather than
// duplicated into two near-identical copies — the only two things that
// actually differ between a plain and a recurrent round (which trainer
// constructor to call, and how to build a decision-making actor from
// params) are isolated into a Seams[P] value (PlainSeams/RecurrentSeams
// below); everything else here (training loop, evaluation, win
// decision, summary statistics) is one implementation shared by both.
package leapfrog

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/reinforce"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"
)

// RecurrentOrNot constrains P to exactly the two params shapes this
// package trains — a closed union (not an open method-set interface)
// specifically so ordinary nil comparisons (teacherParams == nil) are
// valid inside Round: Go only permits comparing a type-parameter value
// to nil when the constraint provably makes every possible
// instantiation nilable, which an open interface constraint can't
// guarantee (nothing stops some future type from satisfying it via a
// non-pointer value receiver).
type RecurrentOrNot interface {
	*ppo.ActorCriticParams | *actorcritic.RecurrentParams
}

// EpochTrainer is the subset of ppo.Trainer/ppo.RecurrentTrainer's own
// methods Round actually needs — both types already satisfy this
// exactly as written, with zero cRL-go-side awareness of this package.
type EpochTrainer[P RecurrentOrNot] interface {
	RunEpoch(ctx context.Context, epoch int) (ppo.EpochStats, error)
	Params() P
}

type optimizerStateTrainer interface {
	OptimizerState() actorcritic.AdamState
	RestoreOptimizerState(actorcritic.AdamState) error
}

// DecisionActor is the subset of actorcritic.Actor/RecurrentActor's own
// methods evaluateEpisode needs. Reset is a no-op for the non-recurrent
// Actor (see its own doc comment) and a real state-clearing step for
// RecurrentActor — evaluateEpisode calls it once per episode either way,
// since zeroing carried (h, c) at episode start is a correctness
// requirement for the recurrent case and harmless for the plain one.
type DecisionActor interface {
	ActWithInfo(obs rl.Observation, mask []bool, rng *rand.Rand) (rl.Decision, error)
	Reset()
}

// Seams bundles the things that differ between training a plain
// *actorcritic.Params round and a recurrent *actorcritic.RecurrentParams
// one: how to snapshot params into a fresh Student clone, which trainer
// constructor to call, and how to build a DecisionActor from params for
// evaluation. Everything else in this package (the training loop,
// evaluation, win decision, summary statistics) is identical for both
// and takes no seam.
//
// Snapshot exists as a seam function, rather than Round calling
// teacherParams.Snapshot() directly, because RecurrentOrNot is a plain
// type union with no declared methods (deliberately — see its own doc
// comment on why it stays that way for the nil-comparison it needs) and
// Go only allows calling a method on a type-parameter value when the
// constraint interface declares that method; *actorcritic.Params.Snapshot
// and *actorcritic.RecurrentParams.Snapshot have different concrete
// return types, so there's no single non-generic method signature
// RecurrentOrNot could declare to cover both.
type Seams[P RecurrentOrNot] struct {
	// Snapshot returns an independent copy of params, matching
	// *actorcritic.Params.Snapshot/*actorcritic.RecurrentParams.Snapshot's
	// own "the source is never mutated" contract.
	Snapshot func(params P) P

	// NewTrainer constructs the EpochTrainer Round trains studentParams
	// with, choosing the persistent single-env or pooled-env constructor
	// the same way trainStudent always has (see its own doc comment).
	NewTrainer func(settings config.Settings, envs []rl.Environment, studentParams P) (EpochTrainer[P], error)

	// NewActor builds a DecisionActor for evaluating params.
	NewActor func(params P) (DecisionActor, error)
}

// PlainSeams trains and evaluates ordinary, non-recurrent
// ppo.ActorCriticParams - the Trainer's own independent policy/value
// bundle as of cRL-go v0.18.0 (see that type's own doc comment for why
// it's two disjoint *actorcritic.Params rather than one shared network).
// ActorCriticParams has no Snapshot of its own - Snapshot below
// snapshots each branch independently via *actorcritic.Params' own
// method, mirroring what a single combined Snapshot would have done.
// NewActor passes only the policy branch through to actorcritic.NewActor
// - action selection has never needed the value branch, so this is
// exactly as much information loss as evaluating/archiving ever
// tolerated before this split existed.
var PlainSeams = Seams[*ppo.ActorCriticParams]{
	Snapshot: func(params *ppo.ActorCriticParams) *ppo.ActorCriticParams {
		return &ppo.ActorCriticParams{Policy: params.Policy.Snapshot(), Value: params.Value.Snapshot()}
	},
	NewTrainer: func(settings config.Settings, envs []rl.Environment, studentParams *ppo.ActorCriticParams) (EpochTrainer[*ppo.ActorCriticParams], error) {
		if len(envs) == 1 {
			env := envs[0]
			persistentFactory := func(*rand.Rand) (rl.Environment, error) { return env, nil }
			return ppo.NewWithPersistentEnv(settings, persistentFactory, studentParams)
		}
		return ppo.NewWithPersistentEnvPool(settings, envs, studentParams)
	},
	NewActor: func(params *ppo.ActorCriticParams) (DecisionActor, error) {
		return actorcritic.NewActor(params.Policy)
	},
}

// RecurrentSeams trains and evaluates *actorcritic.RecurrentParams, via
// cRL-go's LSTM step-memory trainer/actor pair.
var RecurrentSeams = Seams[*actorcritic.RecurrentParams]{
	Snapshot: func(params *actorcritic.RecurrentParams) *actorcritic.RecurrentParams {
		return params.Snapshot()
	},
	NewTrainer: func(settings config.Settings, envs []rl.Environment, studentParams *actorcritic.RecurrentParams) (EpochTrainer[*actorcritic.RecurrentParams], error) {
		if len(envs) == 1 {
			env := envs[0]
			persistentFactory := func(*rand.Rand) (rl.Environment, error) { return env, nil }
			return ppo.NewRecurrentWithPersistentEnv(settings, reinforce.PersistentEnvFactory(persistentFactory), studentParams)
		}
		return ppo.NewRecurrentWithPersistentEnvPool(settings, envs, studentParams)
	},
	NewActor: func(params *actorcritic.RecurrentParams) (DecisionActor, error) {
		return actorcritic.NewRecurrentActor(params)
	},
}

// Config configures one leapfrog round. This is narrower than the
// Config sketched in docs/plans/03's own pseudocode: that sketch's
// EnvironmentID field is dropped here since Round never persists
// anything (see this package's doc comment) and so never needs it — the
// caller (docs/plans/04) already has its own -environment-id flag value
// for the lineage.Record it builds from Round's Result, and round-tripping
// the same string through Config/Result would be dead weight.
type Config[P RecurrentOrNot] struct {
	// Trainer holds the PPO hyperparameters used to keep training the
	// Student. Trainer.Epochs is ignored: EpochsPerGeneration below
	// controls how many epochs one round trains for, since a leapfrog
	// round is deliberately shorter than a whole training run's worth
	// of epochs. Trainer.Workers is likewise unused: Round always
	// drives env sequentially against one persistent instance (see
	// this package's own doc comment), matching how
	// ppo.NewWithPersistentEnv itself ignores Workers.
	//
	// Trainer.GridSize must still be set to a perfect square even
	// though env (not GridSize) determines the actual environment —
	// config.Settings.Validate enforces this regardless of which
	// environment a Trainer actually drives; 1 is a reasonable
	// placeholder when env isn't one of cRL-go's own grid-shaped toy
	// environments.
	Trainer config.Settings

	// EpochsPerGeneration is how many PPO epochs the Student trains for
	// before facing evaluation against the Teacher. Must be positive.
	EpochsPerGeneration int

	// EvalEpisodes is how many episodes each side (Teacher, then
	// Student) is evaluated over *on each environment*: with several
	// environments they evaluate concurrently, so the sample per side is
	// EvalEpisodes * len(envs) at the wall-clock cost of EvalEpisodes. Must
	// be positive.
	EvalEpisodes int

	// WinZScore, if > 0, requires the Student's mean advantage over the
	// Teacher to exceed that many standard errors of the paired
	// per-episode difference (episode j on environment i is the same task
	// for both sides when OnBeforeEvaluation pins them), on top of being
	// strictly positive. A win on a difference within noise is no evidence
	// of improvement: with tasks the policy has already saturated, the
	// unguarded rule promoted a coin flip (11 of 20 rounds). 1.645 is a
	// one-sided 95% test. 0 (the default) keeps the plain strict rule.
	WinZScore float32

	// MinWinMargin, if > 0, additionally requires the Student's mean
	// evaluation reward to beat the Teacher's by at least this much.
	MinWinMargin float32

	// StudentCandidates is how many Student candidates Round trains per
	// round (docs/plans/26 Phase 3 - Population-Based-Training-flavored
	// parallel search), each against its own slice of envs, promoting
	// whichever one both clears WinZScore against the Teacher and has
	// the largest mean advantage among those that do - see
	// betterCandidate. 0 or 1 (the default) is exactly today's single-
	// candidate behavior: Round takes a literal fast path at that value,
	// calling trainStudent directly with no splitting, extra goroutines,
	// or extra evaluation passes at all, so every existing caller's
	// resource and timing characteristics are completely unaffected by
	// this field merely existing. Round rejects StudentCandidates > 1
	// with len(envs) < StudentCandidates (a candidate with zero envs
	// could never train).
	StudentCandidates int

	// CandidateEntropyCoef, if non-empty and StudentCandidates > 1,
	// overrides Trainer.EntropyCoef per candidate index (wrapping if
	// there are more candidates than entries) - e.g. [0, 0.01, 0.02,
	// 0.05] for StudentCandidates: 4 varies only that one axis per
	// candidate, rather than several at once, so a given round's winning
	// margin stays attributable to one changed hyperparameter instead of
	// an unexplained combination. nil/empty (the default) trains every
	// candidate with Trainer's own EntropyCoef unchanged, varying only
	// which env slice and PPO rollout each one sees - still a real
	// search (different envs draw different tasks/outcomes), just not
	// one varying this specific knob.
	CandidateEntropyCoef []float32

	// CandidateSeeds, if non-empty and StudentCandidates > 1, overrides
	// which params candidate i clones from (wrapping if there are more
	// candidates than entries): candidate i trains
	// seams.Snapshot(CandidateSeeds[i % len(CandidateSeeds)]) instead of
	// a clone of teacherParams. A nil/empty slice (the default) clones
	// every candidate from teacherParams, exactly as before this field
	// existed. This package has no opinion on where a seed comes from -
	// docs/plans/26 Phase 4b's own cmd/rsi-train caller populates this
	// from its MAP-Elites archive, but nothing here knows that; a
	// caller could just as well seed from anywhere else entirely.
	// teacherParams remains what every candidate (seeded or not) is
	// evaluated against - only where a candidate started from changes,
	// never what it has to beat.
	CandidateSeeds []P

	// EvalGreedy makes evaluation act on each step's highest-probability
	// action instead of sampling from the policy. Off by default: the
	// policy that was trained is a stochastic one, and a greedy read of it
	// can be a different, much worse policy. Found live: at a state where
	// "goto" had 0.8 and "mine" 0.19, training (sampling) mined within a few
	// steps, while greedy evaluation chose goto for all 200 steps, scoring
	// -40 for the episode, so a Student that had learned fine looked
	// collapsed round after round. Greedy evaluation is only a fair
	// comparison for policies sharp enough that the top action is nearly
	// always the one sampled.
	EvalGreedy bool

	// EvalEpisodeLen caps the number of steps in one evaluation
	// episode, mirroring config.Settings.EpisodeLen's role during
	// training. Must be positive.
	EvalEpisodeLen int

	// OnEpoch, if set, is called after each Student-training epoch inside
	// Round (never during evaluation, which doesn't train) with that
	// epoch's own EpochStats and the Student's params as they stand right
	// after that epoch's update. Added per
	// docs/plans/04-training-entrypoint-and-observability.md's own
	// "Checkpoint interval" section, which flagged this as a needed
	// refinement once a real caller (cmd/rsi-train) wanted to save an
	// interim checkpoint and log progress partway through a round's
	// potentially-long Student-training phase, not only at Round's very
	// end. nil (the default) costs nothing extra — Round behaves exactly
	// as it did before this field existed.
	OnEpoch func(stats ppo.EpochStats, params P)
	// OnOptimizerState is called with the same epoch boundary as OnEpoch.
	// It is optional so callers remain compatible with trainers that predate
	// optimizer-state persistence.
	OnOptimizerState func(stats ppo.EpochStats, params P, state actorcritic.AdamState)

	// OnBeforeEvaluation, if set, is called exactly twice per Round:
	// once with EvalTeacher immediately before Teacher's evaluation
	// episodes begin, once with EvalStudent immediately before
	// Student's. Added so a caller whose env.Reset draws a per-episode
	// task at random (e.g. cmd/rsi-train's curriculum wiring) can pin
	// both sides to the identical sequence of sampled tasks for this
	// round's comparison — without it, Round's win condition (strictly
	// greater mean reward over EvalEpisodes, no margin) conflates "which
	// random tasks each side happened to draw" with actual skill
	// difference, especially once both sides' rewards are close. nil
	// (the default) costs nothing extra — Round behaves exactly as it
	// did before this field existed, drawing eval tasks from wherever
	// the shared per-env task rng naturally continues.
	OnBeforeEvaluation func(side EvalSide)

	// ResumeStudent, if set, is used as the Student's starting params
	// for this Round call instead of teacherParams.Snapshot() — a
	// caller resuming a mid-round interim checkpoint from an earlier,
	// interrupted attempt against this exact teacher (cmd/rsi-train's
	// own resumeState sidecar validates that precondition before ever
	// setting this). ResumeStudentStartEpoch is the first epoch number
	// OnEpoch/the trainer see (instead of 0), and cfg.EpochsPerGeneration
	// stays the round's *total* epoch budget, counted from epoch 0: a
	// resume at epoch 30 with a budget of 50 trains epochs 30-49, and a
	// resume at or past the budget trains nothing and goes straight to
	// evaluation. (It used to mean "epochs still to run", which silently
	// re-armed a full budget on every restart - a run restarted often
	// never reached its evaluation, found live at epoch 101 of a 50-epoch
	// round.) Both fields are the zero value (nil, 0) by default, which is
	// exactly today's unchanged from-a-teacher-clone behavior.
	//
	// A checkpoint only ever saves Params (weights), never Adam's own
	// per-parameter moment estimates — trainStudent always constructs a
	// fresh optimizer regardless of ResumeStudent, so this is a warm
	// start from good weights, not a byte-for-byte continuation of the
	// original optimizer state. That's the standard, well-understood
	// tradeoff of a weights-only checkpoint format, not a bug.
	//
	// Round does not clear these fields itself once used: cfg is passed
	// by value, so a caller that builds one Config and reuses it across
	// several Round calls (cmd/rsi-train's own round loop) must clear
	// them after the first call, or every later round would incorrectly
	// resume the same stale checkpoint instead of cloning from that
	// round's own (possibly different, if an earlier round won) teacher.
	ResumeStudent           P
	ResumeStudentStartEpoch int
	ResumeOptimizerState    *actorcritic.AdamState
	// OnOptimizerRestoreFailed, if set, is called instead of failing the
	// whole Round when ResumeOptimizerState is set but the trainer rejects
	// it (e.g. a saved moment vector's length no longer matches the
	// resumed params' shape). trainStudent then continues with the fresh
	// optimizer seams.NewTrainer already constructed, exactly as if
	// ResumeOptimizerState had been nil - losing only Adam's momentum
	// history, never the resumed weights themselves (ResumeStudent is
	// unaffected). nil (the default) also continues this way, silently;
	// this hook exists only so a caller can log/count the degradation.
	// Found live 2026-11-18: a Student-training params snapshot handed to
	// OnEpoch is trainer.Params()'s own live, still-mutating pointer (by
	// design - see its own doc comment), so a shutdown's final save can
	// capture params reflecting a further-run, partially-trained next
	// epoch while the separately-frozen OnOptimizerState snapshot still
	// reflects the last *completed* epoch only - a real, if narrow,
	// window for the two saved files to disagree. Treating that
	// disagreement as fatal turned one bad optimizer file into a
	// permanent crash loop, when a fresh optimizer is a safe, self-healing
	// fallback.
	OnOptimizerRestoreFailed func(err error)

	// OnRolloutCollected, if set, is called once for every freshly
	// collected trajectory within an epoch - well before that epoch's own
	// PPO update, let alone OnEpoch - letting a caller persist progress
	// within the epoch so a crash mid-epoch doesn't lose every trajectory
	// collected so far, only whichever one was in flight. Only the
	// recurrent trainer supports this today (see
	// ppo.RecurrentTrainer.SetRolloutProgress); trainStudent checks for
	// the capability via an unexported interface rather than failing a
	// plain-params Round over it, so this is silently ignored for P =
	// *actorcritic.Params. nil (the default) costs nothing extra.
	OnRolloutCollected func(epoch, index int, rollout *ppo.RecurrentRollout)
	// ResumeRollouts supplies ResumeStudentStartEpoch's own
	// already-collected trajectories (nil for any not yet collected) -
	// the other half of OnRolloutCollected, letting a caller that
	// persisted them before a crash skip re-collecting whatever an
	// earlier, interrupted attempt at this exact epoch had already
	// finished. Applies to the very first epoch trainStudent runs only
	// (ppo.RecurrentTrainer.ResumeRollouts is itself consumed exactly
	// once), and only if the trainer supports it - same capability check
	// as OnRolloutCollected. Caller-cleared, same convention as
	// ResumeStudent: cfg is passed by value, so reusing one Config across
	// several Round calls without clearing this would resupply a stale
	// epoch's rollouts to a later one that never asked for them.
	ResumeRollouts []*ppo.RecurrentRollout

	// OnUpdateProgress, if set, is called once after every minibatch Adam
	// update during an epoch's PPO-update phase (after rollout collection
	// finishes, before OnEpoch) - the update-phase counterpart to
	// OnRolloutCollected, letting a caller drive a live progress
	// indicator for the one phase per epoch that otherwise gives no sign
	// of how far along it is until the whole epoch returns. Only the
	// recurrent trainer supports this today (see
	// ppo.RecurrentTrainer.SetUpdateProgress), same capability check as
	// OnRolloutCollected - silently ignored for P = *actorcritic.Params.
	// nil (the default) costs nothing extra.
	OnUpdateProgress ppo.MinibatchProgress

	// OnEvalEpisode, if set, is called once for every evaluation episode
	// Round's single-candidate path (cfg.StudentCandidates <= 1) completes
	// during either the Teacher or Student evaluation phase, with that
	// side, the environment index, the episode index (0-based within
	// that environment's own Config.EvalEpisodes), and the result - the
	// evaluation-phase counterpart to OnRolloutCollected, letting a
	// caller persist progress so a crash partway through evaluation
	// doesn't force re-running every episode already collected. Found
	// live 2026-11-19: unlike training, evaluation had no resume at all,
	// so a round that kept getting interrupted mid-evaluation could
	// never make it past that phase even though training itself had
	// long since finished. Not called from roundWithCandidates
	// (cfg.StudentCandidates > 1) - see ResumeTeacherScores. nil (the
	// default) costs nothing extra.
	OnEvalEpisode func(side EvalSide, envIndex, episodeIndex int, result EpisodeResult)

	// ResumeTeacherScores and ResumeStudentScores, if non-nil, supply
	// already-completed evaluation episodes from an earlier, interrupted
	// attempt at this exact round - indexed the same way Round's own
	// returned [][]EpisodeResult is, by environment then episode (a nil
	// or short entry for env i means "nothing collected yet" or
	// "continue from here"; an entry longer than Config.EvalEpisodes is
	// truncated, so a changed EvalEpisodes between attempts can't panic
	// on a length mismatch against the other side). Round skips
	// re-running any episode already present and only collects the
	// remainder - the resume counterpart to OnEvalEpisode. Only read by
	// Round's single-candidate path, same restriction as OnEvalEpisode.
	// Both are the zero value (nil) by default, exactly today's "always
	// run every episode" behavior. Caller-cleared, same convention as
	// ResumeStudent: Round does not clear these itself, so reusing one
	// Config across several Round calls without clearing them would
	// resupply stale episodes to a later round that never asked for them.
	ResumeTeacherScores [][]EpisodeResult
	ResumeStudentScores [][]EpisodeResult
}

// rolloutResumeTrainer is implemented by a trainer that supports
// mid-epoch rollout persistence/resume (today, only
// ppo.RecurrentTrainer) - checked the same way optimizerStateTrainer is,
// so a trainer that doesn't support it (the plain, non-recurrent
// ppo.Trainer) is left alone rather than failing the round over it. See
// Config.OnRolloutCollected/ResumeRollouts.
type rolloutResumeTrainer interface {
	// fn's parameter must be ppo.RolloutCollected itself, not a
	// structurally-equal func literal: Go interface satisfaction requires
	// identical parameter types, and a named type is never identical to
	// an unnamed one even with the same underlying signature - writing
	// the literal here would make this interface un-satisfiable by
	// *ppo.RecurrentTrainer and silently disable the whole feature (the
	// type assertion below would just always report ok=false).
	SetRolloutProgress(fn ppo.RolloutCollected)
	ResumeRollouts(rollouts []*ppo.RecurrentRollout)
}

// updateProgressTrainer is implemented by a trainer that supports live
// PPO-update-phase progress reporting (today, only ppo.RecurrentTrainer)
// - same capability-check reasoning as rolloutResumeTrainer, and the
// same identical-named-type requirement on fn's parameter (see that
// interface's own doc comment). See Config.OnUpdateProgress.
type updateProgressTrainer interface {
	SetUpdateProgress(fn ppo.MinibatchProgress)
}

// EvalSide identifies which side of a leapfrog comparison
// Config.OnBeforeEvaluation is about to run evaluation episodes for.
type EvalSide int

const (
	EvalTeacher EvalSide = iota
	EvalStudent
)

// Validate reports whether cfg's own fields are usable. It does not
// validate cfg.Trainer — Round surfaces that separately, via
// ppo.NewWithPersistentEnv's own settings.Validate() call, so a
// Trainer-shaped error and a leapfrog-shaped error read distinctly to a
// caller instead of being merged into one.
func (cfg Config[P]) Validate() error {
	if cfg.EpochsPerGeneration <= 0 {
		return fmt.Errorf("leapfrog: epochs per generation must be positive, got %d", cfg.EpochsPerGeneration)
	}
	if cfg.EvalEpisodes <= 0 {
		return fmt.Errorf("leapfrog: eval episodes must be positive, got %d", cfg.EvalEpisodes)
	}
	if cfg.EvalEpisodeLen <= 0 {
		return fmt.Errorf("leapfrog: eval episode length must be positive, got %d", cfg.EvalEpisodeLen)
	}
	if cfg.WinZScore < 0 {
		return fmt.Errorf("leapfrog: win z-score must not be negative, got %v", cfg.WinZScore)
	}
	if cfg.MinWinMargin < 0 {
		return fmt.Errorf("leapfrog: min win margin must not be negative, got %v", cfg.MinWinMargin)
	}
	if cfg.StudentCandidates < 0 {
		return fmt.Errorf("leapfrog: student candidates must not be negative, got %d", cfg.StudentCandidates)
	}
	return nil
}

// Result is the outcome of one leapfrog round.
type Result[P RecurrentOrNot] struct {
	// StudentWon is true if the Student's mean evaluation reward
	// strictly exceeded the Teacher's (see docs/plans/03's "Win
	// condition" — no tie-breaking margin).
	StudentWon bool
	// TeacherReward and StudentReward are each side's mean reward
	// across Config.EvalEpisodes evaluation episodes.
	TeacherReward float32
	StudentReward float32
	// EvalEpisodes is how many episodes each side was evaluated over in
	// total (Config.EvalEpisodes * number of environments); TeacherStd and
	// StudentStd are each side's sample standard deviation of per-episode
	// reward; MeanDiff is the mean of the paired per-episode differences
	// (Student minus Teacher) and DiffStdErr its standard error - MeanDiff
	// within a couple of DiffStdErr of zero is noise, not a real gap.
	EvalEpisodes int
	TeacherStd   float32
	StudentStd   float32
	MeanDiff     float32
	DiffStdErr   float32
	// StudentParams is the Student's trained params. Only set when
	// StudentWon is true — a losing Student's params are discarded
	// rather than handed back, matching pkg/lineage's own convention of
	// never recording a generation that didn't win.
	StudentParams P
}

// Round runs one leapfrog round against envs: clones teacherParams into
// a Student (Snapshot — teacherParams itself is never mutated), continues
// training the clone for cfg.EpochsPerGeneration PPO epochs against envs
// (concurrently across all of them if len(envs) > 1 — see trainStudent),
// then evaluates both Teacher and Student — Teacher first, Student
// second, both against fresh envs[0].Reset episodes — over
// cfg.EvalEpisodes episodes each. Evaluation deliberately stays
// sequential against envs[0] only even when len(envs) > 1:
// cfg.EvalEpisodes is small relative to training rollout volume (see
// docs/plans/08-parallel-environments-and-scaling.md's own numbers), so
// parallelizing it isn't worth the added complexity this round.
//
// Evaluation samples each step's action from the policy
// (DecisionActor.ActWithInfo), the same stochastic policy training
// optimizes, unless cfg.EvalGreedy asks for the highest-probability
// action instead (see that field for why sampling is the default).
//
// seams selects which concrete params type P this call trains and
// evaluates — pass PlainSeams for *actorcritic.Params or RecurrentSeams
// for *actorcritic.RecurrentParams; see Seams's own doc comment.
func Round[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams P, cfg Config[P], seams Seams[P], rng *rand.Rand) (Result[P], error) {
	if len(envs) == 0 {
		return Result[P]{}, fmt.Errorf("leapfrog: at least one environment is required")
	}
	if teacherParams == nil {
		return Result[P]{}, fmt.Errorf("leapfrog: teacher params must not be nil")
	}
	if err := cfg.Validate(); err != nil {
		return Result[P]{}, err
	}
	if cfg.StudentCandidates > 1 {
		if len(envs) < cfg.StudentCandidates {
			return Result[P]{}, fmt.Errorf("leapfrog: %d student candidates need at least that many envs, got %d", cfg.StudentCandidates, len(envs))
		}
		return roundWithCandidates(ctx, envs, teacherParams, cfg, seams, rng)
	}

	studentParams, err := trainStudent(ctx, envs, teacherParams, cfg, seams)
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: training student: %w", err)
	}

	if cfg.OnBeforeEvaluation != nil {
		cfg.OnBeforeEvaluation(EvalTeacher)
	}
	teacherScores, err := evaluateAll(ctx, envs, teacherParams, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, cfg.ResumeTeacherScores, wrapOnEvalEpisode(cfg.OnEvalEpisode, EvalTeacher))
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: evaluating teacher: %w", err)
	}

	if cfg.OnBeforeEvaluation != nil {
		cfg.OnBeforeEvaluation(EvalStudent)
	}
	studentScores, err := evaluateAll(ctx, envs, studentParams, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, cfg.ResumeStudentScores, wrapOnEvalEpisode(cfg.OnEvalEpisode, EvalStudent))
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: evaluating student: %w", err)
	}

	return summarizeRound(teacherScores, studentScores, studentParams, cfg), nil
}

// wrapOnEvalEpisode adapts Config.OnEvalEpisode (which also takes which
// side is being evaluated) to evaluateAll's own, side-agnostic
// onEpisode callback shape, fixing side so each call site only has to
// say which evaluation phase it's in. Returns nil (not a no-op
// closure) when onEvalEpisode is nil, so evaluateAll's own nil check
// still short-circuits without the overhead of calling through an
// empty wrapper every episode.
func wrapOnEvalEpisode(onEvalEpisode func(side EvalSide, envIndex, episodeIndex int, result EpisodeResult), side EvalSide) func(envIndex, episodeIndex int, result EpisodeResult) {
	if onEvalEpisode == nil {
		return nil
	}
	return func(envIndex, episodeIndex int, result EpisodeResult) {
		onEvalEpisode(side, envIndex, episodeIndex, result)
	}
}

// Compare evaluates two already-trained params against each other under
// the same paired z-gate Round uses internally, without training
// either one further - for a caller that already has two trained
// candidates and wants to know whether one would legitimately beat the
// other as "the current teacher," not whether a freshly trained student
// would (docs/plans/26 Phase 4b's cross-check: an archive-exploration
// round's winning student, re-evaluated against the main teacher, to
// decide whether it's also earned a promotion into the main lineage).
// studentParams's identity, not a snapshot/clone of it, is what ends up
// in a won Result's StudentParams field, the same as summarizeRound
// gives Round's own callers.
func Compare[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams, studentParams P, cfg Config[P], seams Seams[P], rng *rand.Rand) (Result[P], error) {
	if len(envs) == 0 {
		return Result[P]{}, fmt.Errorf("leapfrog: at least one environment is required")
	}
	if teacherParams == nil || studentParams == nil {
		return Result[P]{}, fmt.Errorf("leapfrog: teacher and student params must not be nil")
	}
	if err := cfg.Validate(); err != nil {
		return Result[P]{}, err
	}

	if cfg.OnBeforeEvaluation != nil {
		cfg.OnBeforeEvaluation(EvalTeacher)
	}
	teacherScores, err := evaluateAll(ctx, envs, teacherParams, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, nil, nil)
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: evaluating teacher: %w", err)
	}

	if cfg.OnBeforeEvaluation != nil {
		cfg.OnBeforeEvaluation(EvalStudent)
	}
	studentScores, err := evaluateAll(ctx, envs, studentParams, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, nil, nil)
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: evaluating student: %w", err)
	}

	return summarizeRound(teacherScores, studentScores, studentParams, cfg), nil
}

// roundWithCandidates is Round's cfg.StudentCandidates > 1 path
// (docs/plans/26 Phase 3): train every candidate concurrently (each
// against its own disjoint slice of envs - training can't share an env
// between candidates, since each is a live, stateful bot session), then
// evaluate the Teacher once against the full env set and each candidate
// in turn against that same full env set (sequentially, one candidate
// at a time - training is done by this point, so there's no env
// contention evaluating candidates one after another, and
// cfg.OnBeforeEvaluation's per-side task pinning still compares every
// candidate against the identical task sequence the Teacher saw, the
// same guarantee Round's own single-candidate path gives). Returns
// whichever candidate's Result betterCandidate ranks highest.
func roundWithCandidates[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams P, cfg Config[P], seams Seams[P], rng *rand.Rand) (Result[P], error) {
	candidates, err := trainCandidates(ctx, envs, teacherParams, cfg, seams)
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: training %d student candidates: %w", cfg.StudentCandidates, err)
	}

	if cfg.OnBeforeEvaluation != nil {
		cfg.OnBeforeEvaluation(EvalTeacher)
	}
	teacherScores, err := evaluateAll(ctx, envs, teacherParams, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, nil, nil)
	if err != nil {
		return Result[P]{}, fmt.Errorf("leapfrog: evaluating teacher: %w", err)
	}

	var best Result[P]
	haveBest := false
	for i, candidate := range candidates {
		if cfg.OnBeforeEvaluation != nil {
			cfg.OnBeforeEvaluation(EvalStudent)
		}
		candidateScores, err := evaluateAll(ctx, envs, candidate, cfg.EvalEpisodes, cfg.EvalEpisodeLen, cfg.EvalGreedy, seams, rng, nil, nil)
		if err != nil {
			return Result[P]{}, fmt.Errorf("leapfrog: evaluating student candidate %d: %w", i, err)
		}
		result := summarizeRound(teacherScores, candidateScores, candidate, cfg)
		if !haveBest || betterCandidate(result, best) {
			best, haveBest = result, true
		}
	}
	return best, nil
}

// betterCandidate reports whether a should replace b as
// roundWithCandidates' running best candidate: a winning candidate
// always beats a losing one regardless of margin (matching Round's own
// single-candidate semantics, where clearing the z-gate is the only
// thing that matters for promotion), and among candidates that agree on
// StudentWon, the larger mean advantage wins. That second rule only
// ever decides which Result gets returned when none clear the gate -
// summarizeRound already leaves StudentParams nil on a loss, same as
// Round's own single-candidate path, so an all-loss round reports that
// same "no promotion, no params" shape either way, just now attributing
// TeacherReward/StudentReward/MeanDiff to whichever candidate came
// closest.
func betterCandidate[P RecurrentOrNot](a, b Result[P]) bool {
	if a.StudentWon != b.StudentWon {
		return a.StudentWon
	}
	return a.MeanDiff > b.MeanDiff
}

// trainCandidates trains cfg.StudentCandidates students concurrently,
// each against its own disjoint slice of envs (see splitEnvs), its own
// EntropyCoef override if cfg.CandidateEntropyCoef is set, and its own
// starting clone (teacherParams, or cfg.CandidateSeeds[i] if that's
// set - see its own doc comment). Only ever called from
// roundWithCandidates (cfg.StudentCandidates > 1), so its own
// concurrency/splitting is never exercised at the default.
//
// Only candidate 0 (always teacherParams-seeded - see CandidateSeeds'
// own doc comment) keeps cfg's single-lineage hooks (OnEpoch,
// OnOptimizerState, OnOptimizerRestoreFailed, OnRolloutCollected) and
// resume fields (ResumeStudent, ResumeStudentStartEpoch,
// ResumeOptimizerState, ResumeRollouts); every other candidate has them
// cleared. candidateCfg is a shallow copy of cfg, so without this,
// every candidate's goroutine would call the exact same closures and
// race on whatever shared state a caller's OnEpoch/OnOptimizerState
// captures - found live 2026-11-19: cmd/rsi-train's own closures mutate
// shared progress/latestParams/deadEpochs bookkeeping and submit
// interim-checkpoint writes to one shared interimDir, so candidates'
// epoch completions were stomping each other's checkpoint and
// dead-network-health state - a saved checkpoint could end up pairing
// one candidate's params with another's optimizer state, and one
// candidate's rough epoch could trip the whole round's dead-network
// abort for all of them. Clearing these fields for candidates 1..N-1
// restores single-lineage semantics: a restart's saved progress is
// always candidate 0's own, and the other candidates simply retrain
// from their seed after a restart instead of resuming - the same
// already-accepted checkpoint-interval granularity tradeoff as today,
// not corruption.
func trainCandidates[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams P, cfg Config[P], seams Seams[P]) ([]P, error) {
	slices := splitEnvs(envs, cfg.StudentCandidates)
	candidates := make([]P, len(slices))
	errs := make([]error, len(slices))

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	for i, envSlice := range slices {
		wg.Add(1)
		go func(i int, envSlice []rl.Environment) {
			defer wg.Done()
			candidateCfg := cfg
			if i != 0 {
				var zero P
				candidateCfg.OnEpoch = nil
				candidateCfg.OnOptimizerState = nil
				candidateCfg.OnOptimizerRestoreFailed = nil
				candidateCfg.OnRolloutCollected = nil
				candidateCfg.ResumeRollouts = nil
				candidateCfg.OnUpdateProgress = nil
				candidateCfg.ResumeStudent = zero
				candidateCfg.ResumeStudentStartEpoch = 0
				candidateCfg.ResumeOptimizerState = nil
			}
			if len(cfg.CandidateEntropyCoef) > 0 {
				candidateCfg.Trainer.EntropyCoef = cfg.CandidateEntropyCoef[i%len(cfg.CandidateEntropyCoef)]
			}
			seed := teacherParams
			if len(cfg.CandidateSeeds) > 0 {
				seed = cfg.CandidateSeeds[i%len(cfg.CandidateSeeds)]
			}
			candidates[i], errs[i] = trainStudent(ctx, envSlice, seed, candidateCfg, seams)
			if errs[i] != nil {
				cancel()
			}
		}(i, envSlice)
	}
	wg.Wait()

	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return candidates, nil
}

// splitEnvs divides envs into n roughly-equal, disjoint, non-empty
// slices, in order (the first len(envs)%n slices absorb one extra
// element each) - callers must ensure len(envs) >= n first (Round
// itself rejects that combination before trainCandidates is ever
// reached), since a candidate with zero envs could never train.
func splitEnvs(envs []rl.Environment, n int) [][]rl.Environment {
	slices := make([][]rl.Environment, n)
	base := len(envs) / n
	remainder := len(envs) % n
	start := 0
	for i := 0; i < n; i++ {
		size := base
		if i < remainder {
			size++
		}
		slices[i] = envs[start : start+size]
		start += size
	}
	return slices
}

// trainStudent clones teacherParams and trains the clone for
// cfg.EpochsPerGeneration PPO epochs against envs. A single environment
// (len(envs) == 1) is driven exactly as before this package supported
// more than one — a persistent-env trainer, sequential rollout
// collection — so single-environment callers see zero behavioral
// change. Multiple environments (len(envs) > 1) are driven concurrently
// via a pooled-env trainer, one real bot session per goroutine for the
// pool's entire lifetime (see seams.NewTrainer's underlying constructor
// for why concurrency is bounded to len(envs) rather than
// cfg.Trainer.Workers). Either way, every env is reused as a persistent
// environment (Reset between episodes, never rebuilt), matching
// rlenv.Environment's own "long-lived" contract — a live bot session is
// far too expensive to reconnect per episode.
func trainStudent[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams P, cfg Config[P], seams Seams[P]) (P, error) {
	var zero P
	studentParams := seams.Snapshot(teacherParams)
	startEpoch := 0
	if cfg.ResumeStudent != nil {
		studentParams = cfg.ResumeStudent
		startEpoch = cfg.ResumeStudentStartEpoch
	}

	trainer, err := seams.NewTrainer(cfg.Trainer, envs, studentParams)
	if err != nil {
		return zero, fmt.Errorf("constructing trainer: %w", err)
	}
	if cfg.ResumeOptimizerState != nil {
		if restorer, ok := trainer.(optimizerStateTrainer); ok {
			if err := restorer.RestoreOptimizerState(*cfg.ResumeOptimizerState); err != nil {
				if cfg.OnOptimizerRestoreFailed != nil {
					cfg.OnOptimizerRestoreFailed(fmt.Errorf("restoring optimizer state: %w", err))
				}
			}
		}
	}
	if resumer, ok := trainer.(rolloutResumeTrainer); ok {
		if cfg.OnRolloutCollected != nil {
			resumer.SetRolloutProgress(cfg.OnRolloutCollected)
		}
		if cfg.ResumeRollouts != nil {
			resumer.ResumeRollouts(cfg.ResumeRollouts)
		}
	}
	if progressor, ok := trainer.(updateProgressTrainer); ok && cfg.OnUpdateProgress != nil {
		progressor.SetUpdateProgress(cfg.OnUpdateProgress)
	}

	for epoch := startEpoch; epoch < cfg.EpochsPerGeneration; epoch++ {
		stats, err := trainer.RunEpoch(ctx, epoch)
		if err != nil {
			return zero, fmt.Errorf("epoch %d: %w", epoch, err)
		}
		if cfg.OnEpoch != nil {
			cfg.OnEpoch(stats, trainer.Params())
		}
		if cfg.OnOptimizerState != nil {
			if provider, ok := trainer.(optimizerStateTrainer); ok {
				cfg.OnOptimizerState(stats, trainer.Params(), provider.OptimizerState())
			}
		}
	}

	return trainer.Params(), nil
}

// TrainStudent clones teacherParams and trains the clone for the configured
// number of epochs without running either side of leapfrog evaluation. It is
// the reusable training half of Round for callers that impose their own
// synchronization/evaluation policy, such as an architecture competition.
// The existing Round path continues to call the private implementation and is
// behaviorally unchanged.
func TrainStudent[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, teacherParams P, cfg Config[P], seams Seams[P]) (P, error) {
	if len(envs) == 0 {
		var zero P
		return zero, fmt.Errorf("leapfrog: at least one environment is required")
	}
	if teacherParams == nil {
		var zero P
		return zero, fmt.Errorf("leapfrog: teacher params must not be nil")
	}
	if err := cfg.Validate(); err != nil {
		var zero P
		return zero, err
	}
	return trainStudent(ctx, envs, teacherParams, cfg, seams)
}

// evaluate runs episodes episodes of at most episodeLen steps each
// against env using params, greedily (see Round's doc comment), and
// returns each episode's total reward in order. resumed supplies
// already-completed episodes from an earlier, interrupted attempt at
// this exact evaluation (nil or empty: start from episode 0, exactly
// as before this parameter existed) - truncated to episodes if longer,
// so a resume cache left over from a larger Config.EvalEpisodes can't
// desync evaluateAll's per-environment lengths. Every episode beyond
// len(resumed) is freshly collected and reported to onEpisode (nil:
// no-op) as it completes, so a caller can persist it for next time.
func evaluate[P RecurrentOrNot](ctx context.Context, env rl.Environment, params P, episodes, episodeLen int, greedy bool, seams Seams[P], rng *rand.Rand, resumed []EpisodeResult, onEpisode func(episodeIndex int, result EpisodeResult)) ([]EpisodeResult, error) {
	actor, err := seams.NewActor(params)
	if err != nil {
		return nil, fmt.Errorf("building actor: %w", err)
	}
	if len(resumed) > episodes {
		resumed = resumed[:episodes]
	}

	results := make([]EpisodeResult, 0, episodes)
	results = append(results, resumed...)
	for idx := len(results); idx < episodes; idx++ {
		result, err := evaluateEpisode(ctx, env, actor, episodeLen, greedy, rng)
		if err != nil {
			return nil, err
		}
		results = append(results, result)
		if onEpisode != nil {
			onEpisode(idx, result)
		}
	}
	return results, nil
}

// evaluateAll runs evaluate on every environment concurrently (each on its
// own goroutine and its own rng, so nothing is shared but the read-only
// params) and returns each environment's per-episode results, indexed by
// environment. A single environment runs inline, exactly as before.
// resumed, if non-nil, supplies already-completed episodes per
// environment (indexed the same way the return value is; a missing or
// short entry is simply treated as "nothing yet" / "continue from
// here" - see evaluate's own doc comment). onEpisode, if non-nil, is
// called as episode envIndex/episodeIndex completes, letting a caller
// persist evaluation progress the same way Config.OnRolloutCollected
// does for training.
func evaluateAll[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, params P, episodes, episodeLen int, greedy bool, seams Seams[P], rng *rand.Rand, resumed [][]EpisodeResult, onEpisode func(envIndex, episodeIndex int, result EpisodeResult)) ([][]EpisodeResult, error) {
	rngs := make([]*rand.Rand, len(envs))
	for i := range envs {
		rngs[i] = rand.New(rand.NewPCG(rng.Uint64(), uint64(i)))
	}
	resumedFor := func(i int) []EpisodeResult {
		if i < len(resumed) {
			return resumed[i]
		}
		return nil
	}
	onEpisodeFor := func(i int) func(int, EpisodeResult) {
		if onEpisode == nil {
			return nil
		}
		return func(episodeIndex int, result EpisodeResult) { onEpisode(i, episodeIndex, result) }
	}
	scores := make([][]EpisodeResult, len(envs))
	if len(envs) == 1 {
		s, err := evaluate(ctx, envs[0], params, episodes, episodeLen, greedy, seams, rngs[0], resumedFor(0), onEpisodeFor(0))
		if err != nil {
			return nil, err
		}
		scores[0] = s
		return scores, nil
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	errs := make([]error, len(envs))
	var wg sync.WaitGroup
	for i := range envs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			scores[i], errs[i] = evaluate(ctx, envs[i], params, episodes, episodeLen, greedy, seams, rngs[i], resumedFor(i), onEpisodeFor(i))
			if errs[i] != nil {
				cancel()
			}
		}()
	}
	wg.Wait()

	// Report a real failure over the context.Canceled it caused in the others.
	var first error
	for _, err := range errs {
		if err != nil && (first == nil || errors.Is(first, context.Canceled)) {
			first = err
		}
	}
	if first != nil {
		return nil, first
	}
	return scores, nil
}

// Evaluate runs read-only policy evaluation over every supplied environment.
// It is the public counterpart to the evaluation phase used internally by
// Round, allowing callers such as the architecture competition to evaluate
// final policies after a shared training deadline without starting another
// Student-training round.
//
// The returned results are indexed by environment, then episode, matching
// evaluateAll's pairing and preserving the same concurrent environment
// behavior used by normal leapfrog evaluation.
func Evaluate[P RecurrentOrNot](ctx context.Context, envs []rl.Environment, params P, episodes, episodeLen int, greedy bool, seams Seams[P], rng *rand.Rand) ([][]EpisodeResult, error) {
	if len(envs) == 0 {
		return nil, fmt.Errorf("leapfrog: at least one environment is required")
	}
	if params == nil {
		return nil, fmt.Errorf("leapfrog: policy params must not be nil")
	}
	if episodes <= 0 || episodeLen <= 0 {
		return nil, fmt.Errorf("leapfrog: evaluation episodes and episode length must be positive")
	}
	if rng == nil {
		return nil, fmt.Errorf("leapfrog: evaluation rng must not be nil")
	}
	return evaluateAll(ctx, envs, params, episodes, episodeLen, greedy, seams, rng, nil, nil)
}

// summarizeRound turns both sides' per-environment episode results into
// the round's Result: means, spread, the paired difference statistics, and
// the win decision (decideWinner's strict rule, then Config.MinWinMargin
// and Config.WinZScore if set). Episode j on environment i is treated as
// the same task for both sides. Only each EpisodeResult's Reward feeds the
// comparison - Task/TerminationReason exist for the competition's
// evaluation record (see EvaluationSummary in pkg/competition), which
// Round's Teacher/Student comparison has no use for.
func summarizeRound[P RecurrentOrNot](teacher, student [][]EpisodeResult, studentParams P, cfg Config[P]) Result[P] {
	var t, s, diffs []float64
	for i := range teacher {
		for j := range teacher[i] {
			t = append(t, float64(teacher[i][j].Reward))
			s = append(s, float64(student[i][j].Reward))
			diffs = append(diffs, float64(student[i][j].Reward)-float64(teacher[i][j].Reward))
		}
	}
	meanT, stdT := meanStd(t)
	meanS, stdS := meanStd(s)
	meanD, stdD := meanStd(diffs)
	var se float64
	if len(diffs) > 1 {
		se = stdD / math.Sqrt(float64(len(diffs)))
	}

	result := decideWinner(float32(meanT), float32(meanS), studentParams)
	result.EvalEpisodes = len(t)
	result.TeacherStd, result.StudentStd = float32(stdT), float32(stdS)
	result.MeanDiff, result.DiffStdErr = float32(meanD), float32(se)

	if result.StudentWon {
		beatsMargin := cfg.MinWinMargin <= 0 || float32(meanS-meanT) >= cfg.MinWinMargin
		beatsNoise := cfg.WinZScore <= 0 || meanD > float64(cfg.WinZScore)*se
		if !beatsMargin || !beatsNoise {
			result.StudentWon = false
			var zero P
			result.StudentParams = zero
		}
	}
	return result
}

// meanStd returns the mean and sample standard deviation of xs (0 for
// fewer than two values).
func meanStd(xs []float64) (mean, std float64) {
	if len(xs) == 0 {
		return 0, 0
	}
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	if len(xs) < 2 {
		return mean, 0
	}
	var ss float64
	for _, x := range xs {
		ss += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(ss / float64(len(xs)-1))
}

// EpisodeResult is one evaluation episode's outcome: the total reward
// Round's Teacher/Student comparison has always used, plus the task label
// and termination reason an evaluation record (pkg/competition's
// EvaluationSummary) needs to explain *why* that reward happened, per
// episode, without reverse-engineering it from the reward's magnitude
// alone (see docs/plans/21-training-competition-framework.md's evaluation
// record extension).
type EpisodeResult struct {
	// Reward is the episode's total accumulated reward.
	Reward float32
	// Task is the task label active for this episode (e.g. "goto",
	// "mine", "chain_place"), from an EpisodeTaskReporter environment, or
	// "" if the environment doesn't implement one.
	Task string
	// TerminationReason explains how the episode ended: an
	// EpisodeDoneReasoner environment's own reason if the episode ended
	// via Step returning Done=true (e.g. "arrived", "died",
	// "unspecified_done" if the environment reports Done without a
	// reason), "timeout" if the episode instead ran every step of
	// episodeLen without ever seeing Done=true, or "" if the environment
	// doesn't implement EpisodeDoneReasoner.
	TerminationReason string
}

// EpisodeTaskReporter is implemented by an rl.Environment that can name the
// task label active for the episode that just ran - optional, mirroring
// EpisodeDoneReasoner: an environment that doesn't implement it leaves
// EpisodeResult.Task empty rather than failing evaluation over it.
type EpisodeTaskReporter interface {
	CurrentTask() string
}

// EpisodeDoneReasoner is implemented by an rl.Environment that can explain
// why its most recent Step returning Done=true ended - optional, and
// deliberately named differently from doneReasonReporter precedents
// elsewhere in this codebase (e.g. cmd/rsi-train's own, mirrored) only
// because Go doesn't let an unexported interface in one package be
// satisfied by checking across package boundaries by name; the method
// signature is what actually has to match.
type EpisodeDoneReasoner interface {
	DoneReason() string
}

// evaluateEpisode runs one evaluation episode and returns its EpisodeResult,
// mirroring cRL-go/pkg/reinforce's own collectTrajectoryFromEnv mask-lookup
// pattern (a type assertion to rl.ActionMasker, nil mask if env doesn't
// implement it) so this package behaves identically to training rollouts
// with respect to action masking. actor is already a concrete DecisionActor
// by the time this is called, so this needs no type parameter of its own —
// Reset is called once at episode start (see DecisionActor's own doc
// comment for why).
func evaluateEpisode(ctx context.Context, env rl.Environment, actor DecisionActor, episodeLen int, greedy bool, rng *rand.Rand) (EpisodeResult, error) {
	actor.Reset()
	observation, err := env.Reset(ctx)
	if err != nil {
		return EpisodeResult{}, fmt.Errorf("resetting environment: %w", err)
	}

	task := ""
	if reporter, ok := env.(EpisodeTaskReporter); ok {
		task = reporter.CurrentTask()
	}

	var totalReward float32
	terminationReason := "timeout"
	for range episodeLen {
		var mask []bool
		if masker, ok := env.(rl.ActionMasker); ok {
			mask = masker.ActionMask()
		}

		decision, err := actor.ActWithInfo(observation, mask, rng)
		if err != nil {
			return EpisodeResult{}, fmt.Errorf("deciding action: %w", err)
		}

		result, err := env.Step(ctx, evalAction(decision, greedy))
		if err != nil {
			return EpisodeResult{}, fmt.Errorf("stepping environment: %w", err)
		}
		totalReward += result.Reward
		observation = result.Observation
		if result.Done {
			terminationReason = "unspecified_done"
			if reporter, ok := env.(EpisodeDoneReasoner); ok {
				if reason := reporter.DoneReason(); reason != "" {
					terminationReason = reason
				}
			}
			break
		}
	}
	return EpisodeResult{Reward: totalReward, Task: task, TerminationReason: terminationReason}, nil
}

// evalAction is the action an evaluation step takes: the sampled one, or with
// greedy the highest-probability one.
func evalAction(decision rl.Decision, greedy bool) rl.Action {
	if greedy {
		return greedyAction(decision.Probabilities)
	}
	return decision.Action
}

// greedyAction returns the index of the highest probability in probs,
// breaking ties toward the lowest index. Used instead of sampling so
// evaluation compares each side's best judgment rather than exploration
// noise (see Round's doc comment).
func greedyAction(probs []float32) rl.Action {
	best := 0
	for i, p := range probs {
		if p > probs[best] {
			best = i
		}
	}
	return rl.Action(best)
}

// decideWinner applies Round's win condition (studentReward strictly
// greater than teacherReward, no tie-breaking margin — see
// docs/plans/03's "Win condition") and omits studentParams from the
// returned Result when the Student didn't win.
func decideWinner[P RecurrentOrNot](teacherReward, studentReward float32, studentParams P) Result[P] {
	result := Result[P]{TeacherReward: teacherReward, StudentReward: studentReward}
	if studentReward > teacherReward {
		result.StudentWon = true
		result.StudentParams = studentParams
	}
	return result
}
