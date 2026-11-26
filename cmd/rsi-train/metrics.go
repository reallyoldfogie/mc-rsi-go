// Prometheus instrumentation for rsi-train, so a training run's progress
// is visible to anyone watching a Grafana dashboard (see
// monitoring/README.md), not only to whoever launched the process and is
// tailing its log. See docs/glossary.md's "Metrics" section for what
// each of these means in plain language, and monitoring/grafana's
// provisioned dashboard for how they're graphed.
//
// Metrics are process-global (package-level, via promauto) rather than
// threaded through run()/leapfrog.Round's own parameters — this file is
// the only one that touches them, and every other call site just calls
// the small record*/observe* helpers below, so nothing else in this
// command needs to know Prometheus exists.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/http/pprof"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"

	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/nethealth"
)

// evaluationInProgress is true from the first OnBeforeEvaluation call of a
// round (see markEvaluationInProgress) until that round's leapfrog.Round
// call returns. instrumentedEnvironment.Reset fires for every episode on
// the shared connected environments regardless of whether leapfrog.Round is
// currently training or evaluating, but rsi_epoch_trajectories_started is
// specifically meant to track training rollout collection toward
// rsi_epoch_rollout_size — without this gate, each round's Teacher+Student
// evaluation episodes (EvalEpisodes * len(envs) each, entirely unrelated to
// RolloutSize) also incremented it after the last training epoch's own
// reset, pushing the "epoch progress" bar past 100% during evaluation.
// Found live 2026-10-03: a round ending showed the round-progress bar at
// 100% and the epoch-progress bar at 147%.
var evaluationInProgress atomic.Bool

// markEvaluationInProgress wraps a leapfrog.Config.OnBeforeEvaluation
// callback to set evaluationInProgress before running it. The caller is
// responsible for clearing the flag once leapfrog.Round returns (it has no
// "evaluation ended" hook of its own to clear it from inside).
func markEvaluationInProgress(onBeforeEvaluation func(leapfrog.EvalSide)) func(leapfrog.EvalSide) {
	return func(side leapfrog.EvalSide) {
		setEvaluationInProgress(true)
		if onBeforeEvaluation != nil {
			onBeforeEvaluation(side)
		}
	}
}

// setEvaluationInProgress updates evaluationInProgress and its exported
// Prometheus mirror together, so the two can never drift - every write to
// evaluationInProgress goes through this instead of calling Store
// directly. Backs the Grafana "Process" panel's train/eval sub-label
// (monitoring/grafana/dashboards/rsi-training.json), added 2026-11-19.
func setEvaluationInProgress(v bool) {
	evaluationInProgress.Store(v)
	if v {
		metricEvaluationInProgress.Set(1)
		setStage(stageEvaluating)
	} else {
		metricEvaluationInProgress.Set(0)
		// Whatever comes next is always a fresh epoch's collection -
		// leapfrog.Round has no "evaluation just ended, training about
		// to resume" hook of its own to call setStage from directly
		// (same reason setEvaluationInProgress(false) itself is called
		// here rather than from inside leapfrog - see its own doc
		// comment).
		setStage(stageTrainingCollection)
	}
}

// trainingStage is rsi_stage's value space - see metricStage's own Help
// for what each code means and why evaluation has no update code of its
// own.
type trainingStage int

const (
	stageTrainingCollection trainingStage = 0
	stageTrainingUpdate     trainingStage = 1
	stageEvaluating         trainingStage = 2
)

func setStage(s trainingStage) {
	metricStage.Set(float64(s))
	// Fire-and-forget, same reasoning as instrumentedEnvironment.Reset's
	// own task-label update: a spectating aid (phase_bossbar.go), never
	// worth blocking this call over - every one of setStage's own
	// callers is itself in cRL-go/leapfrog's own hot training path.
	if taskScoreboardRCON != nil {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := updatePhaseBossBar(ctx, taskScoreboardRCON, s); err != nil {
				log.Printf("phase-bossbar: updating for stage %d: %v", s, err)
			}
		}()
	}
}

// epochTrajectoriesStarted/epochRolloutSizeTarget mirror
// metricEpochTrajectoriesStarted/metricEpochRolloutSize as plain,
// read-back-able counters - a Prometheus Gauge has no way to read its
// own current value back, which recordTrajectoryStarted needs to detect
// the single increment that reaches the epoch's target. Both are
// process-global like the Gauges they mirror (see this file's own doc
// comment on why metrics are package-level), so every write to one of
// the exported pair goes through the matching helper below instead of
// touching the Gauge directly, to keep the two from drifting apart.
var (
	epochTrajectoriesStarted atomic.Int64
	epochRolloutSizeTarget   atomic.Int64

	epochCollectionDoneAtMu sync.Mutex
	epochCollectionDoneAt   time.Time
)

// setEpochRolloutSizeTarget mirrors metricEpochRolloutSize.Set - call
// together, always, so recordTrajectoryStarted's target comparison
// always matches what the dashboard is actually showing as the
// denominator.
func setEpochRolloutSizeTarget(n float64) {
	metricEpochRolloutSize.Set(n)
	epochRolloutSizeTarget.Store(int64(n))
}

// resetEpochTiming clears the per-epoch collection-done timestamp and
// both plain counters - call at every one of metricEpochTrajectoriesStarted
// .Set(0)'s own call sites (epoch start, round start, and process
// start), immediately before that epoch's rollout collection actually
// begins.
func resetEpochTiming() {
	metricEpochTrajectoriesStarted.Set(0)
	epochTrajectoriesStarted.Store(0)
	epochCollectionDoneAtMu.Lock()
	epochCollectionDoneAt = time.Time{}
	epochCollectionDoneAtMu.Unlock()
	setStage(stageTrainingCollection)
}

// recordTrajectoryStarted increments both the exported gauge and its
// plain mirror, and - the one time per epoch this epoch's count first
// reaches its target - records when collection finished and flips
// rsi_stage to the PPO update. Called from
// instrumentedEnvironment.Reset in place of
// metricEpochTrajectoriesStarted.Inc() directly; instrumentedEnvironment
// 's own per-environment mutex does not serialize this across the up to
// 16 environments calling it concurrently, so the target comparison
// uses atomic.Int64.Add's own return value (the count this particular
// call produced) rather than a separate Load that could race with
// another goroutine's Add in between.
func recordTrajectoryStarted() {
	metricEpochTrajectoriesStarted.Inc()
	n := epochTrajectoriesStarted.Add(1)
	if target := epochRolloutSizeTarget.Load(); target > 0 && n == target {
		epochCollectionDoneAtMu.Lock()
		epochCollectionDoneAt = time.Now()
		epochCollectionDoneAtMu.Unlock()
		setStage(stageTrainingUpdate)
	}
}

// recordEpochTimingSplit observes rsi_epoch_collection_duration_seconds
// /rsi_epoch_update_duration_seconds for one completed epoch, given its
// start (the lastEpochEnd OnEpoch is about to overwrite) and overall
// duration (thisEpochDuration, already computed by the caller the same
// way rsi_epoch_duration_seconds itself is). Falls back to crediting
// the whole epoch to collection if collection's own completion was never
// recorded this epoch - defensive only: config.Settings.Validate already
// rejects a non-positive RolloutSize, so epochRolloutSizeTarget should
// always eventually be reached in practice.
func recordEpochTimingSplit(epochStart time.Time, thisEpochDuration float64) {
	epochCollectionDoneAtMu.Lock()
	doneAt := epochCollectionDoneAt
	epochCollectionDoneAtMu.Unlock()

	collectionDuration := thisEpochDuration
	if !doneAt.IsZero() {
		collectionDuration = doneAt.Sub(epochStart).Seconds()
		collectionDuration = max(0, min(collectionDuration, thisEpochDuration))
	}
	metricEpochCollectionDurationSeconds.Observe(collectionDuration)
	metricEpochUpdateDurationSeconds.Observe(thisEpochDuration - collectionDuration)
}

var (
	metricNetworkActiveUnits = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "rsi_network_active_units_fraction",
		Help: "Fraction of a policy hidden layer's ReLU units that fire for at least one probe observation, by layer (1 or 2). A dead unit never recovers; 0 in layer 2 means the network is dead.",
	}, []string{"layer"})

	metricPolicyLogitStd = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_policy_logit_std",
		Help: "Mean standard deviation of the policy's output logits across probe observations. 0 means the policy is the same in every state (a dead network).",
	})

	metricPolicyEntropy = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_policy_entropy",
		Help: "Mean Shannon entropy (nats) of softmax(logits) across probe observations - how uncertain the action distribution actually is. Falls as the policy sharpens; near 0 means it's effectively deterministic for every probe (softmax saturation).",
	})

	metricNetworkUnitCorrelation = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "rsi_network_unit_correlation",
		Help: "Mean absolute pairwise Pearson correlation between a hidden layer's unit activations across probe observations, by layer (1 or 2). A capacity-direction proxy, not a dead-unit check: high means many units behave near-identically (redundant, unused headroom - growing hidden_size would likely just add more redundancy); low means units are already doing mutually distinct work (closer to actually capacity-constrained). See docs/plans/12's 'Diagnosing a training plateau' section.",
	}, []string{"layer"})

	metricBestReturnAllTime = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_best_return_alltime",
		Help: "The best Student-training epoch average return ever seen in this run (checkpoint.Metadata.BestReturn) - persisted across restarts, rounds, AND promotions (it is carried forward in rec.Metadata, never reset). A value that stays flat across many rounds despite continued training is one signal (not proof on its own) that the architecture, not optimization, may be the ceiling - see docs/plans/12's 'Diagnosing a training plateau' section.",
	})

	metricGeneration = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_generation",
		Help: "Current Teacher generation number (increases by one each time a Student beats its Teacher and is promoted).",
	})

	metricCurrentRound = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_current_round",
		Help: "The round number currently in progress (1-indexed).",
	})

	metricCurrentEpoch = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_current_epoch",
		Help: "The Student-training epoch currently in progress within rsi_current_round (0-indexed). Reset to -1 at the start of each round, before its first epoch completes. With -student-candidates > 1, this tracks candidate 0 (always the Teacher-cloned one) only - see pkg/leapfrog's trainCandidates for why the other candidates don't report here.",
	})

	metricEpochRolloutSize = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_rollout_size",
		Help: "Target trajectory count for the epoch currently in progress (cRL-go's config.Settings.RolloutSize, times -student-candidates when > 1 - see rsi_epoch_trajectories_started's own help for why) - the denominator for rsi_epoch_trajectories_started / rsi_epoch_rollout_size as an in-progress-epoch completion percentage. Set once at startup; doesn't change mid-run.",
	})

	metricEpochsPerGeneration = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epochs_per_generation",
		Help: "How many Student-training epochs make up one round (-epochs-per-generation) - the denominator for (rsi_current_epoch + 1) / rsi_epochs_per_generation as a round-progress percentage (how far through its epoch budget the current round is, distinct from rsi_epoch_rollout_size's within-epoch progress). Set once at startup; doesn't change mid-run.",
	})

	metricEpochTrajectoriesStarted = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_trajectories_started",
		Help: "Trajectories (episodes) started so far toward the current epoch's rsi_epoch_rollout_size target. Reset to 0 whenever rsi_current_epoch advances to a new epoch - there is no mid-epoch callback in cRL-go to hook directly, so this is inferred from instrumentedEnvironment.Reset, which already fires once per trajectory in real time regardless of which cRL-go collection function is driving it. With -student-candidates > 1, every candidate's own envs increment this same process-wide gauge concurrently (instrumentedEnvironment wraps every env up front, before pkg/leapfrog splits them across candidates), so it reflects the whole candidate pool's combined progress, not any one candidate's - rsi_epoch_rollout_size is scaled by -student-candidates to match.",
	})

	// Buckets are scaled for one epoch (rsi_epoch_rollout_size trajectories
	// collected, then one minibatch-Adam pass over them), not a whole round
	// like metricRoundDurationSeconds - deliberately distinct, smaller
	// buckets. Measured as wall-clock time between consecutive OnEpoch
	// callback firings (see run()/runRecurrentRounds's own lastEpochEnd),
	// so the very first epoch of a round is timed from the round's own
	// start, not from whatever the prior round's last epoch happened to be.
	metricEpochDurationSeconds = promauto.NewHistogram(prometheus.HistogramOpts{
		Name:    "rsi_epoch_duration_seconds",
		Help:    "Wall-clock duration of each completed Student-training epoch (rsi_epoch_rollout_size trajectories collected plus the PPO update over them) - rsi_round_duration_seconds divided roughly by rsi_epochs_per_generation, but measured directly rather than inferred, since task-mix variance across an epoch's trajectories (see rsi_episode_length_steps) means epochs are not actually uniform in length.",
		Buckets: []float64{10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200},
	})

	// metricEpochCollectionDurationSeconds/metricEpochUpdateDurationSeconds
	// split rsi_epoch_duration_seconds into its two phases - added
	// 2026-11-23 after a live CPU profile and a manually-timed epoch
	// found the PPO update (not collection) was the majority of epoch
	// wall time even after cRL-go v0.17.2's parallel update, and there
	// was no standing metric to see that trend over time instead of
	// re-measuring it by hand. See recordEpochTimingSplit's own doc
	// comment for how the split point is inferred without any cRL-go
	// callback to hook directly (none exists mid-epoch - see
	// metricEpochTrajectoriesStarted's own Help).
	metricEpochCollectionDurationSeconds = promauto.NewHistogram(prometheus.HistogramOpts{
		Name:    "rsi_epoch_collection_duration_seconds",
		Help:    "Wall-clock duration of just the rollout-collection portion of each completed Student-training epoch - rsi_epoch_duration_seconds minus this is the PPO-update-plus-bookkeeping portion, rsi_epoch_update_duration_seconds. Inferred from when rsi_epoch_trajectories_started first reaches rsi_epoch_rollout_size within the epoch - see recordEpochTimingSplit. Same buckets as rsi_epoch_duration_seconds for easy visual comparison.",
		Buckets: []float64{10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200},
	})

	metricEpochUpdateDurationSeconds = promauto.NewHistogram(prometheus.HistogramOpts{
		Name:    "rsi_epoch_update_duration_seconds",
		Help:    "Wall-clock duration of the PPO-update-plus-per-epoch-bookkeeping portion of each completed Student-training epoch (rsi_epoch_duration_seconds minus rsi_epoch_collection_duration_seconds) - includes the interim checkpoint save and other OnEpoch-callback bookkeeping alongside the actual PPO update itself, since both happen after collection finishes and before OnEpoch returns, with no finer timing boundary between the two. Same buckets as rsi_epoch_duration_seconds for easy visual comparison.",
		Buckets: []float64{10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200},
	})

	metricParallelEnvs = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_parallel_envs",
		Help: "The number of parallel bot sessions currently connected. Can change mid-run via POST /config/parallel-envs, applied at the next round boundary.",
	})

	metricRoundsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_rounds_total",
		Help: "Completed leapfrog rounds, by outcome.",
	}, []string{"outcome"}) // "won" (Student beat Teacher) | "lost" (Teacher held)

	metricRoundDurationSeconds = promauto.NewHistogram(prometheus.HistogramOpts{
		Name:    "rsi_round_duration_seconds",
		Help:    "Wall-clock duration of each completed leapfrog round.",
		Buckets: []float64{60, 300, 600, 1200, 1800, 3600, 5400, 7200, 10800, 14400},
	})

	// metricRoundDurationSecondsLifetimeTotal is rsi_round_duration_seconds'
	// own _sum, reconstructed across restarts (see lifetimeMetricsState's
	// own doc comment for why this needs a parallel Gauge rather than
	// seeding the Histogram itself). Divide by sum(rsi_rounds_total) - also
	// restart-surviving - for the lifetime average round duration.
	metricRoundDurationSecondsLifetimeTotal = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_round_duration_seconds_lifetime_total",
		Help: "Cumulative wall-clock seconds spent across every completed leapfrog round, this run's full lifetime (restart-surviving - see cmd/rsi-train/lifetimemetrics.go). Divide by sum(rsi_rounds_total) for the lifetime average round duration.",
	})

	// metricEpochDurationSecondsLifetimeTotal is the same idea as
	// metricRoundDurationSecondsLifetimeTotal, for epochs - divide by
	// rsi_epochs_total for the lifetime average epoch duration.
	metricEpochDurationSecondsLifetimeTotal = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_duration_seconds_lifetime_total",
		Help: "Cumulative wall-clock seconds spent across every completed Student-training epoch, this run's full lifetime (restart-surviving - see cmd/rsi-train/lifetimemetrics.go). Divide by rsi_epochs_total for the lifetime average epoch duration.",
	})

	metricTeacherReward = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_teacher_reward",
		Help: "Teacher's mean evaluation reward in the most recently completed round.",
	})

	metricStudentReward = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_student_reward",
		Help: "Student's mean evaluation reward in the most recently completed round.",
	})

	metricEvalEpisodes = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_eval_episodes",
		Help: "Evaluation episodes per side (Teacher and Student each) in the most recently completed round, summed over every environment.",
	})

	metricEvalRewardStd = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "rsi_eval_reward_std",
		Help: "Sample standard deviation of per-episode evaluation reward in the most recently completed round, by side.",
	}, []string{"side"}) // "teacher" | "student"

	metricEvalPairedDiff = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_eval_paired_diff",
		Help: "Mean paired per-episode evaluation reward difference (Student minus Teacher, same task on each side) in the most recently completed round.",
	})

	metricEvalPairedDiffStdErr = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_eval_paired_diff_stderr",
		Help: "Standard error of rsi_eval_paired_diff. A difference within a couple of these of zero is noise, not a real gap between the two policies.",
	})

	metricEvalPairedDiffZ = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_eval_paired_diff_zscore",
		Help: "rsi_eval_paired_diff divided by rsi_eval_paired_diff_stderr (0 when the standard error is 0): how many standard errors the Student's advantage is. Compare with rsi_eval_win_zscore_threshold.",
	})

	metricRewardTimePenalty = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_reward_time_penalty",
		Help: "The per-step time penalty this run's reward uses (-time-penalty, or rlenv's 0.01 default). Returns from runs with different values aren't comparable.",
	})

	metricEvalWinZThreshold = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_eval_win_zscore_threshold",
		Help: "The -win-z-score this run promotes at: a Student must beat the Teacher by at least this many standard errors (0 = plain strictly-greater rule).",
	})

	metricEvaluationInProgress = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_evaluation_in_progress",
		Help: "1 while the current round is running its Teacher/Student evaluation episodes, 0 while it's training (or between rounds). Mirrors the in-process evaluationInProgress flag - see setEvaluationInProgress. Only meaningful while rsi-train is actually up (up{job=...} == 1); a dead process can't update this, so the Grafana 'Process' panel masks it on scrape failure rather than trusting a stale last value.",
	})

	// metricStage is rsi_evaluation_in_progress's finer-grained sibling,
	// added 2026-11-23 - see setStage's own doc comment for the three
	// codes and why evaluation has no update sub-stage of its own.
	metricStage = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_stage",
		Help: "Numeric code for what the process is currently doing: 0 = training rollout collection, 1 = the PPO update (plus per-epoch checkpoint/bookkeeping - see rsi_epoch_update_duration_seconds' own Help), 2 = running a round's Teacher/Student evaluation episodes (pure scoring rollouts, no gradient step, so no update sub-stage). The Grafana 'Current stage' panel maps these to labels via value mappings rather than reading the raw number. Only meaningful while rsi-train is actually up (up{job=...} == 1) - same scrape-failure caveat as rsi_evaluation_in_progress.",
	})

	metricEpochAvgReturn = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_avg_return",
		Help: "Average rollout return of the most recently completed Student-training epoch.",
	})

	metricEpochPolicyLoss = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_policy_loss",
		Help: "Mean clipped PPO policy loss across real replayed rollout steps in the most recently completed epoch, averaged over PPO passes.",
	})

	metricEpochValueLoss = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_value_loss",
		Help: "Mean value loss (including the configured value coefficient) across real replayed rollout steps in the most recently completed epoch, averaged over PPO passes.",
	})

	metricEpochEntropy = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_entropy",
		Help: "Mean policy entropy in nats across real replayed rollout steps in the most recently completed epoch.",
	})

	metricEpochAdvantageMean = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_advantage_mean",
		Help: "Mean raw GAE advantage before batch normalization for the most recently completed epoch.",
	})

	metricEpochAdvantageStd = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_advantage_std",
		Help: "Standard deviation of raw GAE advantages before batch normalization for the most recently completed epoch.",
	})

	metricEpochAdvantageMin = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_advantage_min",
		Help: "Minimum raw GAE advantage before batch normalization for the most recently completed epoch.",
	})

	metricEpochAdvantageMax = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_advantage_max",
		Help: "Maximum raw GAE advantage before batch normalization for the most recently completed epoch.",
	})

	metricEpochGradientNorm = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_gradient_norm",
		Help: "Mean L2 norm of the sample-count-averaged gradient before configured clipping across Adam updates in the most recently completed epoch.",
	})

	metricEpochAppliedGradientNorm = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_applied_gradient_norm",
		Help: "Mean L2 norm of the sample-count-averaged gradient after configured clipping across Adam updates in the most recently completed epoch.",
	})

	metricEpochPolicyGradientNorm = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_policy_gradient_norm",
		Help: "Mean L2 norm of policy-plus-entropy objective gradients after real-timestep averaging, before clipping, across Adam updates in the most recently completed epoch.",
	})

	metricEpochValueGradientNorm = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_epoch_value_gradient_norm",
		Help: "Mean L2 norm of value objective gradients after real-timestep averaging, before clipping, across Adam updates in the most recently completed epoch.",
	})

	metricEpochsTotal = promauto.NewCounter(prometheus.CounterOpts{
		Name: "rsi_epochs_total",
		Help: "Total Student-training epochs completed across every round so far.",
	})

	metricEpochSamplesTotal = promauto.NewCounter(prometheus.CounterOpts{
		Name: "rsi_epoch_samples_total",
		Help: "Total rollout steps (samples) consumed by Student training across every epoch so far — rate() of this is the training throughput.",
	})

	metricGradientUpdatesTotal = promauto.NewCounter(prometheus.CounterOpts{
		Name: "rsi_gradient_updates_total",
		Help: "Total gradient-update steps applied during Student training.",
	})

	metricEpisodesTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_episodes_total",
		Help: "Completed training episodes, by task and outcome.",
	}, []string{"task", "outcome"}) // outcome: success | failure | truncated

	metricEpisodeTerminationsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_episode_terminations_total",
		Help: "Episode endings by task, termination reason, and phase. Reasons from mc-agent include mine, craft, goto, chain, reward, stuck_timeout, step_timeout, and collector_truncation.",
	}, []string{"task", "reason", "phase"})

	metricEpisodesStartedTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_episodes_started_total",
		Help: "Training episodes successfully started, by task.",
	}, []string{"task"})

	metricEpisodeStepsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_episode_steps_total",
		Help: "Environment steps taken during training episodes, by task.",
	}, []string{"task"})

	// reason is "connection_lost" when instrumentedEnvironment.connectionLost
	// (set by reconnectingEnvironment, see its own doc comment) says this
	// agent's own connection was the cause, "other" for everything else
	// (a real environment error - a container operation timing out, a bad
	// action, an rlenv bug). A connection_lost failure very often gets
	// reconnected and retried successfully right after being counted here
	// (see reconnectingEnvironment.recoverFromDisconnect) - these two
	// counters record every failed ATTEMPT, not every failed episode/step,
	// so a non-zero connection_lost count does not by itself mean training
	// actually lost ground.
	metricResetFailuresTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_reset_failures_total",
		Help: "Failed attempts to reset (start a new episode on) an environment, by task and reason (connection_lost vs other). instrumentedEnvironment.Reset retries up to resetRetries+1 times internally, so one troublesome reset can account for several of these before it either succeeds or gives up.",
	}, []string{"task", "reason"})

	metricStepErrorsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_step_errors_total",
		Help: "Failed attempts to take one in-episode step, by task and reason (connection_lost vs other). Unlike Reset, instrumentedEnvironment.Step does not retry internally - each one is a single failed call, immediately returned.",
	}, []string{"task", "reason"})

	// Buckets are scaled for a single environment step (network round-trip
	// plus in-game action time, e.g. a mine/craft tick wait), not a whole
	// round like metricRoundDurationSeconds - deliberately distinct from
	// its buckets. Observed regardless of error (see Step): a step that
	// fails slowly, like a stuck retry loop waiting on a missing
	// ingredient or an unresponsive container, is exactly what this metric
	// exists to surface.
	metricActionsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_actions_total",
		Help: "Environment steps by the action the policy chose, by task. With rsi_step_duration_seconds this shows where an episode's steps go: most steps of a policy still learning a sequence are instant no-ops (Mine before the block is in view, GoToTarget after arriving, Wait), not slow ones.",
	}, []string{"task", "action"}) // action: wait | goto | mine | craft

	metricActionMaskTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_action_mask_total",
		Help: "Action-mask observations presented to the policy, by task, action, legality, and phase. Compare this with rsi_actions_total to distinguish an unavailable Mine action from a policy choosing Wait despite Mine being legal.",
	}, []string{"task", "action", "legal", "phase"})

	metricStepDurationSeconds = promauto.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "rsi_step_duration_seconds",
		Help:    "Wall-clock duration of each environment step, by task.",
		Buckets: []float64{0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30},
	}, []string{"task"})

	// Buckets are Fibonacci-ish rather than evenly spaced: most episodes
	// (see docs/plans/13's step-budget investigation) finish in the
	// single-to-low-double digits even for the longest chain tasks, so
	// resolution matters most there, with just enough buckets near the
	// active step caps (100 for a training episode, 200 for an evaluation
	// one - see the phase label below) to see how much truncated mass piles
	// up at each.
	metricEpisodeLengthSteps = promauto.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "rsi_episode_length_steps",
		Help:    "How many environment steps an episode actually ran before ending, by task, outcome, and phase (\"training\" | \"eval\" - a training episode's step cap is whatever -trainer-config's episode_len says (300 for this run, not the library default of 100), an evaluation one's is 200, so mixing them without this label made a success/truncated episode well past 100 look impossible when it's actually just from evaluation; see -eval-episode-len). truncated episodes land at (or just under) the active step cap almost by definition - what this metric actually reveals is where success/failure episodes fall relative to that cap: a tail hugging the cap means some near-misses might finish with a slightly larger budget; a tail that's short, with truncation making up the rest, means the episodes that don't finish are stuck early rather than merely short on room. See docs/plans/13's step-budget investigation. Buckets widened to 500 2026-11-16 (chain_mine truncation-stage investigation): the old top bucket of 200 predated this run's 300-step training cap, so every truncated episode landed in the +Inf bucket indistinguishably - unable to tell a cap of 205 from one of 300 apart, or show whether a bumped step budget (e.g. to 400-500) would actually resolve them.",
		Buckets: []float64{1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 100, 130, 160, 200, 250, 300, 350, 400, 450, 500},
	}, []string{"task", "outcome", "phase"})

	// metricTaskEpisodesTotal is only ever incremented when -curriculum-config
	// is set (see recordTaskSelection) — without a curriculum, rsi-train has
	// no hook into per-episode task selection at all (Reset is called deep
	// inside cRL-go's own rollout/evaluate loops, not by this command), so
	// this metric simply never appears rather than reporting a misleading
	// single-task 100%.
	metricTaskEpisodesTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_task_episodes_total",
		Help: "Episodes posed by the curriculum, by task type. Only emitted when -curriculum-config is set.",
	}, []string{"task"}) // "goto" | "mine" | "craft" | "mine_far" | "craft_far" | "chain_gather" | "chain_table" | "chain_place" | "chain_use"

	// Buried-search diagnostics (docs/plans/21-buried-mining-success.md Phase 0).
	// Only incremented when the wrapped env implements buriedSearchReporter
	// (mc-agent rlenv.Environment) and BuriedSearchStats reports active=true.
	metricBuriedSearchEpisodesTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_buried_search_episodes_total",
		Help: "Completed buried-search episodes (mine_buried / chain_mine ore phase), by whether ore was ever LOS-visible and by outcome.",
	}, []string{"task", "ever_visible", "outcome"})
	metricBuriedQuadrantsExplored = promauto.NewHistogramVec(prometheus.HistogramOpts{
		Name:    "rsi_buried_quadrants_explored",
		Help:    "How many of the four buried-search exploration quadrants were marked before the episode ended.",
		Buckets: []float64{0, 1, 2, 3, 4},
	}, []string{"task", "outcome"})

	// metricChainTruncationStage only fires for a truncated episode whose
	// wrapped env implements chainProgressReporter and reports active=true
	// (chain_mine and the other chain_* tasks). stage is the furthest
	// chainState milestone reached: "none" | "got_log" | "got_planks" |
	// "got_table" | "table_placed" | "goal_crafted" — lets a rising
	// chain_mine truncated rate be told apart as a step-budget problem
	// (stage stays late, e.g. "goal_crafted", meaning only the ore search
	// ran out of time) vs. a behavior regression (stage clusters early).
	metricChainTruncationStage = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_chain_truncation_stage_total",
		Help: "Truncated chain episodes (chain_mine etc.), by the furthest chain milestone reached before the episode ran out of steps.",
	}, []string{"task", "stage"})

	// metricCurriculumTaskWeight is the effective curriculum.Pool.TaskWeights
	// value Select is currently drawing from, by task - not curriculum.json's
	// own static value, which plrChainWeights (docs/plans/26 Phase 1) may
	// have scaled up for a chain_* task this round. Set once per round, right
	// alongside curriculumPool.TaskWeights itself, so a human watching the
	// dashboard can see *when* and *by how much* PLR diverged from the
	// operator-configured floor, instead of this being a silent adjustment
	// only inferable from its downstream effect on task mix.
	metricCurriculumTaskWeight = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "rsi_curriculum_task_weight",
		Help: "The task-selection weight currently in effect for a task kind, including any Prioritized Level Replay adjustment on top of curriculum.json's own static value (see rsi_episodes_total for the outcome mix driving that adjustment).",
	}, []string{"task"})

	// metricCurriculumChainSearchRadius is docs/plans/26 Phase 2's own
	// observability requirement: adjustChainSearchRadius's current value,
	// so an automatic bump is as visible as the 2026-11-17 manual one
	// would have been from reading curriculum.json's own git history.
	metricCurriculumChainSearchRadius = promauto.NewGauge(prometheus.GaugeOpts{
		Name: "rsi_curriculum_chain_search_radius",
		Help: "curriculum.Pool.ChainSearchRadius's current value, including any automatic Phase 2 (docs/plans/26) growth above curriculum.json's own static value.",
	})

	// metricArchiveCellBestReturn is docs/plans/26 Phase 4's own
	// observability requirement for the MAP-Elites archive
	// (pkg/archive, cmd/rsi-train/archive_cells.go): the best eval
	// reward recorded for each behavior-descriptor cell, so a human can
	// see which cells have ever been filled and how they compare -
	// archiveCellID's own doc comment explains what a cell ID like
	// "gather=1,other=0" means.
	metricArchiveCellBestReturn = promauto.NewGaugeVec(prometheus.GaugeOpts{
		Name: "rsi_archive_cell_best_return",
		Help: "The best eval reward recorded so far for a MAP-Elites archive cell (docs/plans/26 Phase 4), by cell ID.",
	}, []string{"cell"})

	// metricArchiveExploreRoundsTotal is docs/plans/26 Phase 4b's own
	// observability - deliberately separate from rsi_rounds_total,
	// since an exploreArchive round trains against a sampled archive
	// cell, not the main teacher/student lineage, and must never be
	// confused with (or inflate/deflate) that lineage's own win/loss
	// record.
	metricArchiveExploreRoundsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "rsi_archive_explore_rounds_total",
		Help: "Completed Phase 4b archive-exploration rounds (trained against a sampled archive cell, not the main lineage), by outcome.",
	}, []string{"outcome"})

	// metricArchiveCrossCheckPromotionsTotal counts the rarer event: an
	// archive-exploration round's winner also beat the real main
	// teacher (leapfrog.Compare), earning a legitimate promotion into
	// the main lineage - see exploreArchive's own doc comment. Separate
	// from metricArchiveExploreRoundsTotal{outcome="won"}, which counts
	// every win against the sampled archived teacher regardless of
	// whether the cross-check against the main teacher also passed.
	metricArchiveCrossCheckPromotionsTotal = promauto.NewCounter(prometheus.CounterOpts{
		Name: "rsi_archive_cross_check_promotions_total",
		Help: "Main-lineage generations promoted via docs/plans/26 Phase 4b's cross-check (an archive-exploration round's winner also beating the main teacher), not via a normal round's own training.",
	})
)

// setCurriculumTaskWeightMetrics publishes weights (whatever
// curriculumPool.TaskWeights was just set to) to metricCurriculumTaskWeight,
// one gauge per task - called from main.go right after each round's PLR
// recomputation.
func setCurriculumTaskWeightMetrics(weights map[string]float64) {
	for task, weight := range weights {
		metricCurriculumTaskWeight.WithLabelValues(task).Set(weight)
	}
}

// recordEpochDiagnostics publishes the PPO objective, advantage, and
// optimizer signals returned by either the plain or recurrent trainer.
func recordEpochDiagnostics(stats ppo.EpochStats) {
	metricEpochPolicyLoss.Set(float64(stats.PolicyLoss))
	metricEpochValueLoss.Set(float64(stats.ValueLoss))
	metricEpochEntropy.Set(float64(stats.Entropy))
	metricEpochAdvantageMean.Set(float64(stats.AdvantageMean))
	metricEpochAdvantageStd.Set(float64(stats.AdvantageStd))
	metricEpochAdvantageMin.Set(float64(stats.AdvantageMin))
	metricEpochAdvantageMax.Set(float64(stats.AdvantageMax))
	metricEpochGradientNorm.Set(float64(stats.GradientNorm))
	metricEpochAppliedGradientNorm.Set(float64(stats.AppliedGradientNorm))
	metricEpochPolicyGradientNorm.Set(float64(stats.PolicyGradientNorm))
	metricEpochValueGradientNorm.Set(float64(stats.ValueGradientNorm))
}

// recordNetworkHealth publishes h. Labels its per-layer gauges "1", "2", ...
// in trunk order (see nethealth.Health.LayerActive), whatever the network's
// actual depth happens to be.
func recordNetworkHealth(h nethealth.Health) {
	for i, active := range h.LayerActive {
		metricNetworkActiveUnits.WithLabelValues(strconv.Itoa(i + 1)).Set(active)
	}
	metricPolicyLogitStd.Set(h.LogitStd)
	metricPolicyEntropy.Set(h.PolicyEntropy)
	for i, corr := range h.LayerCorrelation {
		metricNetworkUnitCorrelation.WithLabelValues(strconv.Itoa(i + 1)).Set(corr)
	}
}

// recordRoundEvaluation publishes a completed round's evaluation statistics
// (see leapfrog.Result): the two sides' mean rewards and spread, how many
// episodes each was evaluated on, and the paired difference with its
// standard error and z-score - the numbers the promotion decision actually
// rests on, so a dashboard can show whether a win was signal or noise.
func recordRoundEvaluation[P leapfrog.RecurrentOrNot](result leapfrog.Result[P]) {
	metricTeacherReward.Set(float64(result.TeacherReward))
	metricStudentReward.Set(float64(result.StudentReward))
	metricEvalEpisodes.Set(float64(result.EvalEpisodes))
	metricEvalRewardStd.WithLabelValues("teacher").Set(float64(result.TeacherStd))
	metricEvalRewardStd.WithLabelValues("student").Set(float64(result.StudentStd))
	metricEvalPairedDiff.Set(float64(result.MeanDiff))
	metricEvalPairedDiffStdErr.Set(float64(result.DiffStdErr))
	z := 0.0
	if result.DiffStdErr > 0 {
		z = float64(result.MeanDiff) / float64(result.DiffStdErr)
	}
	metricEvalPairedDiffZ.Set(z)
}

// startMetricsServer serves /metrics, exporter's POST /checkpoint/export,
// envCount's POST /config/parallel-envs, restart's POST
// /control/restart-at-epoch-boundary, and net/http/pprof's standard
// profiling endpoints (/debug/pprof/..., e.g.
// `go tool pprof 'http://host:PORT/debug/pprof/profile?seconds=30'` for a
// CPU profile of this exact live process - the reason these are wired in
// at all, rather than left to pprof's usual DefaultServeMux auto-register
// trick, is that this file already runs its own mux for /metrics) on addr
// in the background. Errors (e.g. the port is already taken) are logged,
// not fatal — this server going down is an observability problem, not a
// reason to stop an otherwise-healthy training run.
func startMetricsServer(addr string, exporter *checkpointExporter, envCount *envCountRequest, restart *restartRequest, agents *agentRegistry) {
	startMetricsServerWithGatherer(addr, exporter, envCount, restart, agents, prometheus.DefaultGatherer)
}

// startMetricsServerWithGatherer is the shared dashboard server setup with an
// explicit Prometheus gatherer. Competition mode supplies a Gatherers value
// containing both the existing trainer metrics and its run-scoped,
// competitor-labelled metrics; normal training continues to use the default
// registry through startMetricsServer above.
func startMetricsServerWithGatherer(addr string, exporter *checkpointExporter, envCount *envCountRequest, restart *restartRequest, agents *agentRegistry, gatherer prometheus.Gatherer) {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(gatherer, promhttp.HandlerOpts{}))
	if exporter != nil {
		mux.Handle("/checkpoint/export", exporter)
	}
	if envCount != nil {
		mux.Handle("/config/parallel-envs", envCount)
	}
	if restart != nil {
		mux.Handle("/control/restart-at-epoch-boundary", restart)
	}
	mux.Handle("/agents", agents)
	mux.HandleFunc("/agents/world", agents.worldStreamHandler)
	mux.HandleFunc("/dashboard", serveDashboardPage)
	mux.Handle("/icons/", serveItemIcons())
	mux.Handle("/vendor/", serveVendor())
	mux.HandleFunc("/debug/pprof/", pprof.Index)
	mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
	mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
	mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
	mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
	go func() {
		log.Printf("metrics: serving /metrics, POST /checkpoint/export, POST /config/parallel-envs, POST /control/restart-at-epoch-boundary, GET /agents, /agents/world, /dashboard, /icons/, /vendor/, and /debug/pprof/ on %s", addr)
		if err := http.ListenAndServe(addr, mux); err != nil {
			log.Printf("metrics: server error: %v", err)
		}
	}()
}

const episodeSuccessRewardThreshold float32 = 5

// instrumentedEnvironment records episode-level health and throughput while
// preserving optional action-mask support from the wrapped environment.
type instrumentedEnvironment struct {
	mu             sync.RWMutex
	env            rl.Environment
	health         models.HealthProvider
	task           string
	taskForEpisode func() string
	// goalForEpisode reports the current episode's actual success
	// condition in plain language ("mine dirt", "craft stick", "goto
	// (+5, +0, +0) from spawn", ...) for the dashboard's Goal stat -
	// taskForEpisode's own counterpart, naming WHAT the episode ends by
	// achieving rather than which task type it is. Always set alongside
	// taskForEpisode at every connectedEnvironment construction site
	// (main.go); nil only in a test fixture that doesn't care.
	goalForEpisode func() string
	// targetOffsetForEpisode reports this episode's rlenv.TaskOverride.
	// TargetOffset and whether it's meaningful at all (ok is false for a
	// plain mine/craft episode, which has no predetermined location - see
	// agentSnapshot.Target's own doc comment) — the dashboard's own
	// agentRegistry combines this with the bot's own Spawn (captured
	// separately, since this closure only knows the *offset*, not an
	// absolute position) to plot a target marker.
	targetOffsetForEpisode func() (offset [3]float64, ok bool)
	started                bool
	steps                  int // steps taken so far in the in-progress episode; see metricEpisodeLengthSteps

	// registry and index are the dashboard's agentRegistry and this env's
	// index within it (matching connected/envs — see agentRegistry's own
	// doc comment). registry is always non-nil (run always constructs one,
	// whether or not -metrics-addr ends up serving it), so these updates
	// never need a nil check.
	registry *agentRegistry
	index    int

	// connectionLost classifies a Reset/Step failure for
	// metricResetFailuresTotal/metricStepErrorsTotal's "reason" label. Set
	// by reconnectingEnvironment (cmd/rsi-train/reconnecting_env.go) to its
	// own connectionLost method - instrumentedEnvironment itself only
	// holds a health provider, not the live models.Agent a connection-loss
	// check needs, so this is the one piece of that distinction it borrows
	// from its wrapper rather than duplicating. nil wherever nothing wires
	// it up (a bare instrumentedEnvironment, as competition mode still
	// uses), in which case every failure reports "other".
	connectionLost func() bool

	// actionMask is the mask presented immediately before the next Step. The
	// PPO sampler asks for this through ActionMask before choosing its action;
	// retaining it lets Step attribute the chosen action to the mask that
	// actually governed that choice rather than re-reading state afterward.
	actionMask []bool

	evaluationActive      bool
	evaluationEpisodes    int
	evaluationCompletions int
}

// failureReason is metricResetFailuresTotal/metricStepErrorsTotal's
// "reason" label for whichever failure the caller just hit - see
// connectionLost's own doc comment for what it can and can't tell.
func (e *instrumentedEnvironment) failureReason() string {
	if e.connectionLost != nil && e.connectionLost() {
		return "connection_lost"
	}
	return "other"
}

func (e *instrumentedEnvironment) replaceAgentEnvironment(env rl.Environment, health models.HealthProvider, task func() string, goal func() string, target func() ([3]float64, bool)) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.env = env
	e.health = health
	e.taskForEpisode = task
	e.goalForEpisode = goal
	e.targetOffsetForEpisode = target
	e.started = false
	e.steps = 0
}

func (e *instrumentedEnvironment) beginCompetitionEvaluation() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.evaluationActive = true
	e.evaluationEpisodes = 0
	e.evaluationCompletions = 0
}

func (e *instrumentedEnvironment) endCompetitionEvaluation() float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	defer func() { e.evaluationActive = false }()
	if e.evaluationEpisodes == 0 {
		return 0
	}
	return float64(e.evaluationCompletions) / float64(e.evaluationEpisodes)
}

const respawnWaitTimeout = 15 * time.Second

func healthProviderForAgent(agent models.Agent) models.HealthProvider {
	health, _ := agent.(models.HealthProvider)
	return health
}

// waitForRespawn prevents Reset from racing mc-agent's asynchronous death
// handling. The death has already ended the episode and been scored; this
// only waits for the same live session to become usable before RCON setup
// commands are issued for the next episode.
func waitForRespawn(ctx context.Context, health models.HealthProvider) error {
	if health == nil {
		return nil
	}
	current, _, _, known := health.Health()
	if !known || current > 0 {
		return nil
	}

	waitCtx, cancel := context.WithTimeout(ctx, respawnWaitTimeout)
	defer cancel()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		current, _, _, known = health.Health()
		if known && current > 0 {
			return nil
		}
		select {
		case <-waitCtx.Done():
			return fmt.Errorf("waiting for agent respawn: %w", waitCtx.Err())
		case <-ticker.C:
		}
	}
}

func (e *instrumentedEnvironment) currentTask() string {
	if e.taskForEpisode != nil {
		if task := e.taskForEpisode(); task != "" {
			return task
		}
	}
	return e.task
}

func (e *instrumentedEnvironment) currentGoal() string {
	if e.goalForEpisode != nil {
		return e.goalForEpisode()
	}
	return ""
}

func (e *instrumentedEnvironment) currentTargetOffset() (offset [3]float64, ok bool) {
	if e.targetOffsetForEpisode != nil {
		return e.targetOffsetForEpisode()
	}
	return [3]float64{}, false
}

func (e *instrumentedEnvironment) ObservationSize() int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.env.ObservationSize()
}
func (e *instrumentedEnvironment) ActionSpace() int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.env.ActionSpace()
}

func (e *instrumentedEnvironment) ActionMask() []bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	if masker, ok := e.env.(rl.ActionMasker); ok {
		mask := masker.ActionMask()
		e.actionMask = append(e.actionMask[:0], mask...)
		return mask
	}
	e.actionMask = nil
	return nil
}

// SaveState/LoadState delegate the optional environment snapshot capability.
// The live Minecraft environment does not currently implement it, so callers
// record an unavailable state and recover by resetting safely. Test and other
// stateful environments can provide exact restoration without changing the
// rl.Environment interface.
func (e *instrumentedEnvironment) SaveState() (json.RawMessage, error) {
	stateful, ok := e.env.(statefulEnvironment)
	if !ok {
		return nil, fmt.Errorf("wrapped environment does not support snapshots")
	}
	return stateful.SaveState()
}

func (e *instrumentedEnvironment) LoadState(data json.RawMessage) error {
	stateful, ok := e.env.(statefulEnvironment)
	if !ok {
		return fmt.Errorf("wrapped environment does not support snapshots")
	}
	return stateful.LoadState(data)
}

// resetRetries bounds how many extra times instrumentedEnvironment.Reset
// retries after the wrapped environment's own Reset fails, before giving
// up and propagating the error. Distinct from rlenv.Environment.Reset's
// own internal retry (which retries the *same* already-selected episode
// task - useful for transient RCON/network hiccups): this retries with a
// *fresh* task draw instead, since rlenv calls Config.TaskSelector again
// on every new Reset attempt, and some failures are about that specific
// task rather than a transient glitch - retrying the identical task would
// just fail the same way again. Found live: a single bad terrain draw
// ("no walkable+reachable cell found near goto target ... within 4
// blocks") crashed the entire training process outright, taking down
// every -parallel-envs bot's progress with it - not because anything was
// actually broken, just because one of many possible random tasks
// happened to be unreachable this time.
const resetRetries = 5

// episodeLengthPhase is metricEpisodeLengthSteps' third label: whether the
// episode just recorded was part of training rollout collection or one of a
// round's Teacher/Student evaluation episodes, reusing evaluationInProgress
// (the same flag that gates rsi_epoch_trajectories_started). Training's
// step cap is 100, evaluation's is -eval-episode-len (default 200) - without
// this, a success/truncated episode past 100 looked impossible when it was
// actually just from evaluation.
func episodeLengthPhase() string {
	if evaluationInProgress.Load() {
		return "eval"
	}
	return "training"
}

// doneReasonReporter is the optional diagnostic extension implemented by
// mc-agent's rlenv.Environment. Keeping it optional preserves compatibility
// with test environments and other rl.Environment implementations.
type doneReasonReporter interface {
	DoneReason() string
}

// buriedSearchReporter is implemented by mc-agent rlenv.Environment
// (BuriedSearchStats). Optional so test fakes need not implement it.
type buriedSearchReporter interface {
	BuriedSearchStats() (active bool, everVisible bool, quadrantsExplored int)
}

// chainProgressReporter is implemented by mc-agent rlenv.Environment
// (ChainProgress). Optional so test fakes need not implement it.
type chainProgressReporter interface {
	ChainProgress() (active bool, stage string)
}

func environmentDoneReason(env rl.Environment) string {
	if reporter, ok := env.(doneReasonReporter); ok {
		if reason := reporter.DoneReason(); reason != "" {
			return reason
		}
	}
	return "unspecified_done"
}

// CurrentTask returns the task label for the episode currently in progress
// (the same label recorded on agentSnapshot.Task), exported so a caller
// outside this package - pkg/leapfrog's per-episode evaluation loop, via
// an optional interface it checks on the rl.Environment it was given - can
// record which task an evaluation episode ran without reaching into the
// dashboard registry.
func (e *instrumentedEnvironment) CurrentTask() string {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.currentTask()
}

// DoneReason returns the wrapped environment's own last Step(Done=true)
// reason, or "" if the wrapped environment doesn't report one or the most
// recently completed episode never saw Done=true (ran out of steps
// instead) - deliberately the raw, possibly-empty value rather than
// environmentDoneReason's "unspecified_done" fallback, so a caller can
// distinguish "ended with no reason given" from "never ended, timed out."
// Exported for the same reason as CurrentTask.
func (e *instrumentedEnvironment) DoneReason() string {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if reporter, ok := e.env.(doneReasonReporter); ok {
		return reporter.DoneReason()
	}
	return ""
}

func (e *instrumentedEnvironment) Reset(ctx context.Context) (rl.Observation, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.actionMask = nil
	task := e.currentTask()
	if e.started {
		metricEpisodesTotal.WithLabelValues(task, "truncated").Inc()
		recordTaskOutcome(task, "truncated")
		metricEpisodeLengthSteps.WithLabelValues(task, "truncated", episodeLengthPhase()).Observe(float64(e.steps))
		metricEpisodeTerminationsTotal.WithLabelValues(task, "collector_truncation", episodeLengthPhase()).Inc()
		if reporter, ok := e.env.(chainProgressReporter); ok {
			if active, stage := reporter.ChainProgress(); active {
				recordChainTruncationStage(task, stage)
			}
		}
		e.registry.updateEpisode(e.index, func(s *agentSnapshot) {
			s.LastOutcome = "truncated"
			s.LastTerminationReason = "collector_truncation"
		})
		e.steps = 0
	}
	var obs rl.Observation
	var err error
	if err := waitForRespawn(ctx, e.health); err != nil {
		return obs, err
	}
	for attempt := 0; attempt <= resetRetries; attempt++ {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return obs, ctxErr
		}
		obs, err = e.env.Reset(ctx)
		if err == nil {
			break
		}
		metricResetFailuresTotal.WithLabelValues(task, e.failureReason()).Inc()
		if attempt < resetRetries {
			log.Printf("instrumentedEnvironment: Reset attempt %d/%d failed (%v), retrying with a fresh task draw", attempt+1, resetRetries+1, err)
		}
	}
	if err != nil {
		e.started = false
		return obs, fmt.Errorf("resetting environment after %d attempts: %w", resetRetries+1, err)
	}
	// TaskSelector runs inside the wrapped environment's Reset. Read the
	// selected task again after Reset for the new episode's counters.
	task = e.currentTask()
	goal := e.currentGoal()
	targetOffset, hasTarget := e.currentTargetOffset()
	e.started = true
	metricEpisodesStartedTotal.WithLabelValues(task).Inc()
	if !evaluationInProgress.Load() {
		recordTrajectoryStarted()
	}
	var labelPlayerName string
	e.registry.updateEpisode(e.index, func(s *agentSnapshot) {
		s.Task = task
		s.Phase = episodeLengthPhase()
		s.Goal = goal
		s.LastAction = ""
		s.EpisodeStep = 0
		s.LastOutcome = ""
		// A new episode's Spawn is wherever the bot's position is next
		// polled, not its last episode's — re-arm the capture, and clear
		// the stale Target until Spawn (and this one) are recombined.
		s.needsSpawnCapture = true
		s.hasTarget = hasTarget
		s.targetOffset = targetOffset
		s.Target = nil
		labelPlayerName = s.Username
	})
	// Fire-and-forget: a spectating aid (see taskScoreboardRCON's own
	// doc comment, task_scoreboard.go), never worth blocking or failing
	// this Reset over. Its own context is independent of ctx (which may
	// already be past its useful life by the time this runs) and bounded
	// on its own, not tied to Reset's caller waiting on it.
	if taskScoreboardRCON != nil && task != "" {
		go func() {
			labelCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := updateTaskScoreboardLabel(labelCtx, taskScoreboardRCON, labelPlayerName, task); err != nil {
				log.Printf("task-scoreboard: updating %s's label to %q: %v", labelPlayerName, task, err)
			}
		}()
	}
	return obs, nil
}

func (e *instrumentedEnvironment) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	task := e.currentTask()
	phase := episodeLengthPhase()
	metricActionsTotal.WithLabelValues(task, actionName(action)).Inc()
	for i, legal := range e.actionMask {
		if i >= rlenv.NumActions {
			break
		}
		legalLabel := "false"
		if legal {
			legalLabel = "true"
		}
		metricActionMaskTotal.WithLabelValues(task, actionName(rl.Action(i)), legalLabel, phase).Inc()
	}
	e.actionMask = nil
	start := time.Now()
	result, err := e.env.Step(ctx, action)
	metricStepDurationSeconds.WithLabelValues(task).Observe(time.Since(start).Seconds())
	if err != nil {
		metricStepErrorsTotal.WithLabelValues(task, e.failureReason()).Inc()
		return result, err
	}
	metricEpisodeStepsTotal.WithLabelValues(task).Inc()
	e.steps++
	outcome := ""
	doneReason := ""
	if result.Done {
		doneReason = environmentDoneReason(e.env)
		outcome = "failure"
		if result.Reward >= episodeSuccessRewardThreshold {
			outcome = "success"
		}
		if e.evaluationActive {
			e.evaluationEpisodes++
			if outcome == "success" {
				e.evaluationCompletions++
			}
		}
		metricEpisodesTotal.WithLabelValues(task, outcome).Inc()
		recordTaskOutcome(task, outcome)
		metricEpisodeLengthSteps.WithLabelValues(task, outcome, episodeLengthPhase()).Observe(float64(e.steps))
		metricEpisodeTerminationsTotal.WithLabelValues(task, doneReason, episodeLengthPhase()).Inc()
		if reporter, ok := e.env.(buriedSearchReporter); ok {
			if active, everVisible, quadrants := reporter.BuriedSearchStats(); active {
				vis := "false"
				if everVisible {
					vis = "true"
				}
				metricBuriedSearchEpisodesTotal.WithLabelValues(task, vis, outcome).Inc()
				metricBuriedQuadrantsExplored.WithLabelValues(task, outcome).Observe(float64(quadrants))
			}
		}
		e.started = false
		e.steps = 0
	}
	e.registry.updateEpisode(e.index, func(s *agentSnapshot) {
		s.Task = task
		s.Phase = episodeLengthPhase()
		s.LastAction = actionName(action)
		s.EpisodeStep = e.steps
		if outcome != "" {
			s.LastOutcome = outcome
			s.LastTerminationReason = doneReason
		}
	})
	return result, nil
}

// defaultTimePenalty mirrors rlenv's built-in per-step penalty, which applies
// when Config.TimePenalty is 0 (see -time-penalty).
const defaultTimePenalty = 0.01

// effectiveTimePenalty is the penalty the reward actually uses for flag value
// v: 0 means rlenv's default.
func effectiveTimePenalty(v float64) float64 {
	if v <= 0 {
		return defaultTimePenalty
	}
	return v
}

// actionName is the metric label for one of rlenv's discrete actions.
// Delegates to rlenv.ActionName (mc-agent) rather than keeping an
// independent copy here — found live, 2026-11-14: this switch only ever
// named the original five actions and was never updated as rlenv's own
// action space grew to 21, so every one of the other sixteen silently
// reported as "unknown" in every rsi_action_mask_total series. rlenv's own
// table lives right next to the action constants it names, so it's the
// one that's actually kept in sync when a new action is added.
func actionName(action rl.Action) string {
	return rlenv.ActionName(action)
}

// taskEpisodeCounts mirrors metricTaskEpisodesTotal in plain Go state, so
// its current totals can be read back out and persisted (see
// snapshotTaskEpisodeCounts/lifetimeMetricsState) - promauto's CounterVec
// has no public "read all current values" API of its own, only Write (for
// a single label's protobuf wire form), so this is simpler than scraping
// that. Guarded by its own mutex since recordTaskSelection is called from
// every connected environment's own TaskSelector closure, concurrently.
var (
	taskEpisodeCountsMu sync.Mutex
	taskEpisodeCounts   = map[string]int{}
)

// recordTaskSelection increments metricTaskEpisodesTotal for name (an
// rlenvadapter.Task.Name() value, e.g. "mine_far" — see main.go's own
// TaskSelector closure, its only caller), and the same count in
// taskEpisodeCounts alongside it.
func recordTaskSelection(name string) {
	if name != "" && name != "unknown" {
		metricTaskEpisodesTotal.WithLabelValues(name).Inc()
		taskEpisodeCountsMu.Lock()
		taskEpisodeCounts[name]++
		taskEpisodeCountsMu.Unlock()
	}
}

// snapshotTaskEpisodeCounts returns a copy of taskEpisodeCounts' current
// totals, for persisting alongside the other lifetime metrics (see
// lifetimeMetricsState) - a copy so the caller can serialize it without
// holding the lock across a write.
func snapshotTaskEpisodeCounts() map[string]int {
	taskEpisodeCountsMu.Lock()
	defer taskEpisodeCountsMu.Unlock()
	out := make(map[string]int, len(taskEpisodeCounts))
	for k, v := range taskEpisodeCounts {
		out[k] = v
	}
	return out
}

// seedTaskEpisodeCounts pre-populates both taskEpisodeCounts and
// metricTaskEpisodesTotal from a persisted lifetimeMetricsState.
// TaskEpisodes - called once at startup, mirroring how
// loadRoundCounterState seeds metricRoundsTotal in main.go. A seed does
// not itself call recordTaskSelection (a real episode this process never
// posed), so it updates both the Prometheus counter and the local map
// directly rather than looping calls through that function.
func seedTaskEpisodeCounts(counts map[string]int) {
	taskEpisodeCountsMu.Lock()
	defer taskEpisodeCountsMu.Unlock()
	for name, n := range counts {
		taskEpisodeCounts[name] = n
		metricTaskEpisodesTotal.WithLabelValues(name).Add(float64(n))
	}
}

// chainTruncationStageCounts mirrors metricChainTruncationStage the same
// way taskEpisodeCounts mirrors metricTaskEpisodesTotal, and for the same
// reason: promauto's CounterVec has no public "read all current values"
// API, so this plain nested map (task -> stage -> count) is what
// snapshotChainTruncationStageCounts persists. Guarded by its own mutex
// since recordChainTruncationStage is called from every connected
// environment's instrumentedEnvironment.Reset, concurrently.
var (
	chainTruncationStageCountsMu sync.Mutex
	chainTruncationStageCounts   = map[string]map[string]int{}
)

// recordChainTruncationStage increments metricChainTruncationStage for
// (task, stage), and the same count in chainTruncationStageCounts
// alongside it. The caller (instrumentedEnvironment.Reset) already knows
// chainProgressReporter reported active=true, so there's no "" filtering
// here the way recordTaskSelection filters "unknown".
func recordChainTruncationStage(task, stage string) {
	metricChainTruncationStage.WithLabelValues(task, stage).Inc()
	chainTruncationStageCountsMu.Lock()
	if chainTruncationStageCounts[task] == nil {
		chainTruncationStageCounts[task] = map[string]int{}
	}
	chainTruncationStageCounts[task][stage]++
	chainTruncationStageCountsMu.Unlock()
}

// snapshotChainTruncationStageCounts returns a deep copy of
// chainTruncationStageCounts' current totals, for persisting alongside the
// other lifetime metrics (see lifetimeMetricsState) - a copy so the caller
// can serialize it without holding the lock across a write.
func snapshotChainTruncationStageCounts() map[string]map[string]int {
	chainTruncationStageCountsMu.Lock()
	defer chainTruncationStageCountsMu.Unlock()
	out := make(map[string]map[string]int, len(chainTruncationStageCounts))
	for task, stages := range chainTruncationStageCounts {
		inner := make(map[string]int, len(stages))
		for stage, n := range stages {
			inner[stage] = n
		}
		out[task] = inner
	}
	return out
}

// seedChainTruncationStageCounts pre-populates both
// chainTruncationStageCounts and metricChainTruncationStage from a
// persisted lifetimeMetricsState.ChainTruncationStage - called once at
// startup, mirroring seedTaskEpisodeCounts.
func seedChainTruncationStageCounts(counts map[string]map[string]int) {
	chainTruncationStageCountsMu.Lock()
	defer chainTruncationStageCountsMu.Unlock()
	for task, stages := range counts {
		if chainTruncationStageCounts[task] == nil {
			chainTruncationStageCounts[task] = map[string]int{}
		}
		for stage, n := range stages {
			chainTruncationStageCounts[task][stage] = n
			metricChainTruncationStage.WithLabelValues(task, stage).Add(float64(n))
		}
	}
}

// taskOutcomeCounts mirrors metricEpisodesTotal{task,outcome} the same way
// chainTruncationStageCounts mirrors metricChainTruncationStage, and for
// the same reason - this is what docs/plans/26 Phase 1 (Prioritized Level
// Replay) reads to find which task is currently struggling most, since
// metricEpisodesTotal's own CounterVec has no read-back API. Guarded by
// its own mutex since recordTaskOutcome is called from every connected
// environment's instrumentedEnvironment.Step/Reset, concurrently.
var (
	taskOutcomeCountsMu sync.Mutex
	taskOutcomeCounts   = map[string]map[string]int{}
)

// recordTaskOutcome increments metricEpisodesTotal for (task, outcome),
// and the same count in taskOutcomeCounts alongside it. outcome is
// "success" | "failure" | "truncated" (see metricEpisodesTotal's Help).
func recordTaskOutcome(task, outcome string) {
	taskOutcomeCountsMu.Lock()
	if taskOutcomeCounts[task] == nil {
		taskOutcomeCounts[task] = map[string]int{}
	}
	taskOutcomeCounts[task][outcome]++
	taskOutcomeCountsMu.Unlock()
}

// snapshotTaskOutcomeCounts returns a deep copy of taskOutcomeCounts'
// current totals, for persisting alongside the other lifetime metrics
// (see lifetimeMetricsState) and for Phase 1's own per-round delta (see
// plr.go) - a copy so the caller can read or serialize it without holding
// the lock for the duration.
func snapshotTaskOutcomeCounts() map[string]map[string]int {
	taskOutcomeCountsMu.Lock()
	defer taskOutcomeCountsMu.Unlock()
	out := make(map[string]map[string]int, len(taskOutcomeCounts))
	for task, outcomes := range taskOutcomeCounts {
		inner := make(map[string]int, len(outcomes))
		for outcome, n := range outcomes {
			inner[outcome] = n
		}
		out[task] = inner
	}
	return out
}

// seedTaskOutcomeCounts pre-populates both taskOutcomeCounts and
// metricEpisodesTotal from a persisted lifetimeMetricsState.TaskOutcomes -
// called once at startup, mirroring seedChainTruncationStageCounts. Phase
// 1's own per-round delta (see plr.go) only ever diffs two snapshots taken
// within the same process run, so a restart's seeded lifetime total never
// itself produces a spurious delta - the first snapshot after a restart
// just starts from a higher baseline.
func seedTaskOutcomeCounts(counts map[string]map[string]int) {
	taskOutcomeCountsMu.Lock()
	defer taskOutcomeCountsMu.Unlock()
	for task, outcomes := range counts {
		if taskOutcomeCounts[task] == nil {
			taskOutcomeCounts[task] = map[string]int{}
		}
		for outcome, n := range outcomes {
			taskOutcomeCounts[task][outcome] = n
			metricEpisodesTotal.WithLabelValues(task, outcome).Add(float64(n))
		}
	}
}
