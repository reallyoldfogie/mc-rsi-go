package main

import (
	"context"
	"log"
	"math/rand/v2"

	"github.com/reallyoldfogie/cRL-go/pkg/rl"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/archive"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
)

// exploreArchive runs one extra leapfrog.Round against a uniformly
// sampled archive cell's checkpoint as Teacher, instead of the main
// teacher/student lineage - docs/plans/26 Phase 4b, the follow-up that
// makes the Phase 4 archive (archive_cells.go) actually do something
// beyond passively recording checkpoints. A no-op if the archive is
// still empty.
//
// This answers the plan's one explicitly flagged open question - does
// an archive-cell win advance the main generation counter? - as "no":
// the archive stays a side structure, the main teacher/student lineage
// stays the only thing that advances generations. Concretely:
//   - mainCfg's OnEpoch/OnOptimizerState/OnRolloutCollected hooks and
//     ResumeStudent/ResumeOptimizerState/StudentCandidates are never
//     carried into the Config this trains with - only the plain
//     training/eval knobs (Trainer, EpochsPerGeneration, EvalEpisodes,
//     EvalEpisodeLen, WinZScore, MinWinMargin, EvalGreedy,
//     OnBeforeEvaluation) are. Reusing mainCfg wholesale would let this
//     round's OnEpoch callback overwrite the main lineage's own
//     interim-checkpoint/progress state with data from training against
//     a completely different (archived) teacher.
//   - a win here never touches rec/teacherParams/wonCount/lostCount/
//     metricRoundsTotal, and never calls recordRoundEvaluation or
//     saveRoundEvalState (which feed the "Teacher vs Student reward"
//     dashboard panel - an archived, likely-weaker teacher's score
//     there would read as a confusing, unexplained spike in the main
//     lineage's real progress, not what it actually is).
//   - the only durable effect of a win is archiveStudentIfBetter
//     refreshing whichever cell the resulting student's own behavior
//     descriptor falls into, which may or may not be the cell this
//     round sampled its teacher from.
//
// generationHint is recorded on the archived Cell purely as context for
// a human reading it later ("produced while the main lineage was at
// generation N") - it plays no role in any decision this function or
// archiveStudentIfBetter makes.
func exploreArchive[P leapfrog.RecurrentOrNot](ctx context.Context, envs []rl.Environment, mainCfg leapfrog.Config[P], seams leapfrog.Seams[P], rng *rand.Rand, archiveDir, environmentID string, codec lineage.Codec[P], generationHint int) {
	cells, err := archive.List(archiveDir)
	if err != nil {
		log.Printf("  archive explore: listing cells: %v", err)
		return
	}
	if len(cells) == 0 {
		return
	}
	sampled := cells[rng.IntN(len(cells))]

	archiveTeacher, _, ok, err := archive.Load(archiveDir, sampled.ID, environmentID, codec)
	if err != nil {
		log.Printf("  archive explore: loading cell %q: %v", sampled.ID, err)
		return
	}
	if !ok {
		return
	}

	cfg := leapfrog.Config[P]{
		Trainer:             mainCfg.Trainer,
		EpochsPerGeneration: mainCfg.EpochsPerGeneration,
		EvalEpisodes:        mainCfg.EvalEpisodes,
		EvalEpisodeLen:      mainCfg.EvalEpisodeLen,
		WinZScore:           mainCfg.WinZScore,
		MinWinMargin:        mainCfg.MinWinMargin,
		EvalGreedy:          mainCfg.EvalGreedy,
		OnBeforeEvaluation:  mainCfg.OnBeforeEvaluation,
	}

	result, err := leapfrog.Round(ctx, envs, archiveTeacher, cfg, seams, rng)
	if err != nil {
		log.Printf("  archive explore: round against cell %q: %v", sampled.ID, err)
		return
	}
	outcome := "lost"
	if result.StudentWon {
		outcome = "won"
	}
	metricArchiveExploreRoundsTotal.WithLabelValues(outcome).Inc()
	log.Printf("  archive explore: trained against cell %q (recorded best return %.3f): teacher=%.3f student=%.3f studentWon=%v",
		sampled.ID, sampled.Metadata.BestReturn, result.TeacherReward, result.StudentReward, result.StudentWon)

	if result.StudentWon {
		archiveStudentIfBetter(archiveDir, result.StudentParams, snapshotTaskOutcomeCounts(), environmentID, generationHint, result.StudentReward, codec)
	}
}
