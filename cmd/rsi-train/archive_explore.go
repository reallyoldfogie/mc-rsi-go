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
// beyond passively recording checkpoints. A no-op (promoted=false) if
// the archive is still empty.
//
// mainCfg's OnEpoch/OnOptimizerState/OnRolloutCollected hooks and
// ResumeStudent/ResumeOptimizerState/StudentCandidates are never
// carried into the Config this trains with - only the plain
// training/eval knobs (Trainer, EpochsPerGeneration, EvalEpisodes,
// EvalEpisodeLen, WinZScore, MinWinMargin, EvalGreedy,
// OnBeforeEvaluation) are. Reusing mainCfg wholesale would let this
// round's OnEpoch callback overwrite the main lineage's own
// interim-checkpoint/progress state with data from training against a
// completely different (archived) teacher.
//
// Beating the sampled archived teacher only ever refreshes the
// archive, via archiveStudentIfBetter, whichever cell the resulting
// student's own behavior descriptor falls into (which may or may not
// be the cell this round sampled its teacher from) - this is the
// strictly-additive, no-side-effects-on-the-main-lineage behavior this
// function had before its cross-check was added.
//
// The cross-check (docs/plans/26 Phase 4b's own open question, answered
// here): if that archive-round winner would ALSO beat mainTeacherParams
// under the same paired z-gate (leapfrog.Compare, no further training),
// it has legitimately earned a promotion into the main lineage, exactly
// as if it had won a normal round against the current teacher - the
// caller performs that promotion (this function has no access to
// rec/teacherParams/wonCount by design, to keep the strictly-additive
// path above impossible to accidentally corrupt). promoted reports
// whether this happened; newTeacher/promotedReward/displacedReward are
// only meaningful when it's true, giving the caller what it needs to
// both promote newTeacher and archive the displaced mainTeacherParams
// (per docs/plans/26 Phase 4b's own requirement that a displaced
// checkpoint isn't lost - it keeps its own chance to win its way back
// later via this same cross-check).
//
// generationHint is recorded on an archived Cell purely as context for
// a human reading it later ("produced while the main lineage was at
// generation N") - it plays no role in any decision this function or
// archiveStudentIfBetter makes.
func exploreArchive[P leapfrog.RecurrentOrNot](ctx context.Context, envs []rl.Environment, mainCfg leapfrog.Config[P], seams leapfrog.Seams[P], rng *rand.Rand, archiveDir, environmentID string, codec lineage.Codec[P], generationHint int, mainTeacherParams P) (promoted bool, newTeacher P, promotedReward, displacedReward float32) {
	cells, err := archive.List(archiveDir)
	if err != nil {
		log.Printf("  archive explore: listing cells: %v", err)
		return false, newTeacher, 0, 0
	}
	if len(cells) == 0 {
		return false, newTeacher, 0, 0
	}
	sampled := cells[rng.IntN(len(cells))]

	archiveTeacher, _, ok, err := archive.Load(archiveDir, sampled.ID, environmentID, codec)
	if err != nil {
		log.Printf("  archive explore: loading cell %q: %v", sampled.ID, err)
		return false, newTeacher, 0, 0
	}
	if !ok {
		return false, newTeacher, 0, 0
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
		return false, newTeacher, 0, 0
	}
	outcome := "lost"
	if result.StudentWon {
		outcome = "won"
	}
	metricArchiveExploreRoundsTotal.WithLabelValues(outcome).Inc()
	log.Printf("  archive explore: trained against cell %q (recorded best return %.3f): teacher=%.3f student=%.3f studentWon=%v",
		sampled.ID, sampled.Metadata.BestReturn, result.TeacherReward, result.StudentReward, result.StudentWon)

	if !result.StudentWon {
		return false, newTeacher, 0, 0
	}
	archiveStudentIfBetter(archiveDir, result.StudentParams, snapshotTaskOutcomeCounts(), environmentID, generationHint, result.StudentReward, codec)

	crossCheck, err := leapfrog.Compare(ctx, envs, mainTeacherParams, result.StudentParams, cfg, seams, rng)
	if err != nil {
		log.Printf("  archive explore: cross-check against main teacher: %v", err)
		return false, newTeacher, 0, 0
	}
	log.Printf("  archive explore: cross-check against main teacher: teacher=%.3f student=%.3f studentWon=%v",
		crossCheck.TeacherReward, crossCheck.StudentReward, crossCheck.StudentWon)
	if !crossCheck.StudentWon {
		return false, newTeacher, 0, 0
	}
	return true, result.StudentParams, crossCheck.StudentReward, crossCheck.TeacherReward
}
