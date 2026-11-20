package main

import (
	"log"
	"math/rand/v2"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/archive"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
)

// archiveGatherTasks groups the curriculum's gather-flavored task kinds
// into one behavior-descriptor axis - docs/plans/26 Phase 4's "start
// with something cheap" guidance, picked specifically because gather
// (mine/mine_buried/mine_far/chain_mine/chain_gather) is this run's only
// family with real variance right now: every other task kind this
// curriculum actually poses (goto, craft) is already near-saturated
// (success rate close to 1), and combat/building/riding kinds are all
// at curriculum weight 0 (see docs/plans/24-task-curriculum-expansion-
// roadmap.md), so they'd contribute no useful signal to a second axis
// yet. Revisit this split once more task families carry real weight.
var archiveGatherTasks = map[string]bool{
	"mine": true, "mine_buried": true, "mine_far": true,
	"chain_mine": true, "chain_gather": true,
}

// archiveBins is archive.Descriptor's bins argument for every axis this
// run uses - 2 bins (low/high) per axis, the plan's own smallest useful
// starting grid (2 axes x 2 bins = 4 cells).
const archiveBins = 2

// familySuccessRate returns successes / (successes+failures+truncations)
// across every task in outcomes whose membership in archiveGatherTasks
// matches gather (true: the gather family itself; false: every other
// task), or 0 if that family has no recorded episodes yet - the common
// case for the non-gather axis today, while most other task kinds sit
// at curriculum weight 0.
func familySuccessRate(outcomes map[string]map[string]int, gather bool) float64 {
	success, total := 0, 0
	for task, counts := range outcomes {
		if archiveGatherTasks[task] != gather {
			continue
		}
		success += counts["success"]
		total += counts["success"] + counts["failure"] + counts["truncated"]
	}
	if total == 0 {
		return 0
	}
	return float64(success) / float64(total)
}

// archiveCellID computes a checkpoint's behavior-descriptor cell from
// outcomes - the lifetime per-task outcome totals
// (snapshotTaskOutcomeCounts), not one round's own delta: a behavior
// descriptor is meant to characterize what a checkpoint can do overall,
// not how one particular round went.
func archiveCellID(outcomes map[string]map[string]int) string {
	return archive.Descriptor(map[string]float64{
		"gather": familySuccessRate(outcomes, true),
		"other":  familySuccessRate(outcomes, false),
	}, archiveBins)
}

// archiveStudentIfBetter saves params into whichever archive cell its
// current behavior descriptor (from outcomes, see archiveCellID) falls
// into, if that cell is empty or reward beats whatever's already stored
// there.
//
// This is a deliberately simplified promotion rule, not leapfrog.Round's
// full paired z-gate re-evaluation against that specific cell's occupant
// (which would need an extra eval pass per cell every round -
// docs/plans/26 Phase 4's own design note defers this, "start with one
// round trains against one sampled cell" being the next increment, not
// this one). A single eval reward is noisier than a paired z-test, but
// this archive is a strictly additive observation layer for now -
// nothing in the main teacher/student lineage reads it yet, so a wrong
// promotion here costs only archive quality, never training correctness.
// Errors are logged, never returned or fatal, for the same reason.
//
// params is nil whenever the caller passes a losing round's own
// result.StudentParams (leapfrog.Round's own convention: only a winning
// Student's params are ever returned - see Result's doc comment), which
// is the overwhelmingly common case, not an edge case - crashed live
// 2026-11-19 (a nil *RecurrentParams reaching actorcritic.Save) on the
// very first round that ran this path through to a clean loss, since
// every earlier attempt since this archive code shipped had gotten
// interrupted before completing. A nil params means "no winner from
// this round to consider archiving," the same as leapfrog/lineage's own
// "never record something that didn't win" convention, so this is a
// silent no-op, not an error.
func archiveStudentIfBetter[P leapfrog.RecurrentOrNot](dir string, params P, outcomes map[string]map[string]int, environmentID string, generation int, reward float32, codec lineage.Codec[P]) {
	if params == nil {
		return
	}
	id := archiveCellID(outcomes)
	existing, ok, err := archive.LoadRecord(dir, id)
	if err != nil {
		log.Printf("  archive: reading cell %q: %v", id, err)
		return
	}
	if ok && existing.Metadata.BestReturn >= reward {
		return
	}
	cell := archive.Cell{
		ID:            id,
		Generation:    generation,
		CreatedAt:     time.Now(),
		EnvironmentID: environmentID,
		Metadata:      checkpoint.Metadata{BestReturn: reward},
	}
	if err := archive.Save(dir, params, cell, codec); err != nil {
		log.Printf("  archive: saving cell %q: %v", id, err)
		return
	}
	metricArchiveCellBestReturn.WithLabelValues(id).Set(float64(reward))
}

// buildCandidateSeeds returns leapfrog.Config.CandidateSeeds for this
// round's docs/plans/26 Phase 3 training (numCandidates ==
// cfg.StudentCandidates), seeding diverse starting points from the
// MAP-Elites archive instead of every candidate cloning the same main
// teacher - "Option 2" of the three archive-usefulness paths discussed
// (docs/plans/26 Phase 4b's own sibling, "Option 3", is the cross-check
// in exploreArchive).
//
// Index 0 is always teacherParams itself, never an archived cell - one
// candidate keeps training exactly like today's baseline every round,
// regardless of what the archive holds, so seeding never removes the
// "at least one candidate is the known-good continuation" guarantee.
// Indices 1..numCandidates-1 are archive cells sampled with replacement
// (repeats are fine - a small archive seeding many candidates is still
// useful diversity against teacherParams, even if two candidates end up
// seeded from the same cell). Returns nil (not an error) if the archive
// is empty or numCandidates <= 1 - leapfrog.Round already takes its
// fast path at that point, so there's nothing useful to build.
func buildCandidateSeeds[P any](dir, environmentID string, teacherParams P, numCandidates int, codec lineage.Codec[P], rng *rand.Rand) []P {
	if numCandidates <= 1 {
		return nil
	}
	cells, err := archive.List(dir)
	if err != nil {
		log.Printf("  archive: listing cells for candidate seeding: %v", err)
		return nil
	}
	if len(cells) == 0 {
		return nil
	}
	seeds := make([]P, numCandidates)
	seeds[0] = teacherParams
	for i := 1; i < numCandidates; i++ {
		cell := cells[rng.IntN(len(cells))]
		params, _, ok, err := archive.Load(dir, cell.ID, environmentID, codec)
		if err != nil {
			log.Printf("  archive: loading cell %q for candidate seeding: %v", cell.ID, err)
			seeds[i] = teacherParams
			continue
		}
		if !ok {
			seeds[i] = teacherParams
			continue
		}
		seeds[i] = params
	}
	return seeds
}
