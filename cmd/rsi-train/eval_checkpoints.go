package main

import (
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
)

// evalCheckpointDir returns the directory holding round's own
// evaluation-progress cache - see saveEvalEpisode's own doc comment
// for why this exists at all. Keyed by round alone (not generation):
// round numbers are a monotonically increasing, never-reused counter
// for this run's whole lifetime (see roundCounterState), so they
// already uniquely identify one specific attempt the way
// epochRolloutDir needs (generation, epoch) to.
func evalCheckpointDir(baseDir string, round int) string {
	return filepath.Join(baseDir, fmt.Sprintf("round-%09d", round))
}

// evalEpisodeSlotPath names one episode's file within
// evalCheckpointDir - side is "teacher" or "student" so both sides'
// files can never collide, and %03d comfortably covers any realistic
// -parallel-envs/-eval-episodes value while keeping filenames
// fixed-width and sorted.
func evalEpisodeSlotPath(dir string, side leapfrog.EvalSide, envIndex, episodeIndex int) string {
	name := "teacher"
	if side == leapfrog.EvalStudent {
		name = "student"
	}
	return filepath.Join(dir, fmt.Sprintf("%s-env%03d-ep%03d.json", name, envIndex, episodeIndex))
}

// saveEvalEpisode persists one freshly completed evaluation episode
// from the current round's not-yet-finished Teacher or Student
// evaluation phase - wired as Config.OnEvalEpisode - so a crash or
// restart partway through evaluation doesn't lose every episode
// already collected, only whichever one was in flight. Found live
// 2026-11-19: unlike training, evaluation had no resume at all, so a
// round repeatedly interrupted mid-evaluation could never make
// progress past it even though training itself had long since
// finished. See loadEvalEpisodes, the other half of this, and
// clearEvalCheckpoints for cleanup once the round actually completes.
// One file per (side, env, episode) slot, same reasoning as
// saveEpochRollout: never two writers touch the same slot, so no
// locking is needed and a torn or missing write can't corrupt another
// slot. Errors are returned for the caller to log, never fatal -
// losing this cache only costs the recovery it enables, never
// correctness - evaluation just re-runs that episode on restart.
func saveEvalEpisode(baseDir string, round int, side leapfrog.EvalSide, envIndex, episodeIndex int, result leapfrog.EpisodeResult) error {
	dir := evalCheckpointDir(baseDir, round)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	path := evalEpisodeSlotPath(dir, side, envIndex, episodeIndex)
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := json.NewEncoder(tmp).Encode(result); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

// loadEvalEpisodes loads round's own cached episodes for side from an
// earlier, interrupted attempt, returning an envCount-length slice
// shaped exactly like leapfrog.Config's ResumeTeacherScores/
// ResumeStudentScores expect: per environment, the longest CONTIGUOUS
// prefix of episodes found starting at episode 0 (evaluate always
// collects sequentially, so a cached episode past the first gap could
// never legitimately exist - encountering one just means stop there
// and let the remainder re-run). Returns an all-nil-entry slice
// (never an error) if the directory doesn't exist or a slot is
// corrupt: this is a best-effort recovery aid, exactly like
// loadEpochRollouts - at worst, a bad cache just means every episode
// gets re-run, the same as today's behavior with no cache at all.
func loadEvalEpisodes(baseDir string, round int, side leapfrog.EvalSide, envCount, episodes int) [][]leapfrog.EpisodeResult {
	dir := evalCheckpointDir(baseDir, round)
	resumed := make([][]leapfrog.EpisodeResult, envCount)
	if _, err := os.Stat(dir); err != nil {
		return resumed
	}
	sideName := "teacher"
	if side == leapfrog.EvalStudent {
		sideName = "student"
	}
	recovered := 0
	for envIndex := range envCount {
		var episodeResults []leapfrog.EpisodeResult
		for episodeIndex := range episodes {
			data, err := os.ReadFile(evalEpisodeSlotPath(dir, side, envIndex, episodeIndex))
			if err != nil {
				break
			}
			var result leapfrog.EpisodeResult
			if err := json.Unmarshal(data, &result); err != nil {
				log.Printf("  round %d: ignoring unreadable cached %s eval episode (env %d, episode %d): %v", round, sideName, envIndex, episodeIndex, err)
				break
			}
			episodeResults = append(episodeResults, result)
			recovered++
		}
		resumed[envIndex] = episodeResults
	}
	if recovered > 0 {
		log.Printf("  round %d: recovered %d/%d already-evaluated %s episodes from an earlier, interrupted attempt", round, recovered, envCount*episodes, sideName)
	}
	return resumed
}

// clearEvalCheckpoints removes round's evaluation-progress cache -
// called once that round actually completes (its data is now fully
// subsumed by the round's own win/loss decision), so a later round's
// crash never mistakes a stale, already-finished round's cache for
// its own. Best-effort: a failure only leaves a harmless stale
// directory behind (loadEvalEpisodes is always called with the exact
// round about to resume into, so a leftover mismatched directory is
// simply never read) - never worth failing training over.
func clearEvalCheckpoints(baseDir string, round int) {
	_ = os.RemoveAll(evalCheckpointDir(baseDir, round))
}

// pruneStaleEvalCheckpoints removes every eval-checkpoint directory
// under baseDir except the one for keepRound - the round about to
// resume into. Guards against a cache from a round that's no longer
// the one being resumed accumulating forever across many restarts.
// Best-effort, logged but never fatal - same reasoning as
// pruneStaleEpochRollouts.
func pruneStaleEvalCheckpoints(baseDir string, keepRound int) {
	entries, err := os.ReadDir(baseDir)
	if err != nil {
		return
	}
	keep := filepath.Base(evalCheckpointDir(baseDir, keepRound))
	for _, entry := range entries {
		if !entry.IsDir() || entry.Name() == keep {
			continue
		}
		if err := os.RemoveAll(filepath.Join(baseDir, entry.Name())); err != nil {
			log.Printf("  pruning stale eval-checkpoint cache %s: %v", entry.Name(), err)
		}
	}
}
