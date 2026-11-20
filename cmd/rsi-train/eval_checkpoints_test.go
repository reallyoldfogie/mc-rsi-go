package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestSaveLoadEvalEpisode_RoundTrips covers the save/load mechanics
// Config.OnEvalEpisode/ResumeTeacherScores/ResumeStudentScores rely on:
// an episode saved via saveEvalEpisode must come back for exactly the
// (side, env, episode) slot it was saved under, as the longest
// contiguous prefix starting at episode 0 - loadEvalEpisodes' own
// contract, since evaluate always collects sequentially.
func TestSaveLoadEvalEpisode_RoundTrips(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, saveEvalEpisode(dir, 7, leapfrog.EvalTeacher, 1, 0, leapfrog.EpisodeResult{Reward: 3}))
	require.NoError(t, saveEvalEpisode(dir, 7, leapfrog.EvalTeacher, 1, 1, leapfrog.EpisodeResult{Reward: 5}))

	resumed := loadEvalEpisodes(dir, 7, leapfrog.EvalTeacher, 3, 2)
	require.Len(t, resumed, 3)
	assert.Nil(t, resumed[0], "env 0 was never saved")
	require.Len(t, resumed[1], 2)
	assert.Equal(t, float32(3), resumed[1][0].Reward)
	assert.Equal(t, float32(5), resumed[1][1].Reward)
	assert.Nil(t, resumed[2], "env 2 was never saved")
}

// TestLoadEvalEpisodesStopsAtTheFirstGap guards loadEvalEpisodes' own
// contract: a cached episode past a missing one could never
// legitimately exist (evaluate always collects sequentially from 0),
// so episode 1 existing without episode 0 must be ignored entirely
// rather than returned with a hole - evaluateAll has no representation
// for "episode 0 is unknown but episode 1 isn't."
func TestLoadEvalEpisodesStopsAtTheFirstGap(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, saveEvalEpisode(dir, 1, leapfrog.EvalStudent, 0, 1, leapfrog.EpisodeResult{Reward: 9}))

	resumed := loadEvalEpisodes(dir, 1, leapfrog.EvalStudent, 1, 3)
	require.Len(t, resumed, 1)
	assert.Empty(t, resumed[0], "episode 1 without episode 0 must not be returned")
}

// TestLoadEvalEpisodesKeepsTeacherAndStudentSeparate guards
// evalEpisodeSlotPath's own side-prefixed naming: saving a Teacher
// episode must never be visible to a Student load for the same round/
// env/episode index, or vice versa.
func TestLoadEvalEpisodesKeepsTeacherAndStudentSeparate(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, saveEvalEpisode(dir, 4, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 1}))

	assert.Empty(t, loadEvalEpisodes(dir, 4, leapfrog.EvalStudent, 1, 1)[0], "a Teacher-side save must not leak into a Student-side load")
	require.Len(t, loadEvalEpisodes(dir, 4, leapfrog.EvalTeacher, 1, 1)[0], 1)
}

func TestLoadEvalEpisodesReturnsAllNilForAMissingDirectory(t *testing.T) {
	resumed := loadEvalEpisodes(filepath.Join(t.TempDir(), "never-created"), 1, leapfrog.EvalTeacher, 2, 3)
	require.Len(t, resumed, 2)
	assert.Nil(t, resumed[0])
	assert.Nil(t, resumed[1])
}

func TestClearEvalCheckpointsRemovesOnlyThatRound(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, saveEvalEpisode(dir, 1, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 1}))
	require.NoError(t, saveEvalEpisode(dir, 2, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 2}))

	clearEvalCheckpoints(dir, 1)

	_, err := os.Stat(evalCheckpointDir(dir, 1))
	assert.True(t, os.IsNotExist(err), "round 1's cache must be gone")
	_, err = os.Stat(evalCheckpointDir(dir, 2))
	assert.NoError(t, err, "round 2's cache must be untouched")
}

func TestPruneStaleEvalCheckpointsKeepsOnlyTheResumedRound(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, saveEvalEpisode(dir, 5, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 1}))
	require.NoError(t, saveEvalEpisode(dir, 6, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 2}))
	require.NoError(t, saveEvalEpisode(dir, 7, leapfrog.EvalTeacher, 0, 0, leapfrog.EpisodeResult{Reward: 3}))

	pruneStaleEvalCheckpoints(dir, 6)

	_, err := os.Stat(evalCheckpointDir(dir, 5))
	assert.True(t, os.IsNotExist(err))
	_, err = os.Stat(evalCheckpointDir(dir, 6))
	assert.NoError(t, err, "the kept round must survive")
	_, err = os.Stat(evalCheckpointDir(dir, 7))
	assert.True(t, os.IsNotExist(err))
}
