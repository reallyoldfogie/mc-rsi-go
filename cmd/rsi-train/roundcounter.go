package main

import (
	"encoding/json"
	"log"
	"os"
	"path/filepath"
	"time"
)

// roundCounterState is the lifetime round count and won/lost tally this run
// has accumulated, persisted next to round-eval.json (see roundEvalState's
// own doc comment) so Grafana's "round" and "rounds won/lost" panels -
// rsi_current_round (a Gauge) and rsi_rounds_total (a Counter) - don't
// silently reset to 1/0/0 on every process restart: neither Prometheus
// type has any restart-survival of its own, unlike rec.Generation and
// checkpoint.Metadata, which are already file-backed. Found live
// 2026-10-12: a restart to pick up a new binary mid-run left the dashboard
// showing round 1 / 0 won / 0 lost, even though the run was actually many
// rounds and a promotion into its history.
type roundCounterState struct {
	Round int `json:"round"`
	Won   int `json:"won"`
	Lost  int `json:"lost"`
}

// roundCounterStateFile is where saveRoundCounterState/loadRoundCounterState
// keep the latest completed round's cumulative counts, alongside
// round-eval.json and the interim student checkpoint in interimDir.
func roundCounterStateFile(interimDir string) string {
	return filepath.Join(interimDir, "round-counter.json")
}

// loadRoundCounterState reads back the counts saved by
// saveRoundCounterState, or returns ok=false if none exists yet (a fresh
// run, or one from before this existed) - never an error a caller needs to
// handle, mirroring loadRoundEvalState's own convention.
func loadRoundCounterState(interimDir string) (roundCounterState, bool) {
	data, err := os.ReadFile(roundCounterStateFile(interimDir))
	if err != nil {
		return roundCounterState{}, false
	}
	var state roundCounterState
	if err := json.Unmarshal(data, &state); err != nil {
		return roundCounterState{}, false
	}
	return state, true
}

// saveRoundCounterState atomically (temp file plus rename, so a crash
// mid-write can never leave a truncated/corrupt file behind) records
// state, overwriting whatever the previous round left behind.
func saveRoundCounterState(interimDir string, state roundCounterState) error {
	path := roundCounterStateFile(interimDir)
	tmp, err := os.CreateTemp(interimDir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := json.NewEncoder(tmp).Encode(state); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

// roundStartState records when the currently in-progress round actually
// began, so a restart mid-round (leapfrog.Round interrupted, or the process
// killed for a binary/config deploy) doesn't make that round's own logged
// duration and rsi_round_duration_seconds observation start over from
// time.Now() in the fresh process - found live 2026-12-02 comparing round
// durations around a deploy restart: several rounds this run logged
// suspiciously short durations (under 2 minutes) that were actually a round
// mostly finished in a prior process lifetime, interrupted near its true
// end, with only the brief remaining tail timed by the resumed process.
// Unlike roundCounterState (saved once a round fully completes, and never
// for the round currently in flight), this is written as soon as a round
// starts and left in place until that same round completes - the loop
// overwrites it on every new round, exactly mirroring roundCounterState's
// own single-file-per-round-boundary convention.
type roundStartState struct {
	Round     int       `json:"round"`
	StartedAt time.Time `json:"started_at"`
}

func roundStartStateFile(interimDir string) string {
	return filepath.Join(interimDir, "round-start.json")
}

// loadRoundStartState mirrors loadRoundCounterState's own conventions
// (missing/corrupt file is not an error the caller need handle).
func loadRoundStartState(interimDir string) (roundStartState, bool) {
	data, err := os.ReadFile(roundStartStateFile(interimDir))
	if err != nil {
		return roundStartState{}, false
	}
	var state roundStartState
	if err := json.Unmarshal(data, &state); err != nil {
		return roundStartState{}, false
	}
	return state, true
}

// saveRoundStartState mirrors saveRoundCounterState's own atomic
// temp-file-plus-rename write.
func saveRoundStartState(interimDir string, state roundStartState) error {
	path := roundStartStateFile(interimDir)
	tmp, err := os.CreateTemp(interimDir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := json.NewEncoder(tmp).Encode(state); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

// roundStart returns when round actually began - either recovered from a
// prior process lifetime's roundStartState (if this round was already in
// flight when this process started, e.g. resumed after a restart) or now,
// persisting that as this round's own start for any future restart to
// recover in turn. interimDir is the same restart-survival directory
// roundCounterState/round-eval.json already use.
func roundStart(interimDir string, round int) time.Time {
	if saved, ok := loadRoundStartState(interimDir); ok && saved.Round == round {
		return saved.StartedAt
	}
	now := time.Now()
	if err := saveRoundStartState(interimDir, roundStartState{Round: round, StartedAt: now}); err != nil {
		log.Printf("round %d: persisting round start time for restart-survival: %v", round, err)
	}
	return now
}
