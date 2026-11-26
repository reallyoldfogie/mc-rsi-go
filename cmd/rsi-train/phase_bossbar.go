package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"sync"
	"time"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// phaseBossBarID is a vanilla bossbar (visible to every connected
// player/spectator, not per-entity like taskScoreboardObjective's
// belowname line) used to announce when the whole run is paused for a
// PPO update or an evaluation round - the two phases where every bot
// just stands wherever its last training step left it, which otherwise
// looks indistinguishable from actually being stuck. Operator request,
// 2026-11-25: vanilla Minecraft has no third nametag line (just the
// player's own name plus one belowname score line - a true third line
// needs a server plugin like Paper's TAB, or a continuously-repositioned
// floating display entity, neither worth the complexity here), so this
// uses a separate, global vanilla mechanism instead of competing for
// nametag space.
const phaseBossBarID = "rsi_phase"

// setUpPhaseBossBar creates phaseBossBarID, attaches it to every
// connected player, and starts it hidden - called once from
// connectEnvironments alongside setUpTaskScoreboard. Tolerant of a
// repeat call the same way setUpTaskScoreboard is: "bossbar add" fails
// via a plain response string, not a Go error, when the bossbar already
// exists, so that call's result is logged and ignored, not treated as
// fatal to setup.
func setUpPhaseBossBar(ctx context.Context, rcon testenv.RCON) error {
	if _, err := rcon.Exec(ctx, fmt.Sprintf(`bossbar add %s {"text":""}`, phaseBossBarID)); err != nil {
		log.Printf("phase-bossbar: creating %s: %v (ignoring - likely already exists from an earlier run)", phaseBossBarID, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s players @a", phaseBossBarID)); err != nil {
		return fmt.Errorf("attaching %s to all players: %w", phaseBossBarID, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s visible false", phaseBossBarID)); err != nil {
		return fmt.Errorf("hiding %s initially: %w", phaseBossBarID, err)
	}
	return nil
}

// updatePhaseBossBar shows or hides phaseBossBarID for trainingStage s -
// called from setStage, the single choke point every stage transition
// already goes through (metrics.go). Rollout collection (stage 0, the
// normal, actively-progressing state) hides the bar; the PPO update and
// evaluation phases each show it with their own message and color.
func updatePhaseBossBar(ctx context.Context, rcon testenv.RCON, s trainingStage) error {
	switch s {
	case stageTrainingCollection:
		_, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s visible false", phaseBossBarID))
		return err
	case stageTrainingUpdate:
		return showPhaseBossBar(ctx, rcon, "PPO update in progress - rollout paused", "yellow")
	case stageEvaluating:
		return showPhaseBossBar(ctx, rcon, "Evaluating Student vs Teacher", "purple")
	default:
		return nil
	}
}

// showPhaseBossBar re-attaches phaseBossBarID to every currently
// connected player (so anyone who (re)connected since setup is still
// covered - see setUpPhaseBossBar's own one-time players @a call, which
// this refreshes), sets its text/color, and makes it visible. text is
// marshaled into the name command's own JSON text component rather than
// interpolated directly, the same reasoning as updateTaskScoreboardLabel
// (task_scoreboard.go).
func showPhaseBossBar(ctx context.Context, rcon testenv.RCON, text, color string) error {
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s players @a", phaseBossBarID)); err != nil {
		return fmt.Errorf("attaching %s to all players: %w", phaseBossBarID, err)
	}
	nameJSON, err := json.Marshal(map[string]string{"text": text})
	if err != nil {
		return fmt.Errorf("encoding bossbar text %q: %w", text, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s name %s", phaseBossBarID, nameJSON)); err != nil {
		return fmt.Errorf("setting %s name: %w", phaseBossBarID, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s color %s", phaseBossBarID, color)); err != nil {
		return fmt.Errorf("setting %s color: %w", phaseBossBarID, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("bossbar set %s visible true", phaseBossBarID)); err != nil {
		return fmt.Errorf("showing %s: %w", phaseBossBarID, err)
	}
	return nil
}

// phaseBossBarProgress coalesces updatePhaseBossBarProgress's own calls
// (one per minibatch Adam update - potentially many per second) into at
// most one in-flight RCON round trip at a time, always carrying the
// latest completed/total rather than queuing every call - see
// updatePhaseBossBarProgress's own doc comment for the bug this fixes:
// spawning an independent goroutine per call let them race for
// rconClient.Exec's own per-address mutex (mc-client-test-go/testenv/
// rcon.go) in no particular order, so a late call reporting
// "almost done" could win that race ahead of an earlier "just started"
// one - found live, 2026-11-25, spectating: the bar showed immediately
// full instead of visibly filling.
var phaseBossBarProgress struct {
	mu        sync.Mutex
	completed int
	total     int
	pending   bool
}

// updatePhaseBossBarProgress sets phaseBossBarID's own vanilla fill
// value/max to reflect completed/total minibatch Adam updates during the
// PPO-update phase - wired as leapfrog.Config.OnUpdateProgress (main.go),
// which by construction only ever fires while updatePhaseBossBar has
// already shown the bar for stageTrainingUpdate, so this never needs its
// own stage check or visibility call. Never blocks the training loop
// that calls it (recurrent_trainer.go's own RunEpoch runs this
// synchronously between minibatches) - see phaseBossBarProgress's own
// doc comment for why this records the latest value and returns
// immediately rather than making its own RCON calls inline.
func updatePhaseBossBarProgress(completed, total int) {
	if taskScoreboardRCON == nil || total <= 0 {
		return
	}
	phaseBossBarProgress.mu.Lock()
	phaseBossBarProgress.completed = completed
	phaseBossBarProgress.total = total
	alreadyFlushing := phaseBossBarProgress.pending
	phaseBossBarProgress.pending = true
	phaseBossBarProgress.mu.Unlock()
	if alreadyFlushing {
		// A flush is already in flight (or about to start) and will pick
		// up this newer value when it checks again below - no second
		// goroutine needed.
		return
	}
	go flushPhaseBossBarProgress()
}

// flushPhaseBossBarProgress sends exactly one RCON round trip for
// phaseBossBarProgress's current value, then checks whether a newer one
// arrived while it was sending - if so, it loops and sends that one too,
// rather than exiting and letting updatePhaseBossBarProgress spawn a
// fresh goroutine (same outcome, but this avoids the tiny window where
// two could briefly run at once). Exits once it's caught up.
func flushPhaseBossBarProgress() {
	for {
		phaseBossBarProgress.mu.Lock()
		completed := phaseBossBarProgress.completed
		total := phaseBossBarProgress.total
		phaseBossBarProgress.pending = false
		phaseBossBarProgress.mu.Unlock()

		func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if _, err := taskScoreboardRCON.Exec(ctx, fmt.Sprintf("bossbar set %s max %d", phaseBossBarID, total)); err != nil {
				log.Printf("phase-bossbar: setting %s max: %v", phaseBossBarID, err)
				return
			}
			if _, err := taskScoreboardRCON.Exec(ctx, fmt.Sprintf("bossbar set %s value %d", phaseBossBarID, completed)); err != nil {
				log.Printf("phase-bossbar: setting %s value: %v", phaseBossBarID, err)
			}
		}()

		phaseBossBarProgress.mu.Lock()
		stillPending := phaseBossBarProgress.pending
		phaseBossBarProgress.mu.Unlock()
		if !stillPending {
			return
		}
	}
}
