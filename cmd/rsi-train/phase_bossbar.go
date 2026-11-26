package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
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

// updatePhaseBossBarProgress sets phaseBossBarID's own vanilla fill
// value/max to reflect completed/total minibatch Adam updates during the
// PPO-update phase - wired as leapfrog.Config.OnUpdateProgress (main.go),
// which by construction only ever fires while updatePhaseBossBar has
// already shown the bar for stageTrainingUpdate, so this never needs its
// own stage check or visibility call. total is re-sent every call rather
// than once per epoch purely for simplicity - setting it to the value it
// already has is a harmless no-op. Fire-and-forget, same reasoning as
// every other label/bossbar update in this file.
func updatePhaseBossBarProgress(completed, total int) {
	if taskScoreboardRCON == nil || total <= 0 {
		return
	}
	go func() {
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
}
