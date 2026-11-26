package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// taskScoreboardObjective is a dummy scoreboard objective whose own
// numberformat (Java 1.20.3+) is overridden per-player to show the
// bot's current curriculum task name ("mine_buried", "chain_mine", ...)
// instead of a raw score, displayed below their name via the below_name
// display slot - lets a spectator see what each bot is doing directly
// in-game, without the dashboard open. Operator request, 2026-11-25.
const taskScoreboardObjective = "rsi_task"

// taskScoreboardRCON is the one shared RCON connection every
// instrumentedEnvironment.Reset (metrics.go) uses to update a player's
// below_name task label, set once by connectEnvironments if -shared-server
// is on (nil otherwise, or if setup fails - this feature is a cosmetic,
// best-effort spectating aid, never worth failing training startup
// over). A package-level var rather than threaded through
// connectEnvironmentRange/reconcileEnvCount/runRecurrentRounds's already
// -long parameter lists: it's set exactly once, before any environment's
// first Reset ever runs, and every later read is from a Step/Reset
// goroutine, never concurrently with the one-time set - the same
// single-writer-then-many-readers shape rconClient.Exec's own
// per-address execMutexFor (mc-client-test-go/testenv/rcon.go) already
// makes safe for concurrent use regardless.
var taskScoreboardRCON testenv.RCON

// setUpTaskScoreboard creates taskScoreboardObjective and points
// below_name at it - called once from connectEnvironments, before any
// per-episode label update. Tolerant of a repeat call (e.g. this
// process restarting against an already-running shared server):
// "scoreboard objectives add" fails via a plain command-response
// string, not a Go error, when the objective already exists (RCON only
// surfaces a transport-level error, never a semantic command failure),
// so its result is intentionally logged and ignored here - only
// setdisplay's own result is treated as fatal to setup, and re-pointing
// below_name at an objective it already shows is always a harmless
// no-op.
func setUpTaskScoreboard(ctx context.Context, rcon testenv.RCON) error {
	if _, err := rcon.Exec(ctx, fmt.Sprintf("scoreboard objectives add %s dummy", taskScoreboardObjective)); err != nil {
		log.Printf("task-scoreboard: creating %s objective: %v (ignoring - likely already exists from an earlier run)", taskScoreboardObjective, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf("scoreboard objectives setdisplay below_name %s", taskScoreboardObjective)); err != nil {
		return fmt.Errorf("displaying %s below player names: %w", taskScoreboardObjective, err)
	}
	return nil
}

// updateTaskScoreboardLabel sets playerName's below_name text to task via
// taskScoreboardObjective's own numberformat override - see that
// constant's own doc comment. "scoreboard players set ... 0" is sent
// first so the line actually appears at all (a player with no score
// recorded for the objective shows nothing below their name, regardless
// of numberformat); re-setting it to the same value every episode is a
// harmless no-op. task is marshaled into the fixed format's own JSON
// text component rather than interpolated directly, so it's safely
// escaped regardless of its contents - curriculum task names are plain
// identifiers in practice, but this makes no assumption of that.
func updateTaskScoreboardLabel(ctx context.Context, rcon testenv.RCON, playerName, task string) error {
	if _, err := rcon.Exec(ctx, fmt.Sprintf("scoreboard players set %s %s 0", playerName, taskScoreboardObjective)); err != nil {
		return fmt.Errorf("arming %s's %s score: %w", playerName, taskScoreboardObjective, err)
	}
	textComponent, err := json.Marshal(map[string]string{"text": task})
	if err != nil {
		return fmt.Errorf("encoding task label %q: %w", task, err)
	}
	cmd := fmt.Sprintf("scoreboard players display numberformat %s %s fixed %s", playerName, taskScoreboardObjective, textComponent)
	if _, err := rcon.Exec(ctx, cmd); err != nil {
		return fmt.Errorf("setting %s's %s label to %q: %w", playerName, taskScoreboardObjective, task, err)
	}
	return nil
}

// reconnectingLabel is what announceReconnecting overwrites a bot's task
// label with - distinct from any real curriculum task name (all lowercase
// identifiers with underscores, never this), so a spectator can tell a
// bot that's frozen because its own connection just dropped (self-healing
// within seconds - see reconnectingEnvironment.recoverFromDisconnect,
// reconnecting_env.go) apart from one genuinely stuck mid-task, which
// otherwise look identical from outside the game. Found live, 2026-11-25:
// a plain network timeout kick on one bot was mistaken for a stuck
// training bug while spectating.
const reconnectingLabel = "reconnecting..."

// announceReconnecting overwrites playerName's task label with
// reconnectingLabel - call once, right when reconnectingEnvironment
// first detects the lost connection (before its own retry loop), not
// repeated per attempt. Fire-and-forget, same reasoning as every other
// label update in this file: never worth blocking recovery over.
func announceReconnecting(username string) {
	if taskScoreboardRCON == nil {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := updateTaskScoreboardLabel(ctx, taskScoreboardRCON, username, reconnectingLabel); err != nil {
			log.Printf("task-scoreboard: announcing %s's reconnect: %v", username, err)
		}
	}()
}

// restoreTaskLabelAfterReconnect looks up index's own last-recorded task
// (agentSnapshot.Task - whatever the most recent Reset before the
// disconnect set it to, dashboard.go) and reapplies it over
// reconnectingLabel, via the same registry.updateEpisode callback shape
// instrumentedEnvironment.Reset's own label update already uses to read
// Username alongside a field in one locked pass. Called once reconnect
// either succeeds or gives up for good (reconnecting_env.go) - on
// success, the label is correct again immediately rather than stuck on
// reconnectingLabel until whenever this episode happens to end on its
// own; on final failure the run is stopping anyway (recoverFromDisconnect
// already called stop()), so this is harmless, moot cleanup. A blank
// task (nothing ever recorded yet, e.g. a disconnect before this bot's
// very first episode) is left alone rather than writing an empty label.
func restoreTaskLabelAfterReconnect(registry *agentRegistry, index int, username string) {
	if taskScoreboardRCON == nil {
		return
	}
	var task string
	registry.updateEpisode(index, func(s *agentSnapshot) { task = s.Task })
	if task == "" {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := updateTaskScoreboardLabel(ctx, taskScoreboardRCON, username, task); err != nil {
			log.Printf("task-scoreboard: restoring %s's label to %q after reconnect: %v", username, task, err)
		}
	}()
}
