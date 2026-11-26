package main

import (
	"context"
	"fmt"
	"log"
	"sync"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/rl"
	"github.com/reallyoldfogie/mc-agent/models"
)

// agentExitTracker tells an isolated bot kick/crash from a systemic one
// (the MC server itself restarting, a host-sleep stall waking every
// socket dead at once, a shared-server gamerule/clone operation gone
// wrong) by counting how many DISTINCT agents have exited unexpectedly
// within a trailing window, against how many are connected in total. See
// reconnectingEnvironment's own doc comment for why that distinction
// matters: an isolated exit reconnects just the one bot and keeps
// training running; a systemic one is cheaper and more reliable to
// recover from with one clean full restart than by racing N individual
// reconnect attempts that are all likely doomed for the same underlying
// reason anyway.
//
// Counts distinct usernames, not raw exit events, specifically so one
// bot flapping (disconnect, reconnect, disconnect again) can never trip
// the threshold by itself - the request this exists for is "more than
// 50% of the agents", not "50 exit events from however many agents".
type agentExitTracker struct {
	mu       sync.Mutex
	window   time.Duration
	total    int
	lastExit map[string]time.Time
}

func newAgentExitTracker(total int, window time.Duration) *agentExitTracker {
	return &agentExitTracker{window: window, total: total, lastExit: make(map[string]time.Time)}
}

// setTotal updates how many agents "total" means, for when
// reconcileEnvCount actually changes the connected count. A nil receiver
// is a no-op so tests exercising reconcileEnvCount's early-return paths
// (which never need a tracker at all) can pass nil instead of a real one.
func (t *agentExitTracker) setTotal(n int) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.total = n
}

// reportExit records username exiting now and reports whether more than
// half of all connected agents - including this one - have exited within
// the trailing window, which is this tracker's sole signal to escalate
// from an individual reconnect to a full restart.
func (t *agentExitTracker) reportExit(username string, now time.Time) (escalate bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.lastExit[username] = now
	cutoff := now.Add(-t.window)
	count := 0
	for name, ts := range t.lastExit {
		if ts.Before(cutoff) {
			delete(t.lastExit, name)
			continue
		}
		count++
	}
	return count*2 > t.total
}

const (
	// trainingReconnectAttempts/trainingReconnectBackoff mirror
	// competitionReconnectAttempts/competitionReconnectBackoff
	// (competition_session.go) exactly - same mc-agent connectAgent
	// underneath, same reasonable budget for a transient network hiccup
	// or a vanilla "flying" kick to clear before giving up on this one
	// bot and falling back to a full restart.
	trainingReconnectAttempts = 5
	trainingReconnectBackoff  = 2 * time.Second
	// trainingExitTrackerWindow is "close succession" for the >50%
	// escalation check - long enough that a batch of near-simultaneous
	// kicks (the MC server restarting, a host-sleep stall) are all
	// counted together, short enough that the ordinary rate of isolated
	// kicks/timeouts (observed live: roughly one every 1-2 hours across
	// 16 bots) never comes close to tripping it by coincidence.
	trainingExitTrackerWindow = 90 * time.Second
)

// reconnectingEnvironment gives training the same per-agent recovery
// competition mode already had (see connectedEnvironment.reconnect's own
// doc comment - it was "competition-only" until this type existed): a
// dead connection is retried against a freshly reconnected bot in place,
// rather than tearing down the whole run over one kicked or crashed
// agent. Found live, 2026-11-21: watchForUnexpectedExit's old policy
// stopped the entire 16-bot run - and its whole in-progress epoch - on
// ANY single bot's ordinary network timeout, which happened roughly
// hourly and was costing a full reconnect-everything cycle every time for
// a problem that only ever affected one bot.
//
// Deliberately not the same shape as liveCompetitionSession's
// reconnectIfNeeded/reconnectAfterError (which wrap an entire per-
// competitor Train() call): cRL-go's collectRecurrentRolloutsPool/
// collectRolloutsPool already guarantee exactly one worker goroutine
// ever calls Step/Reset on a given persistent env at a time, so the
// retry only has to wrap this env's own Step/Reset - no session-level
// coordination needed. Step/Reset below call the embedded
// *instrumentedEnvironment's own Step/Reset as complete, independent
// top-level calls (lock acquired and released in full each time), never
// nested inside one another, so this never has to fight
// instrumentedEnvironment's own locking in replaceAgentEnvironment.
type reconnectingEnvironment struct {
	*instrumentedEnvironment

	mu       sync.Mutex
	agent    models.Agent
	username string

	reconnectFn          func(context.Context) (connectedEnvironment, error)
	updateDashboardAgent func(models.Agent)
	stop                 context.CancelFunc
	tracker              *agentExitTracker
}

func newReconnectingEnvironment(inst *instrumentedEnvironment, agent models.Agent, username string, reconnectFn func(context.Context) (connectedEnvironment, error), updateDashboardAgent func(models.Agent), stop context.CancelFunc, tracker *agentExitTracker) *reconnectingEnvironment {
	e := &reconnectingEnvironment{
		instrumentedEnvironment: inst,
		agent:                   agent,
		username:                username,
		reconnectFn:             reconnectFn,
		updateDashboardAgent:    updateDashboardAgent,
		stop:                    stop,
		tracker:                 tracker,
	}
	// instrumentedEnvironment's own Reset/Step failure-counting borrows
	// this wrapper's connectionLost check for its "reason" label (see
	// instrumentedEnvironment.connectionLost's own doc comment) - wired
	// here, in the one place a reconnectingEnvironment is ever built,
	// rather than leaving every call site responsible for remembering it.
	inst.connectionLost = e.connectionLost
	return e
}

func (e *reconnectingEnvironment) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	result, err := e.instrumentedEnvironment.Step(ctx, action)
	if err == nil || !e.connectionLost() {
		return result, err
	}
	if recErr := e.recoverFromDisconnect(ctx); recErr != nil {
		return result, err
	}
	return e.instrumentedEnvironment.Step(ctx, action)
}

func (e *reconnectingEnvironment) Reset(ctx context.Context) (rl.Observation, error) {
	obs, err := e.instrumentedEnvironment.Reset(ctx)
	if err == nil || !e.connectionLost() {
		return obs, err
	}
	if recErr := e.recoverFromDisconnect(ctx); recErr != nil {
		return obs, err
	}
	return e.instrumentedEnvironment.Reset(ctx)
}

// connectionLost reports whether the Step/Reset error that was just
// returned is actually this bot's connection dying, as opposed to some
// other, genuine environment error (a bad action, an rlenv bug, ...) that
// retrying would only repeat pointlessly - see recoverFromDisconnect's
// own doc comment for why that distinction matters.
func (e *reconnectingEnvironment) connectionLost() bool {
	e.mu.Lock()
	agent := e.agent
	e.mu.Unlock()
	if agent == nil {
		return false
	}
	select {
	case <-agent.Done():
		return true
	default:
		return false
	}
}

// recoverFromDisconnect reconnects this one agent in place, or escalates
// to a full restart - either because the exit tracker says this looks
// systemic (see agentExitTracker's own doc comment), or because this
// agent's own reconnect attempts were exhausted. Either way, the caller's
// own Step/Reset error is what actually propagates back to cRL-go on
// escalation - stop() just ensures the run as a whole ends afterward
// instead of limping forward on a now-permanently-dead agent.
func (e *reconnectingEnvironment) recoverFromDisconnect(ctx context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	// Another call may have already fixed this between the caller's own
	// connectionLost() check and this lock - Done() reads whichever
	// agent is current right now, not a stale local copy.
	select {
	case <-e.agent.Done():
	default:
		return nil
	}
	announceReconnecting(e.username)
	defer restoreTaskLabelAfterReconnect(e.registry, e.index, e.username)
	if escalate := e.tracker.reportExit(e.username, time.Now()); escalate {
		log.Printf("training agent %s exited unexpectedly and the exit tracker says this looks systemic (>50%% of agents in close succession) - stopping the run for a full restart instead of reconnecting individually", e.username)
		e.stop()
		return fmt.Errorf("training agent %s: exit tracker escalated to a full restart", e.username)
	}
	if e.reconnectFn == nil {
		e.stop()
		return fmt.Errorf("training agent %s: no reconnect available, stopping the run", e.username)
	}
	var lastErr error
	for attempt := 1; attempt <= trainingReconnectAttempts; attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		fresh, err := e.reconnectFn(ctx)
		if err == nil {
			old := e.agent
			e.agent = fresh.agent
			e.instrumentedEnvironment.replaceAgentEnvironment(fresh.env, healthProviderForAgent(fresh.agent), fresh.taskForEpisode, fresh.goalForEpisode, fresh.targetOffsetForEpisode)
			if e.updateDashboardAgent != nil {
				e.updateDashboardAgent(fresh.agent)
			}
			closeConnectedAgent(old)
			log.Printf("training agent %s reconnected on attempt %d/%d - resuming without a full restart", e.username, attempt, trainingReconnectAttempts)
			return nil
		}
		lastErr = err
		log.Printf("training agent %s reconnect attempt %d/%d failed: %v", e.username, attempt, trainingReconnectAttempts, err)
		if attempt < trainingReconnectAttempts {
			timer := time.NewTimer(trainingReconnectBackoff)
			select {
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			case <-timer.C:
			}
		}
	}
	log.Printf("training agent %s: reconnect attempts exhausted (%v) - stopping the run for a full restart", e.username, lastErr)
	e.stop()
	return fmt.Errorf("training agent %s: reconnect attempts exhausted: %w", e.username, lastErr)
}
