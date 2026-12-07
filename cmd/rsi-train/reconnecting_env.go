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
	// roundBoundaryCycleStagger spaces out cycleConnection calls across a
	// round's bots, so reclaiming memory at a round boundary doesn't throw
	// a burst of simultaneous relogins (handshake + full chunk resend) at
	// an already memory-constrained MC server. Set to 75% of a single
	// reconnect's own observed median duration - measured live,
	// 2026-12-07, by pairing every "reconnecting..."/"reconnected on
	// attempt" log line across this run's full history (386 samples):
	// median 6s, p90 8s, mean 5.5s, one 35s outlier. 75% of the median
	// (4.5s) comfortably outlasts the typical case without stretching a
	// 12-bot cycle out by minutes chasing the rare slow tail.
	roundBoundaryCycleStagger = 4500 * time.Millisecond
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
//
// Also runs its own watchLiveness watchdog (started in
// newReconnectingEnvironment, see that doc comment) alongside the
// synchronous Step/Reset path above - found live, 2026-11-30/12-01
// (docs/bugs/disconnect-recovery-nested-retries-slow.md's recurrence),
// that the synchronous path alone can go unconsulted for the better
// part of 40 minutes: connectionLost() is only ever checked once the
// wrapped Step/Reset call *returns* an error, and instrumentedEnvironment's
// own 6x Reset retry plus rlenv.Environment.Reset's own 3x inner retry
// (each "succeeding" at the RCON layer against a definitely-dead
// connection) can keep that call from returning at all for a very long
// time. The watchdog doesn't replace that path - it just gives it a
// context it can actually act on partway through, instead of only after.
type reconnectingEnvironment struct {
	*instrumentedEnvironment

	mu       sync.Mutex
	agent    models.Agent
	username string

	reconnectFn          func(context.Context) (connectedEnvironment, error)
	updateDashboardAgent func(models.Agent)
	stop                 context.CancelFunc
	tracker              *agentExitTracker

	// activeCancel cancels the context currently passed to whichever
	// instrumentedEnvironment Step/Reset call is in flight right now, if
	// any - nil whenever no call is in flight. Set and cleared only by
	// withLivenessWatchdog (always under mu); read only by watchLiveness.
	activeCancel context.CancelFunc
}

func newReconnectingEnvironment(ctx context.Context, inst *instrumentedEnvironment, agent models.Agent, username string, reconnectFn func(context.Context) (connectedEnvironment, error), updateDashboardAgent func(models.Agent), stop context.CancelFunc, tracker *agentExitTracker, stopWatch <-chan struct{}) *reconnectingEnvironment {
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
	go e.watchLiveness(ctx, stopWatch)
	return e
}

// withLivenessWatchdog runs fn with a context derived from ctx that
// watchLiveness can cancel the instant it notices e.agent.Done() close -
// regardless of how deep inside fn (agent.TeleportTo's or
// waitForChunkLoaded's own poll loops in mc-agent/agent/rl_seed.go,
// rlenv.Environment.Reset's outer retry, instrumentedEnvironment.Reset's
// outer retry) that moment finds it. Every one of those layers already
// selects on ctx.Done() instead of blindly sleeping (confirmed by
// reading each one investigating the 2026-11-30/12-01 recurrence of
// docs/bugs/disconnect-recovery-nested-retries-slow.md) - they just
// never had a ctx that anything actually cancelled on a dead connection.
// This is what gives Step/Reset that ctx, scoped to exactly the one call
// in flight so a cancellation here can never reach any other agent's
// env.
//
// Registering/clearing activeCancel happens around fn, not inside it, so
// a call that returns normally (success or an unrelated error) leaves
// nothing for a later, unrelated watchdog tick to cancel.
func withLivenessWatchdog[T any](e *reconnectingEnvironment, ctx context.Context, fn func(context.Context) (T, error)) (T, error) {
	callCtx, cancel := context.WithCancel(ctx)
	e.mu.Lock()
	e.activeCancel = cancel
	e.mu.Unlock()
	result, err := fn(callCtx)
	e.mu.Lock()
	e.activeCancel = nil
	e.mu.Unlock()
	cancel()
	return result, err
}

// watchdogPollInterval is how often watchLiveness checks the current
// agent's liveness. Far tighter than anything this exists to catch
// (minutes of nested-retry cascade - see watchLiveness's own doc
// comment), and cheap enough for one goroutine per agent (16-ish,
// typically) to poll this often indefinitely.
const watchdogPollInterval = 200 * time.Millisecond

// watchLiveness is reconnectingEnvironment's own independent watchdog,
// built from the operator's own suggestion (2026-12-01) and modeled on
// the Minecraft server's own "Server Watchdog" thread (see mc-agent's
// docs/bugs/teleportto-position-sync-unreliable-under-load.md for that
// one): something that notices a dead connection on its own schedule,
// instead of waiting for it to surface as a Step/Reset error through
// however many nested retry layers happen to be mid-flight. See
// docs/bugs/disconnect-recovery-nested-retries-slow.md's 2026-11-30/
// 12-01 recurrence for why that wait can be unbounded in practice (39m41s
// observed) even though agent.Done() itself closed within the same
// instant the connection actually died.
//
// Polls rather than selecting directly on agent.Done() in a loop,
// specifically so it naturally picks up a fresh agent (and that agent's
// own fresh Done()) after recoverFromDisconnect swaps e.agent - re-
// reading e.agent every tick is enough, no separate "the agent changed"
// signal needed. Cancelling activeCancel when it's nil (no call in
// flight right now) or when it's already been cancelled is always a
// harmless no-op, so this never needs to track whether a given dead
// agent has already been "handled" - it can just keep firing every tick
// until recoverFromDisconnect finally swaps in a live one.
//
// Exits on ctx (the whole run ending) or stopWatch (this one environment
// being torn down intentionally by reconcileEnvCount's scale-down path -
// see connectedEnvironment.stopWatch's own doc comment) closing, same
// two exit conditions watchForUnexpectedExit already uses for the
// competition-mode equivalent of this watchdog.
func (e *reconnectingEnvironment) watchLiveness(ctx context.Context, stopWatch <-chan struct{}) {
	ticker := time.NewTicker(watchdogPollInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-stopWatch:
			return
		case <-ticker.C:
		}
		e.mu.Lock()
		agent := e.agent
		cancel := e.activeCancel
		e.mu.Unlock()
		if agent == nil || cancel == nil {
			continue
		}
		done := agent.Done()
		if done == nil {
			continue
		}
		select {
		case <-done:
			cancel()
		default:
		}
	}
}

func (e *reconnectingEnvironment) Step(ctx context.Context, action rl.Action) (rl.StepResult, error) {
	result, err := withLivenessWatchdog(e, ctx, func(callCtx context.Context) (rl.StepResult, error) {
		return e.instrumentedEnvironment.Step(callCtx, action)
	})
	if err == nil || !e.connectionLost() {
		return result, err
	}
	if recErr := e.recoverFromDisconnect(ctx); recErr != nil {
		return result, err
	}
	// recoverFromDisconnect just replaced the wrapped environment with a
	// fresh one (replaceAgentEnvironment) that has never had Reset called
	// on it - retrying with another Step here, as this used to do, hit
	// rlenv's own "Step called before Reset" guard on every single
	// reconnect-mid-episode, which ppo/leapfrog treat as a fatal error
	// with no recovery, taking the whole run down (found 2026-12-01
	// chasing what looked like an external SIGTERM crash loop - this
	// was the actual root cause nearly every time). Reporting Done instead
	// ends this one trajectory early, exactly like any other truncation;
	// collectRecurrentTrajectoryFromEnv's own Reset at the start of its
	// next call is what actually initializes the fresh environment.
	return rl.StepResult{Done: true}, nil
}

func (e *reconnectingEnvironment) Reset(ctx context.Context) (rl.Observation, error) {
	obs, err := withLivenessWatchdog(e, ctx, func(callCtx context.Context) (rl.Observation, error) {
		return e.instrumentedEnvironment.Reset(callCtx)
	})
	if err == nil || !e.connectionLost() {
		return obs, err
	}
	if recErr := e.recoverFromDisconnect(ctx); recErr != nil {
		return obs, err
	}
	return withLivenessWatchdog(e, ctx, func(callCtx context.Context) (rl.Observation, error) {
		return e.instrumentedEnvironment.Reset(callCtx)
	})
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
	if err := e.attemptReconnectAndSwap(ctx, "resuming without a full restart"); err != nil {
		log.Printf("training agent %s: reconnect attempts exhausted - stopping the run for a full restart: %v", e.username, err)
		e.stop()
		return err
	}
	return nil
}

// attemptReconnectAndSwap tries up to trainingReconnectAttempts times
// (with trainingReconnectBackoff between attempts) to get a fresh agent
// via e.reconnectFn and swap it in for e.agent - the reconnect-and-swap
// sequence shared by recoverFromDisconnect (an unplanned exit) and
// cycleConnection (a deliberate, healthy retirement - see its own doc
// comment for why that exists at all). reason only labels the log lines
// so they read sensibly for either caller. Must be called with e.mu
// already held. Deliberately does not touch e.tracker or call e.stop on
// exhaustion - the two callers want different things to happen when
// every attempt fails, so that decision is left to them.
func (e *reconnectingEnvironment) attemptReconnectAndSwap(ctx context.Context, reason string) error {
	if e.reconnectFn == nil {
		return fmt.Errorf("training agent %s: no reconnect available", e.username)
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
			log.Printf("training agent %s reconnected on attempt %d/%d (%s)", e.username, attempt, trainingReconnectAttempts, reason)
			return nil
		}
		lastErr = err
		log.Printf("training agent %s reconnect attempt %d/%d failed (%s): %v", e.username, attempt, trainingReconnectAttempts, reason, err)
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
	return fmt.Errorf("training agent %s: reconnect attempts exhausted (%s): %w", e.username, reason, lastErr)
}

// cycleConnection proactively retires this bot's current, still-healthy
// connection and replaces it with a fresh one. Called at a round
// boundary (see runRecurrentRounds) specifically to reclaim
// per-connection memory that accumulates over a long-lived session -
// mc-agent's world.Manager block-override map chief among it (see
// mc-agent's own history, 2026-12-07 heap-snapshot analysis). A full
// relogin re-derives this bot's whole world view from the server's own
// current state instead of trying to selectively decide which
// accumulated state is "stale" - the correctness-risk-free alternative
// to a TTL-based eviction inside world.Manager itself, which would have
// risked discarding block overrides that were still accurate simply
// because nothing had touched them in a while (a real problem for any
// long-running non-training use of mc-agent, not just this one).
//
// Deliberately does not call e.tracker.reportExit, unlike
// recoverFromDisconnect: every bot gets cycled at (close to) the same
// round boundary, which is exactly the "more than half of all agents
// exited in close succession" signature agentExitTracker exists to
// escalate to a full restart - reporting these as exits would trip that
// escalation on essentially every round. This isn't an exit; the agent
// being retired is still alive and well right up until this swaps it
// out.
//
// On failure, logs and returns the error rather than stopping the run -
// a proactive cleanup that can't complete right now (e.g. the MC server
// is briefly unreachable) should leave the existing, still-working
// connection in place and simply try again at the next round boundary,
// not take training down.
func (e *reconnectingEnvironment) cycleConnection(ctx context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	announceReconnecting(e.username)
	defer restoreTaskLabelAfterReconnect(e.registry, e.index, e.username)
	if err := e.attemptReconnectAndSwap(ctx, "proactive round-boundary cycle"); err != nil {
		log.Printf("training agent %s: proactive round-boundary reconnect failed, keeping existing connection: %v", e.username, err)
		return err
	}
	return nil
}
