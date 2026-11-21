package main

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

// agentExitTracker is pure logic (no live mc-agent connection involved),
// unlike reconnectingEnvironment itself - see its own doc comment and
// envcount_test.go's for why that one isn't unit-tested against a
// hand-rolled models.Agent fake here, consistent with how
// liveCompetitionSession's own reconnect logic (competition_session.go)
// already relies on this repo's integration suites rather than a unit
// fake for the same reason.

func TestAgentExitTracker_SingleExitNeverEscalates(t *testing.T) {
	tr := newAgentExitTracker(16, time.Minute)
	now := time.Now()

	escalate := tr.reportExit("bot-1", now)

	assert.False(t, escalate, "one exit out of 16 agents must never look systemic")
}

// TestAgentExitTracker_ExactlyHalfDoesNotEscalate pins the boundary: "more
// than 50%" (what the user asked for) means strictly greater than half,
// not greater-or-equal - 8 of 16 agents exiting together is serious, but
// still not a majority.
func TestAgentExitTracker_ExactlyHalfDoesNotEscalate(t *testing.T) {
	tr := newAgentExitTracker(16, time.Minute)
	now := time.Now()

	var escalate bool
	for i := 0; i < 8; i++ {
		escalate = tr.reportExit(botName(i), now)
	}

	assert.False(t, escalate, "exactly 8 of 16 (50%%) must not escalate - only strictly more than half should")
}

func TestAgentExitTracker_MoreThanHalfEscalates(t *testing.T) {
	tr := newAgentExitTracker(16, time.Minute)
	now := time.Now()

	for i := 0; i < 8; i++ {
		tr.reportExit(botName(i), now)
	}
	escalate := tr.reportExit(botName(8), now)

	assert.True(t, escalate, "9 of 16 (56%%) distinct agents exiting together must escalate to a full restart")
}

func TestAgentExitTracker_OneFlappingAgentNeverEscalatesAlone(t *testing.T) {
	tr := newAgentExitTracker(16, time.Minute)
	now := time.Now()

	// The same single bot disconnecting and "exiting" repeatedly must
	// never, by itself, look like more than one agent being down - this
	// is exactly why the tracker counts distinct usernames, not raw
	// events (see its own doc comment).
	for i := 0; i < 20; i++ {
		escalate := tr.reportExit("flapping-bot", now.Add(time.Duration(i)*time.Second))
		assert.False(t, escalate, "one bot flapping repeatedly must never escalate on its own")
	}
}

func TestAgentExitTracker_ExitsOutsideTheWindowDontCount(t *testing.T) {
	tr := newAgentExitTracker(16, 30*time.Second)
	base := time.Now()

	for i := 0; i < 8; i++ {
		tr.reportExit(botName(i), base)
	}
	// All 8 are now stale by the time this one is reported, well outside
	// the 30s window, so this must look like the only live exit - not the
	// 9th of a cluster of 9.
	escalate := tr.reportExit(botName(8), base.Add(time.Minute))

	assert.False(t, escalate, "exits well outside the window must be pruned, not counted toward escalation")
}

func TestAgentExitTracker_SetTotalChangesTheEscalationThreshold(t *testing.T) {
	tr := newAgentExitTracker(16, time.Minute)
	now := time.Now()
	for i := 0; i < 3; i++ {
		tr.reportExit(botName(i), now)
	}

	// Shrunk to 4 total agents (e.g. reconcileEnvCount scaled down) -
	// the same 3 distinct exits already on record are now more than half
	// of a smaller total, so the very next report must escalate.
	tr.setTotal(4)

	escalate := tr.reportExit(botName(3), now)
	assert.True(t, escalate, "setTotal must actually change what counts as a majority")
}

func TestAgentExitTracker_NilReceiverSetTotalIsANoop(t *testing.T) {
	var tr *agentExitTracker
	assert.NotPanics(t, func() { tr.setTotal(5) }, "reconcileEnvCount's test fixtures pass a nil tracker on paths that never report an exit")
}

func botName(i int) string {
	return "bot-" + string(rune('a'+i))
}
