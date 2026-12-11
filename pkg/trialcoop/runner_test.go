package trialcoop

import (
	"context"
	"fmt"
	"testing"
)

// TestIsUnexpectedStopError_SeesThroughWrappedSentinels mirrors
// pkg/pvp/runner_test.go's identically-named test exactly - this package
// duplicates pvp.isUnexpectedStopError (unexported there) rather than
// importing it, so it needs its own regression coverage for the same
// live-found wrapped-sentinel bug that function's own doc comment
// describes.
func TestIsUnexpectedStopError_SeesThroughWrappedSentinels(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"bare deadline exceeded", context.DeadlineExceeded, false},
		{"bare canceled", context.Canceled, false},
		{"wrapped once", fmt.Errorf("ppo: resetting environment: %w", context.DeadlineExceeded), false},
		{
			"wrapped through the real live chain",
			fmt.Errorf("ppo: resetting environment: %w",
				fmt.Errorf("teleport %q: %w", "Bot",
					fmt.Errorf("rcon exec timeout: %w", context.DeadlineExceeded))),
			false,
		},
		{"wrapped canceled", fmt.Errorf("session %q: %w", "bot1", context.Canceled), false},
		{"genuine failure", fmt.Errorf("agent disconnected unexpectedly"), true},
		{"wrapped genuine failure", fmt.Errorf("trialcoop: participant %q: %w", "bot1", fmt.Errorf("agent disconnected")), true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := isUnexpectedStopError(c.err); got != c.want {
				t.Errorf("isUnexpectedStopError(%v) = %v, want %v", c.err, got, c.want)
			}
		})
	}
}

func TestC0RCON_ReturnsNilWhenNoneConnected(t *testing.T) {
	if got := c0RCON(map[string]*ConnectedParticipant{}, []CoopParticipant{{ID: "bot1"}}); got != nil {
		t.Fatalf("c0RCON = %v, want nil", got)
	}
}
