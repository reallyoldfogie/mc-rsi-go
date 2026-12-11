package trialcoop

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// fakeRCON is a minimal testenv.RCON backing a real testenv.RCONHelper via
// testenv.NewRCONHelper - the same established pattern as
// pkg/pvp/arena_test.go's own fakeRCON and
// cmd/rsi-train/trial_chamber_seed_test.go's fakeChamberRCON.
type fakeRCON struct {
	mu   sync.Mutex
	cmds []string
}

func (f *fakeRCON) Exec(ctx context.Context, cmd string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.cmds = append(f.cmds, cmd)
	return "", nil
}

func (f *fakeRCON) Close() error                        { return nil }
func (f *fakeRCON) Reconnect(ctx context.Context) error { return nil }

func (f *fakeRCON) commands() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.cmds...)
}

func newFakeRCONHelper() (testenv.RCONHelper, *fakeRCON) {
	f := &fakeRCON{}
	return testenv.NewRCONHelper(f, testenv.MinecraftVersion("1.21.11")), f
}

func TestChamberArena_ResetMatchIssuesForceloadCloneAndTeleport(t *testing.T) {
	rcon, fake := newFakeRCONHelper()
	arena := ChamberArena{
		RCON:             rcon,
		Source:           models.V3{X: 100, Y: 64, Z: 100},
		Destination:      models.V3{X: 500, Y: 70, Z: 500},
		Radius:           16,
		Height:           4,
		Depth:            3,
		ParticipantNames: []string{"Alice", "Bob"},
	}

	if err := arena.ResetMatch(context.Background()); err != nil {
		t.Fatalf("ResetMatch: %v", err)
	}

	cmds := fake.commands()
	wantPrefixesInOrder := []string{
		"forceload add 84 84 116 116",   // source
		"forceload add 484 484 516 516", // destination
		"tp Alice 500.00 79.00 500.00",  // lifted clear before the clone (Destination.Y + Height + liftClearMargin)
		"tp Bob 500.00 79.00 500.00",
		"clone 84 61 84 116 68 116 484 67 484 replace normal",
		"tp Alice 500.00 70.00 500.00",
		"tp Bob 500.00 70.00 500.00",
	}
	if len(cmds) != len(wantPrefixesInOrder) {
		t.Fatalf("commands = %v, want %d commands", cmds, len(wantPrefixesInOrder))
	}
	for i, want := range wantPrefixesInOrder {
		if cmds[i] != want {
			t.Errorf("commands[%d] = %q, want %q", i, cmds[i], want)
		}
	}
}

func TestChamberArena_ResetMatchPropagatesCloneError(t *testing.T) {
	rcon, _ := newFakeRCONHelperWithError("clone", "boom")
	arena := ChamberArena{
		RCON:        rcon,
		Source:      models.V3{X: 0, Y: 64, Z: 0},
		Destination: models.V3{X: 100, Y: 64, Z: 100},
		Radius:      4,
	}
	err := arena.ResetMatch(context.Background())
	if err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("ResetMatch error = %v, want wrapping %q", err, "boom")
	}
}

// erroringRCON fails any Exec call whose command contains substr.
type erroringRCON struct {
	substr string
	errMsg string
}

func (f *erroringRCON) Exec(ctx context.Context, cmd string) (string, error) {
	if strings.Contains(cmd, f.substr) {
		return "", &testError{f.errMsg}
	}
	return "", nil
}
func (f *erroringRCON) Close() error                        { return nil }
func (f *erroringRCON) Reconnect(ctx context.Context) error { return nil }

type testError struct{ msg string }

func (e *testError) Error() string { return e.msg }

func newFakeRCONHelperWithError(substr, errMsg string) (testenv.RCONHelper, *erroringRCON) {
	f := &erroringRCON{substr: substr, errMsg: errMsg}
	return testenv.NewRCONHelper(f, testenv.MinecraftVersion("1.21.11")), f
}
