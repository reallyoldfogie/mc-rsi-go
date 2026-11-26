package main

import (
	"context"
	"regexp"
	"strconv"
	"sync"
	"testing"
	"time"
)

// fakeProgressRCON implements testenv.RCON (structurally - this package
// only ever needs the Exec/Close/Reconnect it declares) with an
// artificial delay per Exec call, so a test can simulate RCON being
// slower than minibatches complete - the exact condition that exposed
// the out-of-order bug flushPhaseBossBarProgress exists to fix (see its
// own doc comment). Records every "bossbar set rsi_phase value N"
// command's own N in call order.
type fakeProgressRCON struct {
	mu          sync.Mutex
	delay       time.Duration
	seenValues  []int
	execCalls   int
	maxInFlight int
	inFlight    int
}

var bossBarValueRe = regexp.MustCompile(`^bossbar set rsi_phase value (\d+)$`)

func (f *fakeProgressRCON) Exec(_ context.Context, cmd string) (string, error) {
	f.mu.Lock()
	f.execCalls++
	f.inFlight++
	if f.inFlight > f.maxInFlight {
		f.maxInFlight = f.inFlight
	}
	f.mu.Unlock()

	if f.delay > 0 {
		time.Sleep(f.delay)
	}

	if m := bossBarValueRe.FindStringSubmatch(cmd); m != nil {
		n, _ := strconv.Atoi(m[1])
		f.mu.Lock()
		f.seenValues = append(f.seenValues, n)
		f.mu.Unlock()
	}

	f.mu.Lock()
	f.inFlight--
	f.mu.Unlock()
	return "", nil
}

func (f *fakeProgressRCON) Close() error                    { return nil }
func (f *fakeProgressRCON) Reconnect(context.Context) error { return nil }

// resetPhaseBossBarProgressForTest clears the package-level coalescing
// state between tests - phaseBossBarProgress and taskScoreboardRCON are
// both process-global (see each one's own doc comment for why), so tests
// that drive them must not leak state into one another.
func resetPhaseBossBarProgressForTest(t *testing.T) {
	t.Helper()
	phaseBossBarProgress.mu.Lock()
	phaseBossBarProgress.completed = 0
	phaseBossBarProgress.total = 0
	phaseBossBarProgress.pending = false
	phaseBossBarProgress.mu.Unlock()
	old := taskScoreboardRCON
	t.Cleanup(func() { taskScoreboardRCON = old })
}

// TestUpdatePhaseBossBarProgressCoalescesBurstsInOrder covers the
// 2026-11-25 fix: firing updatePhaseBossBarProgress far faster than the
// fake RCON can respond must never let a later (larger) value's RCON
// call complete before an earlier (smaller) one that was already in
// flight - the exact "immediately full" bug found live spectating, caused
// by the old one-goroutine-per-call version racing for rconClient.Exec's
// own serializing mutex in no particular order. Also asserts only one
// Exec call is ever in flight at a time (maxInFlight == 1 overall, i.e.
// 2 for the paired max+value commands of a single flush, never more),
// and that the final applied value is the last one supplied.
func TestUpdatePhaseBossBarProgressCoalescesBurstsInOrder(t *testing.T) {
	resetPhaseBossBarProgressForTest(t)
	fake := &fakeProgressRCON{delay: 5 * time.Millisecond}
	taskScoreboardRCON = fake

	const total = 50
	for completed := 1; completed <= total; completed++ {
		updatePhaseBossBarProgress(completed, total)
	}

	deadline := time.Now().Add(2 * time.Second)
	for {
		fake.mu.Lock()
		done := len(fake.seenValues) > 0 && fake.seenValues[len(fake.seenValues)-1] == total
		fake.mu.Unlock()
		if done || time.Now().After(deadline) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	fake.mu.Lock()
	defer fake.mu.Unlock()
	if len(fake.seenValues) == 0 {
		t.Fatal("expected at least one bossbar value update to have been applied")
	}
	last := fake.seenValues[0]
	for _, v := range fake.seenValues[1:] {
		if v < last {
			t.Fatalf("seenValues = %v: a later call applied a smaller value (%d) after an earlier, larger one (%d) - out of order", fake.seenValues, v, last)
		}
		last = v
	}
	if got := fake.seenValues[len(fake.seenValues)-1]; got != total {
		t.Fatalf("final applied value = %d, want %d (the last one supplied)", got, total)
	}
	if fake.maxInFlight > 2 {
		t.Fatalf("maxInFlight = %d, want at most 2 (one flush's own paired max+value calls) - coalescing let more than one flush run concurrently", fake.maxInFlight)
	}
	// With a 5ms delay per Exec and 50 calls fired essentially
	// instantaneously, an uncoalesced (one goroutine per call) version
	// would issue roughly 100 Exec calls (2 per flush x 50); coalescing
	// should collapse that dramatically.
	if fake.execCalls >= total*2 {
		t.Errorf("execCalls = %d: expected coalescing to issue far fewer than %d (2 per call, uncoalesced)", fake.execCalls, total*2)
	}
}

// TestUpdatePhaseBossBarProgressNoOpsWithoutRCON confirms the common
// case (no -shared-server, or setup failed) never panics or blocks.
func TestUpdatePhaseBossBarProgressNoOpsWithoutRCON(t *testing.T) {
	resetPhaseBossBarProgressForTest(t)
	taskScoreboardRCON = nil
	updatePhaseBossBarProgress(1, 10)
}
