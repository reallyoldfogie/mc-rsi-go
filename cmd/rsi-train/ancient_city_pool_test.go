package main

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

func TestAncientCityPoolCenters_SpacesAlongZFromBase(t *testing.T) {
	got := ancientCityPoolCenters([3]float64{100, 5, 200}, 3, 300)
	want := [][3]float64{
		{100, 5, 200},
		{100, 5, 500},
		{100, 5, 800},
	}
	if len(got) != len(want) {
		t.Fatalf("got %d centers, want %d: %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("center %d = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestIsWardenAvoidMobType(t *testing.T) {
	cases := []struct {
		mobType string
		want    bool
	}{
		{"warden", true},
		{"Warden", true},
		{"minecraft:warden", true},
		{"MINECRAFT:WARDEN", true},
		{"zombie", false},
		{"", false},
	}
	for _, c := range cases {
		if got := isWardenAvoidMobType(c.mobType); got != c.want {
			t.Errorf("isWardenAvoidMobType(%q) = %v, want %v", c.mobType, got, c.want)
		}
	}
}

func TestAncientCityPool_AcquireReleaseRoundTrip(t *testing.T) {
	layouts := []*ancientCityLayout{
		{AnchorPos: [3]float64{0, 0, 0}},
		{AnchorPos: [3]float64{1, 0, 0}},
	}
	pool := newAncientCityPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))

	idx1, layout1, ok := pool.acquire(rng)
	if !ok {
		t.Fatalf("first acquire: ok = false, want true")
	}
	idx2, layout2, ok := pool.acquire(rng)
	if !ok {
		t.Fatalf("second acquire: ok = false, want true")
	}
	if idx1 == idx2 {
		t.Fatalf("both acquires returned the same index %d", idx1)
	}
	if layout1 == layout2 {
		t.Fatalf("both acquires returned the same layout")
	}
	if _, _, ok := pool.acquire(rng); ok {
		t.Fatalf("third acquire with both chambers occupied: ok = true, want false")
	}
	pool.release(idx1)
	idx3, _, ok := pool.acquire(rng)
	if !ok {
		t.Fatalf("acquire after release: ok = false, want true")
	}
	if idx3 != idx1 {
		t.Fatalf("acquire after releasing idx %d returned idx %d", idx1, idx3)
	}
	pool.release(-1) // must be a no-op, not a panic
}

func TestApplyAncientCityAssignment_AvoidWardenSetsResetOrigin(t *testing.T) {
	layouts := []*ancientCityLayout{
		{AnchorPos: [3]float64{10, -30, 20}},
	}
	pool := newAncientCityPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override := rlenv.TaskOverride{AvoidTargetMobType: "minecraft:warden"}
	layout := applyAncientCityAssignment(&override, "avoid", pool, rng, &held)
	if layout == nil {
		t.Fatalf("applyAncientCityAssignment returned nil for an avoid-warden episode")
	}
	if override.ResetOrigin == nil || *override.ResetOrigin != [3]float64{10, -29, 20} {
		t.Errorf("ResetOrigin = %v, want &{10,-29,20} (one block above AnchorPos)", override.ResetOrigin)
	}
	if !override.SkipAreaReset {
		t.Errorf("SkipAreaReset = false, want true on an actual chamber assignment")
	}
	if !override.SkipResetJitter {
		t.Errorf("SkipResetJitter = false, want true on an actual chamber assignment")
	}
	if held != 0 {
		t.Errorf("held = %d, want 0", held)
	}
}

func TestApplyAncientCityAssignment_NonWardenAvoidLeavesOverrideUntouched(t *testing.T) {
	layouts := []*ancientCityLayout{{AnchorPos: [3]float64{10, -30, 20}}}
	pool := newAncientCityPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override := rlenv.TaskOverride{AvoidTargetMobType: "minecraft:zombie"}
	layout := applyAncientCityAssignment(&override, "avoid", pool, rng, &held)
	if layout != nil {
		t.Fatalf("applyAncientCityAssignment returned a non-nil layout for a non-warden avoid episode")
	}
	if override.ResetOrigin != nil {
		t.Errorf("ResetOrigin = %v, want nil", override.ResetOrigin)
	}
	if held != -1 {
		t.Errorf("held = %d, want -1", held)
	}
}

func TestApplyAncientCityAssignment_UnrelatedTaskKindLeavesOverrideUntouched(t *testing.T) {
	layouts := []*ancientCityLayout{{AnchorPos: [3]float64{10, -30, 20}}}
	pool := newAncientCityPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override := rlenv.TaskOverride{CombatTargetMobType: "minecraft:zombie"}
	layout := applyAncientCityAssignment(&override, "trial_spawner_clear", pool, rng, &held)
	if layout != nil {
		t.Fatalf("applyAncientCityAssignment returned a non-nil layout for an unrelated task kind")
	}
	if override.ResetOrigin != nil || override.SkipAreaReset || override.SkipResetJitter {
		t.Errorf("override was mutated for an unrelated task kind: %+v", override)
	}
}

func TestApplyAncientCityAssignment_ReleasesPreviouslyHeldChamberBeforeNewDraw(t *testing.T) {
	layouts := []*ancientCityLayout{{AnchorPos: [3]float64{0, 0, 0}}}
	pool := newAncientCityPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override1 := rlenv.TaskOverride{AvoidTargetMobType: "warden"}
	if layout := applyAncientCityAssignment(&override1, "avoid", pool, rng, &held); layout == nil {
		t.Fatalf("first applyAncientCityAssignment returned nil - expected the only chamber to be free")
	}
	if held != 0 {
		t.Fatalf("held = %d after first draw, want 0", held)
	}

	override2 := rlenv.TaskOverride{}
	if layout := applyAncientCityAssignment(&override2, "mine_buried", pool, rng, &held); layout != nil {
		t.Fatalf("second applyAncientCityAssignment (mine_buried) returned a non-nil layout")
	}
	if held != -1 {
		t.Fatalf("held = %d after a non-chamber episode, want -1 (released)", held)
	}

	override3 := rlenv.TaskOverride{AvoidTargetMobType: "warden"}
	if layout := applyAncientCityAssignment(&override3, "avoid", pool, rng, &held); layout == nil {
		t.Fatalf("third applyAncientCityAssignment returned nil - the one chamber should have been released by the second call")
	}
}

func TestApplyAncientCityAssignment_PoolExhaustedFallsBackToNilResetOrigin(t *testing.T) {
	layouts := []*ancientCityLayout{{AnchorPos: [3]float64{0, 0, 0}}}
	pool := newAncientCityPool(layouts)
	rngA := rand.New(rand.NewPCG(1, 1))
	rngB := rand.New(rand.NewPCG(2, 2))
	heldA, heldB := -1, -1

	overrideA := rlenv.TaskOverride{AvoidTargetMobType: "warden"}
	if layout := applyAncientCityAssignment(&overrideA, "avoid", pool, rngA, &heldA); layout == nil {
		t.Fatalf("bot A's applyAncientCityAssignment returned nil - expected to win the only chamber")
	}

	overrideB := rlenv.TaskOverride{AvoidTargetMobType: "warden"}
	layout := applyAncientCityAssignment(&overrideB, "avoid", pool, rngB, &heldB)
	if layout != nil {
		t.Fatalf("bot B's applyAncientCityAssignment returned a non-nil layout - the one chamber is already held by bot A")
	}
	if overrideB.ResetOrigin != nil || overrideB.SkipAreaReset || overrideB.SkipResetJitter {
		t.Errorf("bot B's override was mutated on pool exhaustion: %+v", overrideB)
	}
	if heldB != -1 {
		t.Errorf("heldB = %d, want -1", heldB)
	}
}

func TestApplyAncientCityAssignment_NilPoolIsNoOp(t *testing.T) {
	held := -1
	override := rlenv.TaskOverride{AvoidTargetMobType: "warden"}
	layout := applyAncientCityAssignment(&override, "avoid", nil, rand.New(rand.NewPCG(1, 1)), &held)
	if layout != nil {
		t.Fatalf("applyAncientCityAssignment with a nil pool returned a non-nil layout")
	}
	if override.ResetOrigin != nil {
		t.Fatalf("applyAncientCityAssignment with a nil pool mutated override: %+v", override)
	}
}

func TestAncientCityPoolSeeder_SkipsResetWhenNoChamberActive(t *testing.T) {
	_, fake := newFakeChamberRCONHelper()
	fallbackCalled := false
	seeder := ancientCityPoolSeeder("", "", testenv.MinecraftVersion("1.21.11"), func() *ancientCityLayout { return nil }, func(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
		fallbackCalled = true
		return nil
	})
	if err := seeder(context.Background(), nil, rlenv.Config{}); err != nil {
		t.Fatalf("seeder: %v", err)
	}
	if !fallbackCalled {
		t.Fatalf("fallback was not called when no chamber was active")
	}
	if len(fake.commands()) != 0 {
		t.Fatalf("expected no RCON commands when no chamber is active, got %v", fake.commands())
	}
}

func TestFindCachedAncientCityLayout_MatchesByExactCenter(t *testing.T) {
	a := &ancientCityLayout{Center: [3]float64{0, 0, 0}, AnchorPos: [3]float64{1, 1, 1}}
	b := &ancientCityLayout{Center: [3]float64{0, 0, 300}, AnchorPos: [3]float64{2, 2, 2}}
	cached := []*ancientCityLayout{a, b}

	if got := findCachedAncientCityLayout(cached, [3]float64{0, 0, 300}); got != b {
		t.Errorf("findCachedAncientCityLayout(..., {0,0,300}) = %v, want the entry for b", got)
	}
	if got := findCachedAncientCityLayout(cached, [3]float64{0, 0, 999}); got != nil {
		t.Errorf("findCachedAncientCityLayout(..., {0,0,999}) = %v, want nil", got)
	}
}
