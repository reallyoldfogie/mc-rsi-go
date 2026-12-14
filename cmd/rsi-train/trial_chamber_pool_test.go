package main

import (
	"context"
	"math/rand/v2"
	"sync"
	"testing"

	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

func TestTrialChamberPoolCenters_SpacesAlongZFromBase(t *testing.T) {
	got := trialChamberPoolCenters([3]float64{100, 5, 200}, 3, 300)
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

func TestTrialChamberPool_AcquireReleaseRoundTrip(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{0, 0, 0}},
		{SpawnerPos: [3]float64{1, 0, 0}},
	}
	pool := newTrialChamberPool(layouts)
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
		t.Fatalf("both acquires returned the same index %d - should have drawn the two distinct chambers", idx1)
	}
	if layout1 == layout2 {
		t.Fatalf("both acquires returned the same layout - should be distinct")
	}

	if _, _, ok := pool.acquire(rng); ok {
		t.Fatalf("third acquire with both chambers occupied: ok = true, want false (pool exhausted)")
	}

	pool.release(idx1)
	idx3, _, ok := pool.acquire(rng)
	if !ok {
		t.Fatalf("acquire after release: ok = false, want true")
	}
	if idx3 != idx1 {
		t.Fatalf("acquire after releasing idx %d returned idx %d, want the same one back (only one was free)", idx1, idx3)
	}

	// idx < 0 (held's own "nothing held" sentinel) must be a no-op, not
	// a panic.
	pool.release(-1)
}

func TestTrialChamberPool_AcquireIsRaceFreeUnderConcurrency(t *testing.T) {
	const n = 8
	layouts := make([]*realTrialChamberLayout, n)
	for i := range layouts {
		layouts[i] = &realTrialChamberLayout{SpawnerPos: [3]float64{float64(i), 0, 0}}
	}
	pool := newTrialChamberPool(layouts)

	var wg sync.WaitGroup
	results := make(chan int, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(seed uint64) {
			defer wg.Done()
			rng := rand.New(rand.NewPCG(seed, seed))
			idx, _, ok := pool.acquire(rng)
			if !ok {
				t.Errorf("acquire %d: ok = false, want true (pool has exactly %d slots for %d callers)", seed, n, n)
				return
			}
			results <- idx
		}(uint64(i))
	}
	wg.Wait()
	close(results)

	seen := map[int]bool{}
	for idx := range results {
		if seen[idx] {
			t.Fatalf("index %d acquired twice - acquire is not safe under concurrency", idx)
		}
		seen[idx] = true
	}
	if len(seen) != n {
		t.Fatalf("got %d distinct indices, want %d", len(seen), n)
	}
}

func TestApplyChamberAssignment_SpawnerKindOverridesResetOriginAndMobType(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{10, -30, 20}, VaultPos: [3]float64{15, -30, 25}, MobType: "minecraft:husk"},
	}
	pool := newTrialChamberPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override := rlenv.TaskOverride{CombatTargetMobType: "minecraft:zombie"}
	layout := applyChamberAssignment(&override, "trial_spawner_clear", pool, rng, &held)
	if layout == nil {
		t.Fatalf("applyChamberAssignment returned nil layout for a chamber-using task kind")
	}
	if override.ResetOrigin == nil || *override.ResetOrigin != [3]float64{10, -30, 20} {
		t.Errorf("ResetOrigin = %v, want &{10,-30,20} (the chamber's SpawnerPos)", override.ResetOrigin)
	}
	if override.CombatTargetMobType != "minecraft:husk" {
		t.Errorf("CombatTargetMobType = %q, want %q (the chamber's own discovered mob type, not the curriculum's sampled default)", override.CombatTargetMobType, "minecraft:husk")
	}
	if !override.SkipAreaReset {
		t.Errorf("SkipAreaReset = false, want true on an actual chamber assignment (so a mixed curriculum's cloneArea/clearArea never runs onto this chamber)")
	}
	if !override.SkipResetJitter {
		t.Errorf("SkipResetJitter = false, want true on an actual chamber assignment (so -auto-reset-origin's own jitter never perturbs this teleport into the surrounding terrain)")
	}
	if held != 0 {
		t.Errorf("held = %d, want 0 (the one chamber's index)", held)
	}
}

func TestApplyChamberAssignment_VaultKindPointsAtVaultApproachTileNotVaultPosItself(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{10, -30, 20}, VaultPos: [3]float64{15, -30, 25}, VaultFacing: "south", MobType: "minecraft:husk"},
	}
	pool := newTrialChamberPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	var override rlenv.TaskOverride
	layout := applyChamberAssignment(&override, "unlock_vault", pool, rng, &held)
	if layout == nil {
		t.Fatalf("applyChamberAssignment returned nil layout for unlock_vault")
	}
	// VaultPos itself is solid (the vault block) - the walkable approach
	// tile is one block south (+Z) of it, per VaultFacing. See
	// vaultApproachPos's own doc comment for why ResetOrigin must never
	// be VaultPos directly: it suffocates the bot ("death.attack.inWall")
	// before the episode can ever use the vault.
	if override.ResetOrigin == nil || *override.ResetOrigin != [3]float64{15, -30, 26} {
		t.Errorf("ResetOrigin = %v, want &{15,-30,26} (one block south of VaultPos, its facing direction)", override.ResetOrigin)
	}
	if override.CombatTargetMobType != "" {
		t.Errorf("CombatTargetMobType = %q, want empty - unlock_vault has no mob to fight", override.CombatTargetMobType)
	}
	if !override.SkipAreaReset {
		t.Errorf("SkipAreaReset = false, want true on an actual chamber assignment")
	}
	if !override.SkipResetJitter {
		t.Errorf("SkipResetJitter = false, want true - the approach tile is one block wide with solid terrain on every other side, no tolerance for -auto-reset-origin's own jitter")
	}
}

func TestVaultApproachPos(t *testing.T) {
	vaultPos := [3]float64{15, -30, 25}
	cases := []struct {
		facing string
		want   [3]float64
	}{
		{"north", [3]float64{15, -30, 24}},
		{"south", [3]float64{15, -30, 26}},
		{"east", [3]float64{16, -30, 25}},
		{"west", [3]float64{14, -30, 25}},
		{"", vaultPos}, // unrecognized facing: left unchanged, not guessed
	}
	for _, c := range cases {
		if got := vaultApproachPos(vaultPos, c.facing); got != c.want {
			t.Errorf("vaultApproachPos(%v, %q) = %v, want %v", vaultPos, c.facing, got, c.want)
		}
	}
}

func TestApplyChamberAssignment_UnrelatedTaskKindLeavesOverrideUntouched(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{10, -30, 20}, VaultPos: [3]float64{15, -30, 25}, MobType: "minecraft:husk"},
	}
	pool := newTrialChamberPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	override := rlenv.TaskOverride{CombatTargetMobType: "minecraft:zombie"}
	layout := applyChamberAssignment(&override, "mine_buried", pool, rng, &held)
	if layout != nil {
		t.Fatalf("applyChamberAssignment returned a non-nil layout for an unrelated task kind")
	}
	if override.ResetOrigin != nil {
		t.Errorf("ResetOrigin = %v, want nil - mine_buried doesn't use the chamber pool", override.ResetOrigin)
	}
	if override.CombatTargetMobType != "minecraft:zombie" {
		t.Errorf("CombatTargetMobType = %q, want untouched %q", override.CombatTargetMobType, "minecraft:zombie")
	}
	if override.SkipAreaReset {
		t.Errorf("SkipAreaReset = true, want false - mine_buried needs its own cloneArea/clearArea to run normally")
	}
	if override.SkipResetJitter {
		t.Errorf("SkipResetJitter = true, want false - mine_buried needs -auto-reset-origin's own jitter to run normally")
	}
	if held != -1 {
		t.Errorf("held = %d, want -1 (nothing acquired)", held)
	}
}

func TestApplyChamberAssignment_ReleasesPreviouslyHeldChamberBeforeNewDraw(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{0, 0, 0}, MobType: "minecraft:zombie"},
	}
	pool := newTrialChamberPool(layouts)
	rng := rand.New(rand.NewPCG(1, 1))
	held := -1

	var override1 rlenv.TaskOverride
	if layout := applyChamberAssignment(&override1, "trial_spawner_clear", pool, rng, &held); layout == nil {
		t.Fatalf("first applyChamberAssignment returned nil - expected the only chamber to be free")
	}
	if held != 0 {
		t.Fatalf("held = %d after first draw, want 0", held)
	}

	// A second episode whose task doesn't use the pool must release the
	// held chamber (so a THIRD episode's own trial_spawner_clear draw can
	// reacquire the same one), even though this call itself draws nothing.
	var override2 rlenv.TaskOverride
	if layout := applyChamberAssignment(&override2, "mine_buried", pool, rng, &held); layout != nil {
		t.Fatalf("second applyChamberAssignment (mine_buried) returned a non-nil layout")
	}
	if held != -1 {
		t.Fatalf("held = %d after a non-chamber episode, want -1 (released)", held)
	}

	var override3 rlenv.TaskOverride
	if layout := applyChamberAssignment(&override3, "trial_spawner_clear", pool, rng, &held); layout == nil {
		t.Fatalf("third applyChamberAssignment returned nil - the one chamber should have been released by the second call and so be free again")
	}
}

func TestApplyChamberAssignment_PoolExhaustedFallsBackToNilResetOrigin(t *testing.T) {
	layouts := []*realTrialChamberLayout{
		{SpawnerPos: [3]float64{0, 0, 0}, MobType: "minecraft:zombie"},
	}
	pool := newTrialChamberPool(layouts)
	rngA := rand.New(rand.NewPCG(1, 1))
	rngB := rand.New(rand.NewPCG(2, 2))
	heldA, heldB := -1, -1

	var overrideA rlenv.TaskOverride
	if layout := applyChamberAssignment(&overrideA, "trial_spawner_clear", pool, rngA, &heldA); layout == nil {
		t.Fatalf("bot A's applyChamberAssignment returned nil - expected to win the only chamber")
	}

	var overrideB rlenv.TaskOverride
	layout := applyChamberAssignment(&overrideB, "trial_spawner_clear_ominous", pool, rngB, &heldB)
	if layout != nil {
		t.Fatalf("bot B's applyChamberAssignment returned a non-nil layout - the one chamber is already held by bot A")
	}
	if overrideB.ResetOrigin != nil {
		t.Errorf("bot B's ResetOrigin = %v, want nil (falls back to its own normal ResetOrigin on exhaustion)", overrideB.ResetOrigin)
	}
	if overrideB.SkipAreaReset {
		t.Errorf("bot B's SkipAreaReset = true, want false - no chamber was actually assigned, so its normal cloneArea/clearArea must still run")
	}
	if overrideB.SkipResetJitter {
		t.Errorf("bot B's SkipResetJitter = true, want false - no chamber was actually assigned, so its normal -auto-reset-origin jitter must still run")
	}
	if heldB != -1 {
		t.Errorf("heldB = %d, want -1 (nothing acquired)", heldB)
	}
}

func TestApplyChamberAssignment_NilPoolIsNoOp(t *testing.T) {
	held := -1
	override := rlenv.TaskOverride{CombatTargetMobType: "minecraft:zombie"}
	layout := applyChamberAssignment(&override, "trial_spawner_clear", nil, rand.New(rand.NewPCG(1, 1)), &held)
	if layout != nil {
		t.Fatalf("applyChamberAssignment with a nil pool returned a non-nil layout")
	}
	if override.ResetOrigin != nil || override.CombatTargetMobType != "minecraft:zombie" {
		t.Fatalf("applyChamberAssignment with a nil pool mutated override: %+v", override)
	}
}

func TestRealTrialChamberPoolSeeder_SkipsResetWhenNoChamberActive(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	_ = rcon
	fallbackCalled := false
	seeder := realTrialChamberPoolSeeder("", "", testenv.MinecraftVersion("1.21.11"), func() *realTrialChamberLayout { return nil }, func(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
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
		t.Fatalf("expected no RCON commands when no chamber is active (dialing never even happens), got %v", fake.commands())
	}
}

// findCachedChamberLayout is tested directly here rather than only via
// loadOrDiscoverRealTrialChamberPool, since that function's own
// placeRealTrialChamberOnce call dials a real RCON connection
// (agent.DialRCON) rather than taking a testenv.RCON it could be given a
// fake for - unlike discoverRealTrialChamber, it isn't unit-testable
// without a live server, so it's exercised end to end only by
// TestRealTrialChamberPlaceDiscoverResetLive instead.
func TestFindCachedChamberLayout_MatchesByExactCenter(t *testing.T) {
	a := &realTrialChamberLayout{Center: [3]float64{0, 0, 0}, MobType: "minecraft:zombie"}
	b := &realTrialChamberLayout{Center: [3]float64{0, 0, 300}, MobType: "minecraft:husk"}
	cached := []*realTrialChamberLayout{a, b}

	if got := findCachedChamberLayout(cached, [3]float64{0, 0, 300}); got != b {
		t.Errorf("findCachedChamberLayout(..., {0,0,300}) = %v, want the entry for b", got)
	}
	if got := findCachedChamberLayout(cached, [3]float64{0, 0, 999}); got != nil {
		t.Errorf("findCachedChamberLayout(..., {0,0,999}) = %v, want nil (no entry has that center - e.g. after a pool-spacing change)", got)
	}
}
