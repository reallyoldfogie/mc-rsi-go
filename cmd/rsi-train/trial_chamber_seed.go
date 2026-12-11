package main

import (
	"context"
	"fmt"
	"log"
	"sort"
	"strings"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-agent/structure"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum"
)

// This file places a real, fully-configured minecraft:trial_spawner and
// minecraft:vault into the -clone-area-from template - docs/plans/
// 28-trial-chamber-readiness.md (local to mc-rsi-trainer, untracked)
// gap 6. Every block name, state property and block-entity NBT value
// below is hand-authored here, not decoded from - or copied out of - any
// extracted Minecraft client-jar asset file: an earlier version of this
// file embedded two tiny .nbt structure-block pieces taken from the
// client jar's own bundled data/minecraft/structure/trial_chambers/
// (via mc-protocol-go's data-gen cache), confirmed live against a real
// server, then replaced with this - the client jar's own bundled data is
// Mojang's copyrighted asset, not something to redistribute via this
// repo even in such a small, functionally-trivial form. The strings used
// here are the ones that matter functionally and aren't Mojang's own
// asset data in that sense: plain vanilla block/property names, and
// built-in registry IDs the server already ships with regardless
// (trial_spawner_config/loot_table entries) - independently confirmed
// against mc-data-gen's own decompiled vanilla source (TrialSpawnerData.
// java's findPlayerWithOmen/applyTrialOmen, VaultConfig.java's own field
// names and defaults), not reproduced from the asset file's bytes.
//
// structure.PaletteEntry/Tag (mc-agent's structure package) are reused
// as the shared representation purely because SetblockCommand already
// turns one into the right command text - no decoding, no embedded
// file, no structure.LoadFile/LoadReader call anywhere in this file.

// zombieTrialSpawnerBlock returns the block state and block-entity NBT
// for a real vanilla melee/zombie trial spawner: ominous_config/
// normal_config name vanilla's own built-in trial_spawner_config
// registry entries (data/minecraft/trial_spawner_config/trial_chamber/
// melee/zombie/{normal,ominous}.json - bundled with every vanilla
// server, nothing extra to ship alongside this), confirmed against
// mc-data-gen's decompiled TrialSpawnerData.java.
func zombieTrialSpawnerBlock() (structure.PaletteEntry, *structure.Tag) {
	pe := structure.PaletteEntry{
		Name: "minecraft:trial_spawner",
		Properties: map[string]string{
			"ominous":             "false",
			"trial_spawner_state": "waiting_for_players",
		},
	}
	nbt := &structure.Tag{Type: structure.TagCompound, Compound: map[string]structure.Tag{
		"id":             {Type: structure.TagString, Str: "minecraft:trial_spawner"},
		"normal_config":  {Type: structure.TagString, Str: "minecraft:trial_chamber/melee/zombie/normal"},
		"ominous_config": {Type: structure.TagString, Str: "minecraft:trial_chamber/melee/zombie/ominous"},
	}}
	return pe, nbt
}

// plainVaultBlock returns the block state and block-entity NBT for a
// real vanilla (non-ominous) vault: key_item/loot_table match
// rlenv.Config's own vaultKeyItemName ("minecraft:trial_key", not the
// ominous vault's "minecraft:ominous_trial_key") and VaultConfig.java's
// own DEFAULT loot table (LootTables.TRIAL_CHAMBERS_REWARD_CHEST =
// "chests/trial_chambers/reward") respectively - confirmed against
// mc-data-gen's decompiled VaultConfig.java.
func plainVaultBlock() (structure.PaletteEntry, *structure.Tag) {
	pe := structure.PaletteEntry{
		Name: "minecraft:vault",
		Properties: map[string]string{
			"facing":      "north",
			"ominous":     "false",
			"vault_state": "inactive",
		},
	}
	nbt := &structure.Tag{Type: structure.TagCompound, Compound: map[string]structure.Tag{
		"id": {Type: structure.TagString, Str: "minecraft:vault"},
		"config": {Type: structure.TagCompound, Compound: map[string]structure.Tag{
			"key_item": {Type: structure.TagCompound, Compound: map[string]structure.Tag{
				"id":    {Type: structure.TagString, Str: "minecraft:trial_key"},
				"count": {Type: structure.TagInt, I64: 1},
			}},
			"loot_table": {Type: structure.TagString, Str: "minecraft:chests/trial_chambers/reward"},
		}},
	}}
	return pe, nbt
}

// trialSpawnerBlockByMobType maps a mob type (normalized like
// avoidProfileFor's own lowercase/no-"minecraft:"-prefix rule) to the
// block-builder that produces it. Only "zombie" is covered today -
// matching the one entry Pool.TrialSpawnerMobTypes' test fixtures
// already assume, and deliberately not extended to every mob type
// vanilla itself supports: seedTrialChamberStructures below refuses more
// than one configured mob type, see its own doc comment for why. Add a
// new hand-authored block-builder function the same way the two above
// were written, plus a new entry here, before ever configuring a second
// TrialSpawnerMobTypes value.
var trialSpawnerBlockByMobType = map[string]func() (structure.PaletteEntry, *structure.Tag){
	"zombie": zombieTrialSpawnerBlock,
}

// trialSpawnerSeedOffset/vaultSeedOffset place the two seeded blocks
// inside the shared -clone-area-from template, relative to its own
// center - same template seedTemplateOres already seeds ore into. Both
// are a single block each (see docs/plans/28-trial-chamber-readiness.md
// gap 6's own "sizing risk" note: a whole jigsaw-assembled room shell is
// 19-29 blocks per side and far too large for the existing
// -clone-area-radius 16-scale template without widening it; seeding only
// the two blocks training actually needs to find sidesteps that entirely
// rather than resolving it on paper), so these offsets fit comfortably
// inside even the smallest -clone-area-radius/height/depth combination
// any existing launch script uses (radius 16, height 4 (default), depth
// 3), far enough apart, and far enough from (0,0,0) (where a reset's own
// clone destination and the synthetic ground/ore band already live),
// that nothing collides.
var (
	trialSpawnerSeedOffset = [3]int{6, 0, 6}
	vaultSeedOffset        = [3]int{6, 0, -6}
)

// normalizedMobType lowercases and strips a "minecraft:" prefix, the same
// normalization rlenv/avoid_profiles.go's avoidProfileFor already applies
// to a mob-type string from curriculum config - duplicated rather than
// imported since this package doesn't otherwise depend on rlenv's
// internals.
func normalizedMobType(mobType string) string {
	m := strings.ToLower(strings.TrimSpace(mobType))
	return strings.TrimPrefix(m, "minecraft:")
}

// seedTrialChamberStructures seeds a real, fully-configured trial_spawner
// and a real vault into the -clone-area-from template - docs/plans/
// 28-trial-chamber-readiness.md gap 6. No-op when pool is nil or poses
// neither the trial_spawner_clear nor the unlock_vault kind, matching
// every other curriculum-gated seeding step in this file's "nil pool,
// no-op" norm.
//
// Exactly one TrialSpawnerMobTypes entry is required, not pool.Draw's
// usual "any number, one drawn per episode": rlenv's own trial-spawner
// tracking (Config.TrialSpawnerSearchRadius, via agent.FindVisibleBlock)
// finds the nearest minecraft:trial_spawner block in the template
// regardless of which mob type it's configured for - it isn't mob-type-
// aware. Seeding two different spawner mob types into the one shared
// template risks an episode drawing CombatTargetMobType "husk" while the
// nearest trial_spawner the search actually finds is still configured
// for "zombie" - a silent mismatch, not a missing feature this function
// could paper over. Keeping this to one real spawner (and thus one
// allowed TrialSpawnerMobTypes entry) avoids the question entirely rather
// than resolving it halfway.
func seedTrialChamberStructures(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64, pool *curriculum.Pool) error {
	if pool == nil {
		return nil
	}
	wantSpawner := pool.TrialSpawnerRadius > 0 && len(pool.TrialSpawnerMobTypes) > 0
	wantVault := pool.UnlockVaultRadius > 0
	if !wantSpawner && !wantVault {
		return nil
	}

	// Resolved before ever dialing RCON: a bad TrialSpawnerMobTypes
	// config is a startup-config mistake, not a connectivity one, and
	// should fail the same way regardless of whether a server happens to
	// be reachable right now.
	var buildSpawnerBlock func() (structure.PaletteEntry, *structure.Tag)
	if wantSpawner {
		if len(pool.TrialSpawnerMobTypes) != 1 {
			return fmt.Errorf("seedTrialChamberStructures: TrialSpawnerMobTypes has %d entries %v, exactly 1 is supported today (see seedTrialChamberStructures' own doc comment for why)", len(pool.TrialSpawnerMobTypes), pool.TrialSpawnerMobTypes)
		}
		mobType := normalizedMobType(pool.TrialSpawnerMobTypes[0])
		build, ok := trialSpawnerBlockByMobType[mobType]
		if !ok {
			return fmt.Errorf("seedTrialChamberStructures: no trial-spawner block builder for mob type %q (have: %v) - add one (see trialSpawnerBlockByMobType's own doc comment) before using it in TrialSpawnerMobTypes", mobType, sortedKeys(trialSpawnerBlockByMobType))
		}
		buildSpawnerBlock = build
	}

	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return fmt.Errorf("dialing RCON for trial-chamber structure seeding: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	if wantSpawner {
		pe, nbt := buildSpawnerBlock()
		pos := addIntOffset(center, trialSpawnerSeedOffset)
		if err := placeOneBlock(ctx, rcon, pe, nbt, pos); err != nil {
			return fmt.Errorf("seeding trial-spawner block: %w", err)
		}
		log.Printf("seedTrialChamberStructures: placed %s at %v in the clone-area-from template", pe.Name, pos)
	}

	if wantVault {
		pe, nbt := plainVaultBlock()
		pos := addIntOffset(center, vaultSeedOffset)
		if err := placeOneBlock(ctx, rcon, pe, nbt, pos); err != nil {
			return fmt.Errorf("seeding vault block: %w", err)
		}
		log.Printf("seedTrialChamberStructures: placed %s at %v in the clone-area-from template", pe.Name, pos)
	}
	return nil
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func addIntOffset(center [3]float64, offset [3]int) [3]float64 {
	return [3]float64{center[0] + float64(offset[0]), center[1] + float64(offset[1]), center[2] + float64(offset[2])}
}

// placeOneBlock places a single block via RCON /setblock, with its own
// block-state properties and block-entity NBT (structure.
// SetblockCommand) so a real trial_spawner or vault comes back exactly
// as fully configured as its real vanilla counterpart (spawn config/
// loot table/key item references are all registry IDs vanilla already
// ships with - nothing extra to seed alongside them).
func placeOneBlock(ctx context.Context, rcon testenv.RCONHelper, pe structure.PaletteEntry, blockEntityData *structure.Tag, pos [3]float64) error {
	x, y, z := int64(pos[0]), int64(pos[1]), int64(pos[2])
	cmd := structure.SetblockCommand(pe, blockEntityData)
	if _, err := rcon.SetBlock(ctx, x, y, z, cmd, "replace").Exec(ctx); err != nil {
		return fmt.Errorf("placing %s at (%d,%d,%d): %w", pe.Name, x, y, z, err)
	}
	return nil
}
