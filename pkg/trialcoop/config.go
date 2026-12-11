// Package trialcoop implements cooperative multi-agent Trial Chamber
// training (docs/plans/28-trial-chamber-readiness.md, local to
// mc-rsi-trainer and untracked, gap 4): several independently-trained bots
// sharing one real trial-spawner/vault instance, each earning exactly the
// reward a solo trial_spawner_clear/unlock_vault episode would give it -
// zero competitive term. Unlike pkg/pvp (plans 19/20), whose participants
// train against each other, every participant here is on the same side;
// the only real cross-bot effect is mechanical (vanilla's own trial
// spawner scales wave size with nearby player count), not a reward
// coupling. Reuses pkg/pvp's MatchBarrier/MatchEnvironment/
// ParticipantSession/Metrics unchanged - they are already fully
// reward-agnostic - and nothing else from it.
package trialcoop

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/pvp"
)

var idPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]*$`)

// TaskKind selects which solo Trial Chamber task kind every participant in
// the chamber poses - see pkg/curriculum/rlenvadapter/adapter.go's
// trialSpawnerClearTask/unlockVaultTask, whose exact rlenv.Config fields
// Connect reuses unmodified.
type TaskKind string

const (
	TaskTrialSpawnerClear TaskKind = "trial_spawner_clear"
	TaskUnlockVault       TaskKind = "unlock_vault"
)

// CoopParticipant is one cooperative bot's training architecture - the
// subset of pvp.Participant's fields that matter here. Unlike
// pvp.Participant, there is no Managed/PlayerName/Team: every participant
// in v1 is always a managed, trained bot (see docs/plans/28's gap 4
// "Deliberately out of scope" - real-player cooperative participation is a
// future extension, not built here).
type CoopParticipant struct {
	ID                string `json:"id"`
	HiddenLayers      int    `json:"hidden_layers"`
	HiddenSize        int    `json:"hidden_size"`
	Recurrent         bool   `json:"recurrent,omitempty"`
	RecurrentChunkLen int    `json:"recurrent_chunk_len,omitempty"`
	CheckpointPath    string `json:"checkpoint_path,omitempty"`
}

// ChamberConfig is the one shared Trial Chamber instance every participant
// trains in.
type ChamberConfig struct {
	ID string `json:"id"`

	// CloneAreaFrom is "x,y,z" of the pristine source template's own
	// ground-top block - the same shared template
	// cmd/rsi-train/trial_chamber_seed.go already seeds a real
	// trial_spawner/vault into (docs/plans/28 gap 6). Read-only source,
	// safe to /clone from concurrently with solo training's own
	// per-episode clones of it.
	CloneAreaFrom   string `json:"clone_area_from"`
	CloneAreaRadius int    `json:"clone_area_radius"`
	CloneAreaHeight int    `json:"clone_area_height"`
	CloneAreaDepth  int    `json:"clone_area_depth"`

	// DestinationCenter is "x,y,z" of the ONE shared chamber instance's
	// destination - where the per-round /clone writes to and where every
	// participant's ResetOrigin/teleport points. Must be a region no solo
	// training working area (or future -parallel-envs growth) ever
	// reaches, same placement discipline cmd/rsi-train's own
	// -clone-area-from doc comment already requires.
	DestinationCenter string `json:"destination_center"`

	TaskKind TaskKind `json:"task_kind"`
	// TrialSpawnerMobType is required iff TaskKind == TaskTrialSpawnerClear.
	TrialSpawnerMobType string `json:"trial_spawner_mob_type,omitempty"`
	// SearchRadius drives TrialSpawnerSearchRadius or UnlockVaultSearchRadius,
	// whichever TaskKind needs - see Pool.TrialSpawnerRadius/UnlockVaultRadius's
	// own doc comments for why a single radius already fully poses either
	// episode.
	SearchRadius int `json:"search_radius"`

	Participants []CoopParticipant `json:"participants"`
}

// Config is the JSON-owned cooperative Trial Chamber training run
// definition. Paths are made absolute relative to the config file by
// LoadFile, mirroring pvp.LoadFile.
type Config struct {
	RunID          string             `json:"run_id"`
	CheckpointRoot string             `json:"checkpoint_root"`
	TrainerConfig  string             `json:"trainer_config,omitempty"`
	Training       pvp.TrainingConfig `json:"training"`
	Server         pvp.ServerConfig   `json:"server"`
	Chamber        ChamberConfig      `json:"chamber"`
}

// ParseXYZ parses "x,y,z" the same way cmd/rsi-train's own flag parsing
// does.
func ParseXYZ(s string) ([3]float64, error) {
	parts := strings.Split(s, ",")
	if len(parts) != 3 {
		return [3]float64{}, fmt.Errorf("want \"x,y,z\", got %q", s)
	}
	var v [3]float64
	for i, p := range parts {
		f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil {
			return [3]float64{}, fmt.Errorf("want \"x,y,z\", got %q: %w", s, err)
		}
		v[i] = f
	}
	return v, nil
}

// LoadFile loads and validates a cooperative Trial Chamber training run
// definition. Relative paths are resolved against the directory
// containing path before validation.
func LoadFile(path string) (Config, error) {
	absolutePath, err := filepath.Abs(path)
	if err != nil {
		return Config{}, fmt.Errorf("trialcoop: resolving %s: %w", path, err)
	}
	data, err := os.ReadFile(absolutePath)
	if err != nil {
		return Config{}, fmt.Errorf("trialcoop: reading %s: %w", path, err)
	}
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, fmt.Errorf("trialcoop: parsing %s: %w", path, err)
	}
	base := filepath.Dir(absolutePath)
	resolve := func(value string) string {
		if value == "" || filepath.IsAbs(value) {
			return value
		}
		return filepath.Clean(filepath.Join(base, value))
	}
	cfg.CheckpointRoot = resolve(cfg.CheckpointRoot)
	cfg.TrainerConfig = resolve(cfg.TrainerConfig)
	cfg.Server.World.MCAgentConfig = resolve(cfg.Server.World.MCAgentConfig)

	if err := cfg.Validate(); err != nil {
		return Config{}, fmt.Errorf("trialcoop: %s: %w", absolutePath, err)
	}
	return cfg, nil
}

func (c Config) Validate() error {
	if strings.TrimSpace(c.RunID) == "" {
		return fmt.Errorf("run_id must not be empty")
	}
	if !idPattern.MatchString(c.RunID) {
		return fmt.Errorf("run_id %q contains unsupported characters", c.RunID)
	}
	if strings.TrimSpace(c.CheckpointRoot) == "" {
		return fmt.Errorf("checkpoint_root must not be empty")
	}
	if time.Duration(c.Training.CheckpointInterval) <= 0 {
		return fmt.Errorf("training.checkpoint_interval must be positive")
	}
	if time.Duration(c.Training.Duration) < 0 {
		return fmt.Errorf("training.duration must not be negative")
	}
	if err := c.Server.World.Validate(); err != nil {
		return fmt.Errorf("server.world: %w", err)
	}
	if err := c.Chamber.validate(); err != nil {
		return fmt.Errorf("chamber: %w", err)
	}
	return nil
}

func (c ChamberConfig) validate() error {
	if !idPattern.MatchString(c.ID) {
		return fmt.Errorf("id %q contains unsupported characters", c.ID)
	}
	if _, err := ParseXYZ(c.CloneAreaFrom); err != nil {
		return fmt.Errorf("clone_area_from: %w", err)
	}
	if c.CloneAreaRadius <= 0 {
		return fmt.Errorf("clone_area_radius must be positive")
	}
	if _, err := ParseXYZ(c.DestinationCenter); err != nil {
		return fmt.Errorf("destination_center: %w", err)
	}
	switch c.TaskKind {
	case TaskTrialSpawnerClear:
		if strings.TrimSpace(c.TrialSpawnerMobType) == "" {
			return fmt.Errorf("trial_spawner_mob_type must not be empty for task_kind %q", c.TaskKind)
		}
	case TaskUnlockVault:
		if c.TrialSpawnerMobType != "" {
			return fmt.Errorf("trial_spawner_mob_type must not be set for task_kind %q", c.TaskKind)
		}
	default:
		return fmt.Errorf("task_kind %q is not one of %q, %q", c.TaskKind, TaskTrialSpawnerClear, TaskUnlockVault)
	}
	if c.SearchRadius <= 0 {
		return fmt.Errorf("search_radius must be positive")
	}
	if len(c.Participants) < 2 {
		return fmt.Errorf("participants must contain at least 2 entries")
	}
	seenIDs := make(map[string]struct{}, len(c.Participants))
	for i := range c.Participants {
		p := &c.Participants[i]
		if !idPattern.MatchString(p.ID) {
			return fmt.Errorf("participants[%d].id %q contains unsupported characters", i, p.ID)
		}
		if _, ok := seenIDs[p.ID]; ok {
			return fmt.Errorf("duplicate participant id %q", p.ID)
		}
		seenIDs[p.ID] = struct{}{}
		if p.HiddenLayers <= 0 || p.HiddenSize <= 0 {
			return fmt.Errorf("participant %q must have positive hidden_layers and hidden_size", p.ID)
		}
		if p.Recurrent {
			if p.RecurrentChunkLen <= 0 {
				return fmt.Errorf("participant %q recurrent_chunk_len must be positive", p.ID)
			}
		} else if p.RecurrentChunkLen != 0 {
			return fmt.Errorf("participant %q sets recurrent_chunk_len but recurrent is false", p.ID)
		}
	}
	return nil
}
