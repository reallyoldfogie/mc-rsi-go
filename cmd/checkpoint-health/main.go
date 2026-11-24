// Command checkpoint-health runs pkg/nethealth.Measure against a saved
// pkg/lineage generation checkpoint and prints the result — per-layer
// active-unit fraction and correlation, logit std, policy entropy — the
// same numbers cmd/rsi-train publishes live (rsi_network_active_units_fraction/
// rsi_network_unit_correlation) as Prometheus gauges, but computed offline
// from the checkpoint's own weights.
//
// This works because pkg/nethealth.Measure has no dependency on live
// training state at all: its probe inputs are a fixed, deterministic
// synthetic set generated purely from the network's own input size, so it's
// a pure function of the saved *actorcritic.Params — see that package's own
// doc comment. That means it can answer "what did generation N's network
// utilization look like" for any generation still on disk, including ones
// Prometheus's own retention window has already dropped.
//
// This is an offline operation: like cmd/onnx-export, it never connects to
// Minecraft.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/nethealth"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

type flags struct {
	checkpointDir string
	generation    int
	json          bool
}

func parseFlags(args []string) (flags, error) {
	var f flags
	fs := flag.NewFlagSet("checkpoint-health", flag.ContinueOnError)
	fs.StringVar(&f.checkpointDir, "checkpoint-dir", "", "directory of pkg/lineage checkpoints to measure (rsi-train's -checkpoint-dir)")
	fs.IntVar(&f.generation, "generation", -1, "which generation to measure; -1 measures the highest generation found (pkg/lineage.Latest)")
	fs.BoolVar(&f.json, "json", false, "print the result as JSON instead of a human-readable summary")
	if err := fs.Parse(args); err != nil {
		return flags{}, err
	}
	if f.checkpointDir == "" {
		return flags{}, fmt.Errorf("checkpoint-health: -checkpoint-dir is required")
	}
	return f, nil
}

// result is the JSON shape -json prints; field names match the
// nethealth.Health struct this wraps, plus the generation/environment
// identifying which checkpoint produced it.
type result struct {
	Generation    int       `json:"generation"`
	EnvironmentID string    `json:"environment_id"`
	Recurrent     bool      `json:"recurrent"`
	LayerActive   []float64 `json:"layer_active"`
	LayerCorr     []float64 `json:"layer_correlation"`
	LogitStd      float64   `json:"logit_std"`
	PolicyEntropy float64   `json:"policy_entropy"`
	Dead          bool      `json:"dead"`
}

func run(args []string) error {
	f, err := parseFlags(args)
	if err != nil {
		return err
	}

	// Same reasoning as cmd/onnx-export: every generation under one
	// checkpoint-dir shares one environment and one plain-vs-recurrent
	// architecture, so Latest's own record supplies both the EnvironmentID
	// Load needs and which Codec to use, without a live mc-agent connection.
	latest, err := lineage.Latest(f.checkpointDir)
	if err != nil {
		return fmt.Errorf("finding latest generation in %s: %w", f.checkpointDir, err)
	}

	generation := f.generation
	if generation < 0 {
		generation = latest.Generation
	}

	var health nethealth.Health
	if latest.Recurrent {
		params, _, err := lineage.Load(f.checkpointDir, generation, latest.EnvironmentID, lineage.RecurrentCodec)
		if err != nil {
			return fmt.Errorf("loading generation %d: %w", generation, err)
		}
		health = nethealth.Measure(params.Trunk)
	} else {
		params, _, err := lineage.Load(f.checkpointDir, generation, latest.EnvironmentID, lineage.PlainCodec)
		if err != nil {
			return fmt.Errorf("loading generation %d: %w", generation, err)
		}
		health = nethealth.Measure(params.Policy)
	}

	r := result{
		Generation:    generation,
		EnvironmentID: latest.EnvironmentID,
		Recurrent:     latest.Recurrent,
		LayerActive:   health.LayerActive,
		LayerCorr:     health.LayerCorrelation,
		LogitStd:      health.LogitStd,
		PolicyEntropy: health.PolicyEntropy,
		Dead:          health.Dead(),
	}

	if f.json {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(r)
	}

	fmt.Printf("generation %d (environment=%q, recurrent=%v)\n", r.Generation, r.EnvironmentID, r.Recurrent)
	fmt.Printf("  active:      %s\n", nethealth.FormatLayerActive(r.LayerActive))
	fmt.Print("  correlation: ")
	for i, c := range r.LayerCorr {
		if i > 0 {
			fmt.Print(", ")
		}
		fmt.Printf("layer%d %.3f", i+1, c)
	}
	fmt.Println()
	fmt.Printf("  logit std:   %.4f\n", r.LogitStd)
	fmt.Printf("  entropy:     %.4f nats\n", r.PolicyEntropy)
	if r.Dead {
		fmt.Println("  DEAD: last hidden layer barely fires, or logits barely vary - see pkg/nethealth.Health.Dead's own doc comment")
	}
	return nil
}
