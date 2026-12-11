// Command rsi-trial-coop-train is the entrypoint for cooperative
// multi-agent Trial Chamber training (docs/plans/28-trial-chamber-readiness.md,
// local to mc-rsi-trainer and untracked, gap 4). It parses a
// pkg/trialcoop config and starts the orchestrator; kept as its own
// binary, mirroring how cmd/rsi-pvp-train is split from cmd/rsi-train's
// own already-large main.go (same reasoning: a wholly different training
// mode, not a third branch).
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	_ "github.com/reallyoldfogie/mc-agent/handler_versions" // registers version-specific packet handlers
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/liveview"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/pvp"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/trialcoop"
)

func main() {
	configPath := flag.String("config", "", "path to a cooperative trial chamber training config JSON file (see pkg/trialcoop.Config)")
	metricsAddr := flag.String("metrics-addr", "", "if set, serve run-scoped Prometheus metrics at /metrics, plus a live 3D agent view at /dashboard, on this address - matches cmd/rsi-train's/cmd/rsi-pvp-train's own -metrics-addr convention")
	flag.Parse()

	if err := run(*configPath, *metricsAddr); err != nil {
		log.Fatalf("rsi-trial-coop-train: %v", err)
	}
}

func run(configPath, metricsAddr string) error {
	if configPath == "" {
		return fmt.Errorf("-config is required")
	}

	cfg, err := trialcoop.LoadFile(configPath)
	if err != nil {
		return err
	}

	var metrics *pvp.Metrics
	var view *liveview.Registry
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if metricsAddr != "" {
		metrics, err = pvp.NewMetrics(cfg.RunID)
		if err != nil {
			return err
		}
		view = liveview.NewRegistry()
		go view.RunPoller(ctx)
		startMetricsServer(metricsAddr, metrics, view)
	}

	log.Printf("rsi-trial-coop-train: starting run %q with %d participant(s) in chamber %q", cfg.RunID, len(cfg.Chamber.Participants), cfg.Chamber.ID)
	if err := trialcoop.RunWithObservability(ctx, cfg, metrics, view); err != nil {
		return err
	}
	log.Printf("rsi-trial-coop-train: run %q finished", cfg.RunID)
	return nil
}

// startMetricsServer mirrors cmd/rsi-pvp-train's own identically-named
// function exactly - see its doc comment for why errors here are logged,
// not fatal.
func startMetricsServer(addr string, metrics *pvp.Metrics, view *liveview.Registry) {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(metrics.Registry, promhttp.HandlerOpts{}))
	mux.HandleFunc("/dashboard", liveview.ServeDashboardPage)
	mux.Handle("/agents", view)
	mux.HandleFunc("/agents/world", view.WorldStreamHandler)
	mux.Handle("/icons/", liveview.ServeItemIcons())
	mux.Handle("/vendor/", liveview.ServeVendor())
	go func() {
		log.Printf("rsi-trial-coop-train: serving /metrics, /dashboard (live 3D agent view), /agents, /agents/world on %s", addr)
		if err := http.ListenAndServe(addr, mux); err != nil {
			log.Printf("rsi-trial-coop-train: metrics server on %s stopped: %v", addr, err)
		}
	}()
}
