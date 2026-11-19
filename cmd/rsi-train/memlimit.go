package main

import (
	"fmt"
	"log"
	"os"
	"regexp"
	"runtime/debug"
	"strconv"
)

// goMemLimitPattern mirrors the Go runtime's own GOMEMLIMIT syntax: an
// integer (no decimals - "2.5GiB" is rejected by the runtime itself,
// found live 2026-11-19) followed by an optional unit. See `go doc
// runtime/debug.SetMemoryLimit`.
var goMemLimitPattern = regexp.MustCompile(`^([0-9]+)(B|KiB|MiB|GiB|TiB)?$`)

// parseGoMemLimit converts a GOMEMLIMIT-syntax string (e.g. "2560MiB")
// into a byte count for debug.SetMemoryLimit.
func parseGoMemLimit(s string) (int64, error) {
	m := goMemLimitPattern.FindStringSubmatch(s)
	if m == nil {
		return 0, fmt.Errorf("must be an integer optionally followed by B, KiB, MiB, GiB, or TiB (e.g. 2560MiB) - decimals are not allowed, got %q", s)
	}
	n, err := strconv.ParseInt(m[1], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("parsing %q: %w", s, err)
	}
	var unit int64 = 1
	switch m[2] {
	case "KiB":
		unit = 1 << 10
	case "MiB":
		unit = 1 << 20
	case "GiB":
		unit = 1 << 30
	case "TiB":
		unit = 1 << 40
	}
	return n * unit, nil
}

// applyGoMemLimit sets the Go runtime's soft memory limit from
// -go-mem-limit, unless the GOMEMLIMIT environment variable is already
// set - the env var is the operator's explicit override (e.g. set once
// in start_trainer.sh, or by hand for a one-off run) and must win over
// whatever a shared, checked-in run-flags.json says, per
// docs/plans/26's own live memory incident. goMemLimit == "" (the flag's
// default) leaves the runtime's own GOMEMLIMIT-env-var handling (or lack
// of a limit) untouched either way.
func applyGoMemLimit(goMemLimit string) error {
	if goMemLimit == "" {
		return nil
	}
	if envVal := os.Getenv("GOMEMLIMIT"); envVal != "" {
		log.Printf("GOMEMLIMIT environment variable (%s) is set; ignoring -go-mem-limit (%s)", envVal, goMemLimit)
		return nil
	}
	bytes, err := parseGoMemLimit(goMemLimit)
	if err != nil {
		return fmt.Errorf("-go-mem-limit: %w", err)
	}
	debug.SetMemoryLimit(bytes)
	log.Printf("set Go runtime soft memory limit to %s (%d bytes) from -go-mem-limit", goMemLimit, bytes)
	return nil
}
