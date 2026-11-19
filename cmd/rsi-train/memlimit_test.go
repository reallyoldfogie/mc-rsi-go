package main

import (
	"os"
	"runtime/debug"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseGoMemLimit(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    int64
		wantErr bool
	}{
		{"plain bytes", "1024", 1024, false},
		{"explicit bytes unit", "1024B", 1024, false},
		{"KiB", "1KiB", 1 << 10, false},
		{"MiB", "2560MiB", 2560 * (1 << 20), false},
		{"GiB", "4GiB", 4 * (1 << 30), false},
		{"TiB", "1TiB", 1 << 40, false},
		{"decimal rejected", "2.5GiB", 0, true},
		{"unknown unit rejected", "5PiB", 0, true},
		{"empty rejected", "", 0, true},
		{"garbage rejected", "lots", 0, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseGoMemLimit(tc.in)
			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
}

// TestApplyGoMemLimitPrefersTheEnvironmentVariable guards the live
// requirement (docs/plans/26's own memory incident): an operator's
// GOMEMLIMIT environment variable always wins over -go-mem-limit, so a
// checked-in run-flags.json value can't silently override an explicit
// override. Checked by setting the runtime's own limit to a sentinel
// before calling applyGoMemLimit and confirming it's unchanged.
func TestApplyGoMemLimitPrefersTheEnvironmentVariable(t *testing.T) {
	t.Setenv("GOMEMLIMIT", "999MiB")
	sentinel := debug.SetMemoryLimit(123456)
	defer debug.SetMemoryLimit(sentinel)

	err := applyGoMemLimit("2560MiB")
	require.NoError(t, err)
	assert.Equal(t, int64(123456), debug.SetMemoryLimit(-1), "env var set: -go-mem-limit must not call SetMemoryLimit")
}

func TestApplyGoMemLimitAppliesTheFlagWhenNoEnvVarIsSet(t *testing.T) {
	os.Unsetenv("GOMEMLIMIT")
	sentinel := debug.SetMemoryLimit(123456)
	defer debug.SetMemoryLimit(sentinel)

	err := applyGoMemLimit("2560MiB")
	require.NoError(t, err)
	assert.Equal(t, int64(2560*(1<<20)), debug.SetMemoryLimit(-1))
}

func TestApplyGoMemLimitEmptyIsANoOp(t *testing.T) {
	os.Unsetenv("GOMEMLIMIT")
	sentinel := debug.SetMemoryLimit(123456)
	defer debug.SetMemoryLimit(sentinel)

	err := applyGoMemLimit("")
	require.NoError(t, err)
	assert.Equal(t, int64(123456), debug.SetMemoryLimit(-1))
}

func TestApplyGoMemLimitRejectsMalformedValue(t *testing.T) {
	os.Unsetenv("GOMEMLIMIT")
	err := applyGoMemLimit("2.5GiB")
	assert.Error(t, err)
}
