// Command ancient-city-region-census is a one-off post-mortem tool for
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md: it reads a
// Minecraft world's region (.mca) files directly - the same
// github.com/Tnze/go-mc/save(/region) library mc-terrain-maps-go already
// uses for its own region-file reading - and lists every block entity
// found within a given radius of a center point, bypassing RCON (and every
// RCON-based census bug already found and fixed this session) entirely.
// This is the ground truth to cross-check every "data get block"-based
// discovery/census result against.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sort"

	"github.com/Tnze/go-mc/save"
	"github.com/Tnze/go-mc/save/region"
)

type blockEntityXYZ struct {
	ID string `nbt:"id"`
	X  int32  `nbt:"x"`
	Y  int32  `nbt:"y"`
	Z  int32  `nbt:"z"`
}

func main() {
	worldDir := flag.String("world", "", "path to the world directory (containing region/*.mca) or its parent /data directory (region/ will be found under world/region)")
	cx := flag.Int("x", 0, "center X (block coords)")
	cz := flag.Int("z", 0, "center Z (block coords)")
	radius := flag.Int("radius", 200, "radius in blocks to include around the center (X/Z only; all Y included)")
	flag.Parse()

	if *worldDir == "" {
		log.Fatal("-world is required")
	}
	regionDir := filepath.Join(*worldDir, "region")
	if _, err := os.Stat(regionDir); err != nil {
		regionDir = filepath.Join(*worldDir, "world", "region")
		if _, err := os.Stat(regionDir); err != nil {
			log.Fatalf("could not find a region/ directory under %q or %q/world", *worldDir, *worldDir)
		}
	}

	// Which chunks (in chunk coords) are in range, then which regions those
	// chunks fall in (each region is 32x32 chunks = 512x512 blocks).
	minChunkX, maxChunkX := (*cx-*radius)>>4, (*cx+*radius)>>4
	minChunkZ, maxChunkZ := (*cz-*radius)>>4, (*cz+*radius)>>4

	type hit struct {
		id      string
		x, y, z int32
	}
	var hits []hit
	tally := map[string]int{}

	seenRegions := map[[2]int]bool{}
	for chunkX := minChunkX; chunkX <= maxChunkX; chunkX++ {
		for chunkZ := minChunkZ; chunkZ <= maxChunkZ; chunkZ++ {
			rx, rz := region.At(chunkX, chunkZ)
			key := [2]int{rx, rz}
			if seenRegions[key] {
				continue
			}
			seenRegions[key] = true

			regionPath := filepath.Join(regionDir, fmt.Sprintf("r.%d.%d.mca", rx, rz))
			r, err := region.Open(regionPath)
			if err != nil {
				log.Printf("region r.%d.%d.mca: %v (skipping)", rx, rz, err)
				continue
			}

			for lx := 0; lx < 32; lx++ {
				for lz := 0; lz < 32; lz++ {
					absChunkX, absChunkZ := rx*32+lx, rz*32+lz
					if absChunkX < minChunkX || absChunkX > maxChunkX || absChunkZ < minChunkZ || absChunkZ > maxChunkZ {
						continue
					}
					ix, iz := region.In(absChunkX, absChunkZ)
					if !r.ExistSector(ix, iz) {
						continue
					}
					data, err := r.ReadSector(ix, iz)
					if err != nil {
						log.Printf("r.%d.%d.mca chunk (%d,%d): ReadSector: %v", rx, rz, absChunkX, absChunkZ, err)
						continue
					}
					var c save.Chunk
					if err := c.Load(data); err != nil {
						log.Printf("r.%d.%d.mca chunk (%d,%d): Load: %v", rx, rz, absChunkX, absChunkZ, err)
						continue
					}
					for _, raw := range c.BlockEntities {
						var be blockEntityXYZ
						if err := raw.Unmarshal(&be); err != nil {
							log.Printf("r.%d.%d.mca chunk (%d,%d): block entity Unmarshal: %v", rx, rz, absChunkX, absChunkZ, err)
							continue
						}
						dx, dz := int(be.X)-*cx, int(be.Z)-*cz
						if dx*dx+dz*dz > *radius**radius {
							continue
						}
						hits = append(hits, hit{be.ID, be.X, be.Y, be.Z})
						tally[be.ID]++
					}
				}
			}
			_ = r.Close()
		}
	}

	fmt.Printf("checked region files for chunks x=[%d,%d] z=[%d,%d] (center %d,%d radius %d)\n", minChunkX, maxChunkX, minChunkZ, maxChunkZ, *cx, *cz, *radius)
	fmt.Printf("found %d block entities, %d distinct kinds\n", len(hits), len(tally))

	var kinds []string
	for k := range tally {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	for _, k := range kinds {
		fmt.Printf("  %s: %d\n", k, tally[k])
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].id != hits[j].id {
			return hits[i].id < hits[j].id
		}
		return hits[i].x < hits[j].x
	})
	for _, h := range hits {
		fmt.Printf("  hit (%d,%d,%d): %s\n", h.x, h.y, h.z, h.id)
	}
}
