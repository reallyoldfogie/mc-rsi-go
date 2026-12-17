// Command ancient-city-block-sampler is a one-off post-mortem tool for
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md: it reads a
// Minecraft world's region (.mca) files directly (same
// github.com/Tnze/go-mc/save(/region) library ancient-city-region-census
// uses) and decodes each chunk section's actual block palette (not just
// block entities) over a given bounding box, to answer directly whether a
// structure forced into already-generated terrain via "/place structure"
// leaves its own rooms as air (the template's blocks, including its own
// explicit air, were confirmed by reading decompiled
// StructureTemplate.place()/process() to always overwrite whatever was
// there, since none of ancient_city's own processor lists apply
// BlockIgnoreStructureProcessor.IGNORE_AIR) or as solid, un-carved
// pre-existing terrain.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/bits"
	"os"
	"path/filepath"
	"sort"

	"github.com/Tnze/go-mc/save"
	"github.com/Tnze/go-mc/save/region"
)

// paletteBitsFor mirrors vanilla's own formula for a paletted container's
// bits-per-entry: at least 4 bits, otherwise enough bits to index every
// palette entry (ceil(log2(n))).
func paletteBitsFor(n int) int {
	if n <= 1 {
		return 0
	}
	b := bits.Len(uint(n - 1))
	if b < 4 {
		b = 4
	}
	return b
}

// blockAt decodes one block's palette entry out of a paletted container's
// packed Data array, using vanilla's post-1.16 "no entry straddles a
// long" packing: bits-per-entry entries per uint64, remaining high bits of
// each long left unused.
func blockAt(palette []save.BlockState, data []uint64, blockIndex int) string {
	if len(palette) == 0 {
		return "minecraft:air"
	}
	if len(palette) == 1 {
		return palette[0].Name
	}
	bitsPer := paletteBitsFor(len(palette))
	valuesPerLong := 64 / bitsPer
	longIndex := blockIndex / valuesPerLong
	bitOffset := (blockIndex % valuesPerLong) * bitsPer
	if longIndex >= len(data) {
		return "minecraft:air"
	}
	mask := uint64(1)<<uint(bitsPer) - 1
	paletteIndex := int((data[longIndex] >> uint(bitOffset)) & mask)
	if paletteIndex < 0 || paletteIndex >= len(palette) {
		return "minecraft:air"
	}
	return palette[paletteIndex].Name
}

func isAirLike(name string) bool {
	switch name {
	case "minecraft:air", "minecraft:cave_air", "minecraft:void_air":
		return true
	}
	return false
}

func main() {
	worldDir := flag.String("world", "", "path to the world directory (containing region/*.mca) or its parent /data directory")
	cx := flag.Int("x", 0, "center X (block coords)")
	cz := flag.Int("z", 0, "center Z (block coords)")
	radius := flag.Int("radius", 130, "horizontal radius in blocks around the center to scan")
	ylo := flag.Int("ylo", -58, "lowest Y (inclusive) to scan")
	yhi := flag.Int("yhi", -5, "highest Y (inclusive) to scan")
	reportStructureYRange := flag.Bool("report-structure-y-range", false, "also report the min/max Y of any block that isn't one of the flat preset's own base materials (stone, dirt, grass_block, bedrock, air) - i.e. the structure's own real vertical extent")
	flag.Parse()

	baseFlatMaterial := map[string]bool{
		"minecraft:stone":       true,
		"minecraft:dirt":        true,
		"minecraft:grass_block": true,
		"minecraft:bedrock":     true,
		"minecraft:air":         true,
	}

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

	minChunkX, maxChunkX := (*cx-*radius)>>4, (*cx+*radius)>>4
	minChunkZ, maxChunkZ := (*cz-*radius)>>4, (*cz+*radius)>>4

	tally := map[string]int{}
	var airCount, solidCount, totalCount int
	structureYMin, structureYMax := 1<<30, -(1 << 30)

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

					sections := map[int]*save.Section{}
					for i := range c.Sections {
						sections[int(c.Sections[i].Y)] = &c.Sections[i]
					}

					baseX, baseZ := absChunkX*16, absChunkZ*16
					for lxx := 0; lxx < 16; lxx++ {
						wx := baseX + lxx
						dx := wx - *cx
						if dx < -*radius || dx > *radius {
							continue
						}
						for lzz := 0; lzz < 16; lzz++ {
							wz := baseZ + lzz
							dz := wz - *cz
							if dx*dx+dz*dz > *radius**radius {
								continue
							}
							for wy := *ylo; wy <= *yhi; wy++ {
								secY := wy >> 4
								sec, ok := sections[secY]
								if !ok {
									totalCount++
									airCount++
									tally["minecraft:air (missing section)"]++
									continue
								}
								ly := wy - secY*16
								blockIndex := ly*256 + lzz*16 + lxx
								name := blockAt(sec.BlockStates.Palette, sec.BlockStates.Data, blockIndex)
								tally[name]++
								totalCount++
								if isAirLike(name) {
									airCount++
								} else {
									solidCount++
								}
								if *reportStructureYRange && !baseFlatMaterial[name] {
									if wy < structureYMin {
										structureYMin = wy
									}
									if wy > structureYMax {
										structureYMax = wy
									}
								}
							}
						}
					}
				}
			}
			_ = r.Close()
		}
	}

	fmt.Printf("scanned x=[%d,%d] z=[%d,%d] y=[%d,%d] around center %d,%d radius %d\n",
		*cx-*radius, *cx+*radius, *cz-*radius, *cz+*radius, *ylo, *yhi, *cx, *cz, *radius)
	fmt.Printf("total blocks sampled: %d, air-like: %d (%.1f%%), solid/other: %d (%.1f%%)\n",
		totalCount, airCount, 100*float64(airCount)/float64(totalCount), solidCount, 100*float64(solidCount)/float64(totalCount))
	if *reportStructureYRange {
		if structureYMin > structureYMax {
			fmt.Println("structure Y range: no non-base-material blocks found in the scanned volume")
		} else {
			fmt.Printf("structure Y range (non-base-material blocks only): [%d, %d]\n", structureYMin, structureYMax)
		}
	}

	type kv struct {
		name  string
		count int
	}
	var kvs []kv
	for k, v := range tally {
		kvs = append(kvs, kv{k, v})
	}
	sort.Slice(kvs, func(i, j int) bool { return kvs[i].count > kvs[j].count })
	fmt.Println("block name breakdown:")
	for _, e := range kvs {
		fmt.Printf("  %-50s %d\n", e.name, e.count)
	}
}
