# Equinox: Market-Driven Autonomy for Satellite Edge Computing

A simulation framework for evaluating economic coordination mechanisms in satellite constellations. Compares five resource allocation systems across 143 satellites with full orbital mechanics, hardware models, and workload generation.

## Systems

- **Static-Query**: FIFO scheduling with a single battery threshold (20%)
- **Priority-Queue**: Three-tier priority heaps (critical/high/low) with selective task shedding
- **ESA**: Lyapunov drift-plus-penalty scheduler (Huang & Neely 2013) — balances reward and energy via a virtual energy queue
- **Phoenix**: Eclipse-aware binary ISL offloading (Liu et al. INFOCOM 2024) — routes to sunlit neighbors during eclipse or low SoC
- **Equinox**: Market-driven economic runtime with dynamic pricing, auctions, and ISL arbitrage

## Quick Start

```bash
# Setup
python -m venv equinox_env
equinox_env\Scripts\activate          # Windows
source equinox_env/bin/activate       # Linux/Mac
pip install -r requirements.txt

# Generate data
python scripts/02_generate_tle.py
python scripts/03_precompute_embeddings.py

# Run simulation (6h, all 3 systems)
python scripts/04_run_simulation.py

# Analyze
python scripts/analyze.py
```

### CLI Options

```bash
python scripts/04_run_simulation.py --dt 1 --duration 6 --systems equinox
python scripts/04_run_simulation.py --mode fmow --embeddings /path/to/embeddings.h5
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dt` | 1.0 | Timestep in seconds |
| `--duration` | 6.0 | Duration in hours |
| `--systems` | static,priority,equinox | Comma-separated systems (`static`, `priority`, `esa`, `phoenix`, `equinox`) |
| `--mode` | from config | `synthetic` or `fmow` |
| `--embeddings` | from config | Path to embeddings HDF5 |

## Economic Model

Reward-based profit maximization with no budget constraints:

| Agent | Target Event | P(event) | Reward | WTP |
|-------|-------------|----------|--------|-----|
| Fire | fire | 5% | $200 | $10 |
| Flood | flood | 8% | $100 | $8 |
| Ship | ship | 12% | $50 | $6 |
| Monitor | other_anomaly | 10% | $20 | $2 |

**Bidding**: Agent bids when `WTP > spot_price`. As resources deplete and spot price rises, agents drop out in order: monitor ($2) -> ship ($6) -> flood ($8) -> fire ($10).

**Spot Pricing**: `P = P_base * f_battery * f_thermal * f_queue` -- barrier function that rises under resource scarcity.

## Workload Modes

### Synthetic (default)

Image content assigned via independent Bernoulli draws with fixed probabilities. Every satellite generates statistically identical workloads.

### fMoW (Functional Map of the World)

Uses real fMoW dataset metadata for category-conditioned workloads:

- **62 categories** mapped to event probabilities (port -> 70% ship, flooded_road -> 90% flood)
- **Real entropy** computed from embedding kNN distances
- **Geographic sampling** (optional): images matched to satellite ground position
- Category mapping in `config/fmow_category_map.yaml`

```bash
# Run with fMoW data
python scripts/04_run_simulation.py --mode fmow --embeddings /path/to/embeddings.h5

# Optional: extract metadata for geographic sampling
python scripts/extract_fmow_metadata.py --fmow-dir /path/to/fmow --embeddings /path/to/embeddings.h5
```

## Project Structure

```
Equinox/
├── config/
│   ├── constellation.yaml       # 143 sats, 13 planes, 500km
│   ├── hardware.yaml            # Battery 100Wh, solar, thermal, compute
│   ├── market.yaml              # Pricing params, arbitrage costs
│   ├── workload.yaml            # Event rate, mode flag, task types
│   ├── fmow_category_map.yaml   # 62 fMoW categories -> event probabilities
│   └── debug.yaml               # Debug tracing flags
│
├── src/
│   ├── orbital/                 # SGP4 propagation, eclipse, ISL topology
│   ├── hardware/                # Battery, solar, thermal, compute models
│   ├── economics/               # Pricing, bidding, auction, arbitrage
│   ├── workload/                # Synthetic + fMoW workload generators
│   ├── systems/                 # Equinox, Static-Query, Priority-Queue, ESA, Phoenix
│   └── metrics/                 # HDF5 logging
│
├── scripts/
│   ├── 02_generate_tle.py       # Generate TLE orbital data
│   ├── 03_precompute_embeddings.py  # Extract embeddings (or dummy)
│   ├── 04_run_simulation.py     # Main simulation driver
│   ├── analyze.py               # Generate figures and metrics
│   └── extract_fmow_metadata.py # Extract lat/lon from fMoW JSONs
│
├── tests/                       # 67 unit + integration tests
│   ├── test_hardware.py
│   ├── test_economics.py
│   ├── test_auction.py
│   ├── test_equinox.py
│   ├── test_integration.py
│   └── test_fmow_workload.py
│
├── results/
│   ├── raw/                     # HDF5 simulation output
│   ├── processed/               # CSV metrics
│   └── figures/                 # PDF plots
│
└── docs/
    ├── DEVELOPMENT.md           # Developer guide
    └── NEXT_STEPS.md            # Validation and extension plan
```

## Testing

```bash
./equinox_env/Scripts/python.exe -m pytest tests/ -v
```

67 tests covering hardware models, economic mechanisms, auction clearing, Equinox runtime, end-to-end integration, and fMoW workload generation.

## Performance

The simulation hot path is vectorized:
- **Orbit propagation**: `SatrecArray` batch SGP4 (one C call for all 143 sats)
- **ISL topology**: `scipy.spatial.distance.cdist` for all pairwise distances
- **Eclipse detection**: one Skyfield sun call + vectorized numpy shadow check

## Documentation

- [Development Guide](docs/DEVELOPMENT.md) -- architecture, testing, configuration reference
- [fMoW Workload](docs/FMOW_WORKLOAD.md) -- category-conditioned workload design and usage
- [Next Steps](docs/NEXT_STEPS.md) -- validation plan and future extensions
- [CLAUDE.md](CLAUDE.md) -- quick reference for AI-assisted development

## License

MIT License
