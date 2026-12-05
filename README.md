# RCMES-MCP

[![SLIM](https://img.shields.io/badge/Best%20Practices%20from-SLIM-blue)](https://nasa-ammos.github.io/slim/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Regional Climate Model Evaluation System as an MCP Server**

RCMES-MCP gives AI agents tools to analyze NASA climate data through the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/). Users can explore NEX-GDDP-CMIP6 (38 TB) in conversation, without downloading data or writing Python.

## Features

- **Data access**: NEX-GDDP-CMIP6 read directly from AWS S3, plus reference datasets
- **Analysis**: climatology, trends, anomalies, regional statistics, EOFs, extreme events
- **Multi-model ensembles**: ensemble statistics, scenario comparison, model weighting, time of emergence
- **Climate indices**: ETCCDI indices, heatwaves, drought (SPI/SPEI), growing degree days
- **Model evaluation**: bias, RMSE, correlation, Taylor diagrams
- **Visualization**: maps, time series, Hovmöller, scenario fan charts, ensemble spread
- **Web GIS**: export results as Cloud-Optimized GeoTIFF or GeoJSON and push them to [MMGIS](https://github.com/NASA-AMMOS/MMGIS)
- **Interfaces**: MCP server (Claude Desktop, Claude Code and other MCP clients), a React web UI with chat, and a terminal chat client

## Quick Start

### Install

```bash
git clone https://github.com/yunks128/rcmes-mcp.git
cd rcmes-mcp
pip install -e .              # or: pip install -e ".[dev]" for development
```

### Use as an MCP server

```bash
rcmes-mcp                     # stdio transport (Claude Desktop, Claude Code)
python -m rcmes_mcp.server    # same, as a module
```

Example Claude Desktop entry (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "rcmes": { "command": "rcmes-mcp" }
  }
}
```

### Web UI

The FastAPI backend serves the React UI and the chat endpoint on port 8502.

```bash
rcmes-api                     # http://localhost:8502
```

The prebuilt UI ships in `src/rcmes_mcp/static/`. To rebuild it, or to develop it with hot reload, see [web/README.md](web/README.md).

The chat needs an LLM. Set **one** of the following:

```bash
# Azure OpenAI
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_DEPLOYMENT="gpt-4o"
export AZURE_OPENAI_API_KEY="<your-api-key>"   # or omit and use `az login` (needs `pip install -e ".[azure]"`)

# Google Gemini (used when Azure is not configured)
export GEMINI_API_KEY="<your-api-key>"
```

### Terminal chat

```bash
rcmes-chat                    # uses the same Azure OpenAI settings
```

### Full stack with MMGIS (Docker Compose)

Runs the RCMES backend with MMGIS, PostGIS and TiTiler, so analysis results can be shown as map layers.

```bash
cp .env.example .env          # set passwords and an LLM key
docker compose up -d          # RCMES UI: http://localhost:8502, MMGIS: http://localhost:2888
```

`scripts/start_local_stack.sh` does the same and also sets up the MMGIS mission and a NASA GIBS basemap, then runs a health check.

## Available Tools

### Data Access
| Tool | Description |
|------|-------------|
| `list_available_models` | List CMIP6 climate models |
| `list_available_variables` | List climate variables (tas, pr, etc.) |
| `list_available_scenarios` | List emissions scenarios (SSP1-2.6 to SSP5-8.5) |
| `get_dataset_metadata` | Metadata for a model/scenario/variable |
| `load_climate_data` | Load data for a region and time period |
| `load_reference_dataset` | Load an observational reference dataset |
| `list_loaded_datasets` / `get_dataset_info` / `delete_dataset` | Manage datasets in the session |

### Data Processing
| Tool | Description |
|------|-------------|
| `temporal_subset` / `spatial_subset` | Subset by time period or bounds |
| `temporal_resample` | Resample to monthly, seasonal or annual |
| `convert_units` | Convert units (K→°C, kg/m²/s→mm/day) |
| `regrid` | Regrid to a different resolution |
| `calculate_anomaly` / `calculate_standardized_anomaly` | Anomalies from a baseline |
| `list_countries` / `mask_by_country` | Mask data to a country |

### Analysis
| Tool | Description |
|------|-------------|
| `calculate_statistics` | Mean, std, min, max, percentiles |
| `calculate_climatology` | Daily, monthly or seasonal climatology |
| `calculate_trend` | Linear trend with significance test |
| `calculate_regional_mean` | Area-weighted regional average |
| `calculate_bias` / `calculate_correlation` / `calculate_rmse` | Model evaluation metrics |
| `detect_extreme_events` | Find threshold exceedance events |
| `calculate_eof` | Empirical orthogonal functions |

### Multi-Model Ensembles
| Tool | Description |
|------|-------------|
| `load_multi_model_ensemble` | Load several models at once |
| `calculate_ensemble_statistics` | Ensemble mean, spread and agreement |
| `compare_scenarios` | Compare SSP scenarios |
| `calculate_time_of_emergence` | When the signal leaves natural variability |
| `calculate_model_weights` / `apply_ensemble_weights` / `validate_ensemble_weighting` | Performance-based model weighting |
| `combine_scenarios_weighted` | Combine scenarios with weights |

### Climate Indices
| Tool | Description |
|------|-------------|
| `list_climate_indices` | List available indices |
| `calculate_etccdi_index` / `calculate_batch_etccdi` | ETCCDI indices (TX90p, Rx5day, CDD, etc.) |
| `analyze_heatwaves` | Heatwave frequency, duration, intensity |
| `calculate_drought_index` | SPI/SPEI drought indices |
| `calculate_growing_degree_days` | Growing degree days |

### Visualization
| Tool | Description |
|------|-------------|
| `generate_map` / `generate_country_map` | Spatial maps |
| `generate_timeseries_plot` | Time series with optional trend |
| `generate_comparison_map` | Side-by-side comparison |
| `generate_taylor_diagram` | Model evaluation diagram |
| `generate_histogram` | Distribution histogram |
| `generate_hovmoller` | Time–latitude/longitude diagram |
| `generate_scenario_fan_chart` / `generate_ensemble_spread_plot` | Scenario and ensemble uncertainty |

### MMGIS
| Tool | Description |
|------|-------------|
| `export_climate_geotiff` / `export_climate_geojson` | Export a result as COG or GeoJSON |
| `push_layer_to_mmgis` | Add the export as an MMGIS map layer |

The web UI chat can also run custom Python on loaded datasets (`execute_python_code`) in a restricted sandbox.

See [docs/example-prompts.md](docs/example-prompts.md) for prompts to try.

## Dataset

**NEX-GDDP-CMIP6** ([NASA NCCS](https://www.nccs.nasa.gov/services/data-collections/land-based-products/nex-gddp-cmip6), [AWS Open Data](https://registry.opendata.aws/nex-gddp-cmip6/))

- 38 TB, 0.25° (~25 km), daily, global, 1950–2100
- Historical, SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5
- 35 CMIP6 models
- Variables: tas, tasmax, tasmin, pr, hurs, huss, sfcWind, rsds, rlds

## Configuration

All settings are optional environment variables. `.env.example` lists the ones Docker Compose uses.

| Variable | Purpose |
|----------|---------|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` | Azure OpenAI for chat |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GEMINI_MODEL` | Gemini for chat when Azure is not set |
| `RCMES_API_PORT` | Web UI/API port (default 8502) |
| `RCMES_CORS_ORIGINS` | Extra allowed browser origins, comma-separated |
| `RCMES_CACHE_DIR` | Cache directory (default: system temp) |
| `RCMES_LOG_LEVEL`, `RCMES_LOG_FORMAT` | Logging |
| `MMGIS_URL`, `MMGIS_EXTERNAL_URL`, `MMGIS_MISSION`, `MMGIS_API_TOKEN` | MMGIS connection |
| `TITILER_INTERNAL_URL`, `MMGIS_TITILER_EXTERNAL_URL` | TiTiler tile server |

## Architecture

```
 Claude / MCP client        Web UI (React)        rcmes-chat
          │                       │                    │
          │ MCP                   │ HTTP               │
          ▼                       ▼                    ▼
   rcmes_mcp.server  ──────  rcmes_mcp.api  ──  Azure OpenAI / Gemini
   (FastMCP)                 (FastAPI)
          └───────────┬───────────┘
                      ▼
               rcmes_mcp.tools
                      │
        ┌─────────────┼──────────────┐
        ▼             ▼              ▼
     AWS S3      Reference data   MMGIS + TiTiler
  NEX-GDDP-CMIP6                  (map layers)
```

## Repository Layout

```
src/rcmes_mcp/
  server.py         MCP server (rcmes-mcp)
  api.py            FastAPI backend + web UI (rcmes-api)
  azure_client.py   Terminal chat (rcmes-chat)
  gemini_client.py  Gemini chat backend
  tools/            MCP tools (data access, processing, analysis, indices, visualization, MMGIS)
  resources/        MCP resources (dataset catalogs)
  prompts/          MCP prompt workflows
  utils/            S3 access, caching, sessions, validation
  static/           Built web UI
web/                React UI source
scripts/            Stack setup helpers (MMGIS init, local stack, basemap)
tests/              pytest suite
docs/               Example prompts
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src/
mypy src/
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Please read the [Code of Conduct](CODE_OF_CONDUCT.md) and [Governance](GOVERNANCE.md) model before participating. Report security issues as described in [SECURITY.md](SECURITY.md).

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under the [Apache License 2.0](LICENSE).

Copyright (c) 2025 California Institute of Technology ("Caltech"). U.S. Government sponsorship acknowledged.

## References

- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Apache Open Climate Workbench](https://climate.apache.org/)
- [NEX-GDDP-CMIP6 on AWS](https://registry.opendata.aws/nex-gddp-cmip6/)
- [xclim](https://xclim.readthedocs.io/)
- [ETCCDI Climate Indices](http://etccdi.pacificclimate.org/list_27_indices.shtml)

## Contact

- NASA JPL RCMES: https://rcmes.jpl.nasa.gov/
- Kyongsik (KS) Yun, Jet Propulsion Laboratory, California Institute of Technology: kyun@jpl.nasa.gov
