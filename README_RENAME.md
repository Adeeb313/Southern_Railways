# GCS Object Renaming Tool

python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/Label_studio_frames/ --execute --workers 16


A production-quality utility for standardizing Google Cloud Storage object paths and filenames to comply with company data engineering standards.

---

## Prerequisites

1. **Install Requirements:**
   ```bash
   pip install google-cloud-storage
   ```

2. **Authenticate with Google Cloud (Application Default Credentials):**
   ```bash
   gcloud auth application-default login
   ```
   *(Or set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json`)*

---

## Transformation Standards

### 1. Folder Path Mapping
| Original Folder | Standardized Folder |
| :--- | :--- |
| `2026_Sep_SCR_OHE_Measurement` | `2026-09_scr_ohe_measurement` |
| `Label_studio_frames` | `label_studio_frames` |
| `Label_studio_bridge` | `bridge` |
| `Label_studio_crossover` | `crossover` |
| `Label_studio_mast` | `mast` |
| `Label_studio_multiple` | `multiple` |
| `Label_studio_negative` | `no_object` |
| `Label_studio_normal` | `normal` |
| `SCR_data_collection` | `raw_videos` |

### 2. Filename Mapping
* **Pattern**: `{video}__{section}__{direction}__{line}__{datetime}__{video_offset}__{frame}.ext`
* **Current Example**:
  `video_01_24_MAS-AJJ_DN_fast_line-19_Dec_2025_02_43_28_PM_t000505000ms_f001011.jpg`
* **Target Standard**:
  `video__01__24__mas__ajj__dn__fast__line__20251219T144328__t000505000ms__f001011.jpg`

---

## Step-by-Step Workflow

### Step 1: Test with a Small Limit (Dry Run)
Test on 10 files first to verify pattern parsing without altering any data:
```bash
python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/ --limit 10
```

### Step 2: Full Dry Run
Run a complete simulation over the entire prefix:
```bash
python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/
```

### Step 3: Review Generated Reports
The script generates three CSV files in your project directory:
* **`rename_map.csv`**: Shows every `old_path` mapped to its proposed `new_path` with status `planned`.
* **`skipped_files.csv`**: Any file that did not match the pattern, was already standardized, or was flagged.
* **`manifest.csv`**: Parsed structured metadata for all matching objects (`class`, `video`, `section`, `direction`, `line`, `datetime_iso`, `video_offset_ms`, `frame_number`).

Inspect these CSVs in Excel or your text editor to confirm all names are 100% correct.

### Step 4: Execute Live Changes
When satisfied with the plan, execute the live server-side rename with parallel workers:
```bash
python rename_gcs.py --bucket aispry-project --prefix 2026_Sep_SCR_OHE_Measurement/ --execute --workers 8
```

---

## Safety & Reliability Guarantees
* **Dry-Run by Default**: Unless `--execute` is explicitly passed, nothing in GCS is touched.
* **Pre-Execution Collision Detection**: If any two files map to the same target name, the script aborts immediately before copying anything.
* **Never Overwrite**: If a target object already exists, it will not be overwritten.
* **Copy-Verify-Delete**: Copies to the new name, verifies existence and byte size match, and only then deletes the old object.
* **Idempotent**: Safe to re-run after partial failures or network interruptions.
* **Exponential Backoff**: Automatically retries transient GCS rate limits and connection issues.
