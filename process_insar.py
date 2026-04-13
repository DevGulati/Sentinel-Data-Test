"""
SF Bay Area InSAR displacement time series and velocity map.

Pipeline:
  1. Stream ARIA S1 GUNW interferograms (no full download — reads SF Bay
     Area crop only via HDF5 byte-range requests)
  2. SBAS inversion: solve for displacement at each SAR acquisition epoch
  3. Linear velocity fit per pixel (mm/year)
  4. Save results to insar_results.npz for the visualiser

Usage:
    python process_insar.py
"""

import re, sys, time
import numpy as np
import earthaccess
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
BBOX          = (-122.8, 37.2, -121.5, 37.87)   # SF Bay Area crop (within tile)
TRACK         = "035"
TEMPORAL      = ("2015-01-01", "2022-01-01")     # full ARIA GUNW range
MAX_IFG       = 200                              # ~6 years of 12-24d baselines
MAX_DT_DAYS   = 24                               # short temporal baselines only
COH_THRESH    = 0.5                              # coherence quality threshold
DOWNSAMPLE    = 8                                # spatial downsample for speed
OUTPUT        = Path("insar_results.npz")

WAVELENGTH    = 0.05547   # Sentinel-1 C-band wavelength (m)
PHASE_TO_M    = WAVELENGTH / (4 * np.pi)        # phase (rad) → LOS displacement (m)


# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_dates(granule_ur: str):
    """Return (secondary_date, reference_date) as datetime objects."""
    m = re.search(r"-(\d{8})_(\d{8})-", granule_ur)
    if not m:
        return None, None
    return (datetime.strptime(m.group(1), "%Y%m%d"),
            datetime.strptime(m.group(2), "%Y%m%d"))


def select_granules(all_results):
    """Filter to track 035, short baselines; deduplicate by date pair; keep ≤MAX_IFG."""
    seen = set()
    candidates = []
    for r in all_results:
        name = r["umm"]["GranuleUR"]
        if f"-{TRACK}-tops-" not in name:
            continue
        sec, ref = parse_dates(name)
        if sec is None:
            continue
        dt = abs((sec - ref).days)
        if dt > MAX_DT_DAYS:
            continue
        key = (sec, ref)
        if key in seen:
            continue   # skip duplicate tiles covering same date pair
        seen.add(key)
        candidates.append({"name": name, "sec": sec, "ref": ref, "dt": dt, "obj": r})

    # Sort by secondary date, then thin to MAX_IFG
    candidates.sort(key=lambda x: x["sec"])
    if len(candidates) > MAX_IFG:
        step = len(candidates) / MAX_IFG
        candidates = [candidates[int(i * step)] for i in range(MAX_IFG)]

    print(f"Selected {len(candidates)} interferograms from "
          f"{candidates[0]['sec'].date()} to {candidates[-1]['sec'].date()}")
    return candidates


def read_crop(hf):
    """Read phase+coherence crop over BBOX, return (phase, coh, lats, lons).
    Works for both ascending and descending lat arrays."""
    lats = hf["science/grids/data/latitude"][:]
    lons = hf["science/grids/data/longitude"][:]

    # Use boolean masking — safe regardless of array sort order
    lat_idx = np.where((lats >= BBOX[1]) & (lats <= BBOX[3]))[0]
    lon_idx = np.where((lons >= BBOX[0]) & (lons <= BBOX[2]))[0]

    if len(lat_idx) == 0 or len(lon_idx) == 0:
        raise ValueError(
            f"BBOX {BBOX} not covered by this tile "
            f"(lat {lats.min():.2f}-{lats.max():.2f}, "
            f"lon {lons.min():.2f}-{lons.max():.2f})"
        )

    r0, r1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
    c0, c1 = int(lon_idx[0]), int(lon_idx[-1]) + 1

    phase  = hf["science/grids/data/unwrappedPhase"][r0:r1, c0:c1]
    coh    = hf["science/grids/data/coherence"][r0:r1, c0:c1]
    lats_c = lats[r0:r1]
    lons_c = lons[c0:c1]

    return phase, coh, lats_c, lons_c


# ── SBAS inversion ────────────────────────────────────────────────────────────
def build_design_matrix(granules, epochs):
    """
    Build SBAS design matrix A (N_ifg × N_epochs).
    A[i, j] = +1 if secondary == epoch[j]
              -1 if reference == epoch[j]
    Displacement at reference epoch is defined as 0 (implicit reference).
    We drop the first epoch column (it's the zero-reference) and solve
    for relative displacements at epochs 1..N.
    """
    epoch_idx = {e: i for i, e in enumerate(epochs)}
    A = np.zeros((len(granules), len(epochs)), dtype=np.float32)
    for i, g in enumerate(granules):
        A[i, epoch_idx[g["sec"]]] = 1.0
        A[i, epoch_idx[g["ref"]]] = -1.0
    # Drop column for first epoch (reference → displacement=0)
    return A[:, 1:]


def sbas_invert(A, displacements):
    """
    SBAS least-squares inversion per pixel.
    displacements: (N_ifg, N_pixels)
    Returns: (N_epochs-1, N_pixels) cumulative displacement

    Uses rcond=1e-3 to truncate small singular values caused by temporal
    gaps in the interferogram network, preventing numerical blowup.
    """
    result, _, _, sv = np.linalg.lstsq(A, displacements, rcond=1e-3)
    print(f"  Singular values: min={sv.min():.3f}  max={sv.max():.3f}  "
          f"condition={sv.max()/sv.min():.1f}")
    return result   # shape: (N_epochs-1, N_pixels)


def fit_velocity(timeseries_m, epoch_years):
    """
    Linear velocity fit: displacement = v × t + c  per pixel.
    timeseries_m : (N_epochs, N_pixels)
    epoch_years  : (N_epochs,)  decimal years since first epoch
    Returns velocity (mm/year) shape (N_pixels,)
    """
    t = epoch_years
    t_mean = t.mean()
    t_dev = t - t_mean
    denom = (t_dev ** 2).sum()
    v = (t_dev[:, None] * timeseries_m).sum(axis=0) / denom   # m/year
    return v * 1000   # mm/year


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    import h5py

    print("Authenticating ...")
    earthaccess.login(strategy="netrc")

    print(f"Searching ARIA GUNW granules (track {TRACK}, {TEMPORAL[0]}–{TEMPORAL[1]}) ...")
    # Paginate in 2-year windows to avoid the 1000-result cap
    results = []
    seen_names = set()
    start_year = int(TEMPORAL[0][:4])
    end_year   = int(TEMPORAL[1][:4])
    for y in range(start_year, end_year, 2):
        window = (f"{y}-01-01", f"{min(y+2, end_year)}-01-01")
        batch = earthaccess.search_data(
            short_name="ARIA_S1_GUNW",
            bounding_box=(-122.8, 37.2, -121.5, 38.2),
            temporal=window,
            count=2000,
        )
        for r in batch:
            name = r["umm"]["GranuleUR"]
            if name not in seen_names:
                seen_names.add(name)
                results.append(r)
        print(f"  {window[0][:4]}–{window[1][:4]}: {len(batch)} granules")
    print(f"  Total unique: {len(results)} granules")
    granules = select_granules(results)

    # All unique acquisition epochs
    all_epochs = sorted(set(
        d for g in granules for d in [g["sec"], g["ref"]]
    ))
    print(f"Unique SAR epochs: {len(all_epochs)}")

    # Decimal years for each epoch (relative to first)
    t0 = all_epochs[0]
    epoch_years = np.array([(e - t0).days / 365.25 for e in all_epochs], dtype=np.float32)

    # Build design matrix
    A = build_design_matrix(granules, all_epochs)
    print(f"Design matrix: {A.shape}")

    # ── Stream each file and collect interferograms ──────────────────────────
    print(f"\nStreaming {len(granules)} interferograms (SF Bay Area crop only) ...")
    N_ifg = len(granules)
    lats_out = lons_out = None
    ifg_stack = None     # (N_ifg, H_ds, W_ds)
    mask_stack = None    # (N_ifg, H_ds, W_ds) coherence mask

    for i, g in enumerate(granules):
        t_start = time.time()
        try:
            fh = earthaccess.open([g["obj"]])[0]
            with h5py.File(fh, "r") as hf:
                phase, coh, lats_c, lons_c = read_crop(hf)
        except Exception as e:
            print(f"  [{i+1}/{N_ifg}] ERROR {g['name'][:40]}: {e}")
            continue

        # Convert phase → LOS displacement (metres)
        disp = (phase * PHASE_TO_M).astype(np.float32)

        # Spatial downsample
        disp_ds = disp[::DOWNSAMPLE, ::DOWNSAMPLE]
        coh_ds  = coh [::DOWNSAMPLE, ::DOWNSAMPLE]
        lats_ds = lats_c[::DOWNSAMPLE]
        lons_ds = lons_c[::DOWNSAMPLE]

        if ifg_stack is None:
            H, W = disp_ds.shape
            ifg_stack  = np.full((N_ifg, H, W), np.nan, dtype=np.float32)
            mask_stack = np.zeros((N_ifg, H, W), dtype=bool)
            lats_out, lons_out = lats_ds, lons_ds

        # Snap to canonical grid shape (tiles may differ by ±1 pixel)
        dh = disp_ds.shape[0] - H
        dw = disp_ds.shape[1] - W
        if dh != 0 or dw != 0:
            # Trim or zero-pad to (H, W)
            disp_ds = disp_ds[:H, :W] if dh >= 0 else np.pad(disp_ds, ((0,-dh),(0,0)))
            coh_ds  = coh_ds[:H, :W]  if dh >= 0 else np.pad(coh_ds,  ((0,-dh),(0,0)))
            disp_ds = disp_ds[:, :W] if dw >= 0 else np.pad(disp_ds, ((0,0),(0,-dw)))
            coh_ds  = coh_ds[:, :W]  if dw >= 0 else np.pad(coh_ds,  ((0,0),(0,-dw)))

        ifg_stack[i]  = disp_ds
        mask_stack[i] = coh_ds > COH_THRESH

        elapsed = time.time() - t_start
        print(f"  [{i+1:3d}/{N_ifg}] {g['sec'].date()} - {g['ref'].date()} "
              f"| dt={g['dt']:2d}d | coh>{COH_THRESH*100:.0f}%: "
              f"{mask_stack[i].mean()*100:.0f}% | {elapsed:.0f}s")

    if ifg_stack is None:
        print("No data loaded.")
        sys.exit(1)

    # ── SBAS inversion ───────────────────────────────────────────────────────
    print("\nRunning SBAS inversion ...")
    H, W = ifg_stack.shape[1], ifg_stack.shape[2]
    N_epochs = len(all_epochs)

    # Flatten spatial dims for matrix inversion
    ifg_flat = ifg_stack.reshape(N_ifg, H * W)   # (N_ifg, N_pix)

    # Global coherence mask: pixel valid if >50% of ifgs have good coherence
    global_mask = (mask_stack.mean(axis=0) > 0.3).reshape(H * W)
    print(f"  Valid pixels (after coherence mask): {global_mask.sum():,} / {H*W:,}")

    # Replace NaNs with zeros for the inversion (masked pixels handled post-hoc)
    ifg_flat_clean = np.where(np.isfinite(ifg_flat), ifg_flat, 0.0)

    # Invert: result shape (N_epochs-1, N_pix)
    ts_increments = sbas_invert(A, ifg_flat_clean)   # relative displacements

    # Cumulative displacement: prepend zero for first epoch
    ts_cumul = np.vstack([
        np.zeros((1, H * W), dtype=np.float32),
        ts_increments.astype(np.float32)
    ])  # (N_epochs, N_pix)

    # Mask invalid pixels
    ts_cumul[:, ~global_mask] = np.nan

    # ── Spatial detrending: remove common-mode atmospheric signal ─────────────
    # At each epoch, subtract the spatial median across all valid pixels.
    # Atmosphere is spatially smooth so this removes bulk tropospheric noise
    # while preserving differential (spatially varying) deformation signal.
    print("Removing common-mode atmospheric signal (spatial median per epoch) ...")
    for t in range(ts_cumul.shape[0]):
        epoch_vals = ts_cumul[t, global_mask]
        if len(epoch_vals) > 0:
            ts_cumul[t, global_mask] -= np.nanmedian(epoch_vals)

    # ── Velocity map ─────────────────────────────────────────────────────────
    print("Fitting linear velocity ...")
    velocity_mmyr = fit_velocity(ts_cumul, epoch_years)  # (N_pix,)
    velocity_mmyr[~global_mask] = np.nan
    velocity_map = velocity_mmyr.reshape(H, W)

    valid = np.isfinite(velocity_map)
    print(f"  Velocity p2/p98: {np.nanpercentile(velocity_map,2):.1f} "
          f"to {np.nanpercentile(velocity_map,98):.1f} mm/year")

    # Reshape time series back to (N_epochs, H, W)
    ts_map = ts_cumul.reshape(N_epochs, H, W) * 1000   # convert to mm

    # ── Save ──────────────────────────────────────────────────────────────────
    epoch_strs = [e.strftime("%Y-%m-%d") for e in all_epochs]
    np.savez_compressed(
        OUTPUT,
        velocity_map  = velocity_map,
        ts_map        = ts_map,
        lats          = lats_out,
        lons          = lons_out,
        epoch_years   = epoch_years,
        epoch_strs    = np.array(epoch_strs),
    )
    print(f"\nSaved results to {OUTPUT}")
    print("Next step: run  python make_heatmap.py")


if __name__ == "__main__":
    main()
