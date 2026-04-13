"""
Interactive SF Bay Area displacement map.

Reads insar_results.npz produced by process_insar.py and generates
sf_displacement_heatmap.html with:
  - Velocity overlay (mm/year): red=subsidence, blue=uplift
  - Click anywhere on the map to see the time series chart for that pixel

Run after process_insar.py.
"""

import sys, json, io, base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import folium
from folium.raster_layers import ImageOverlay
from pathlib import Path

INPUT       = Path("insar_results.npz")
OUTPUT_HTML = Path("sf_displacement_heatmap.html")
MAP_CENTER  = [37.5, -122.15]
DOWNSAMPLE  = 4     # further thin time-series grid stored in HTML


def build_velocity_png(velocity_map, lats, lons):
    """RGBA PNG (base64) with diverging colormap; alpha ~ |velocity|."""
    vabs = max(np.nanpercentile(np.abs(velocity_map[np.isfinite(velocity_map)]), 98), 1.0)
    print(f"Velocity colour scale: +/-{vabs:.1f} mm/year")

    cmap = plt.get_cmap("RdBu")   # blue=negative(subsidence toward sensor or uplift?), red=positive
    norm_v = np.clip(velocity_map / (2 * vabs) + 0.5, 0, 1)
    rgba = cmap(np.where(np.isfinite(norm_v), norm_v, 0.5))

    alpha = np.clip(np.abs(velocity_map) / vabs * 2.0, 0, 1)
    alpha = np.where(np.isfinite(velocity_map), alpha, 0.0)
    rgba[:, :, 3] = alpha

    rgba_u8 = (rgba * 255).astype(np.uint8)
    H, W = rgba_u8.shape[:2]
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(rgba_u8, origin="upper", aspect="auto")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)
    plt.close(fig)
    buf.seek(0)
    png_b64 = "data:image/png;base64," + base64.b64encode(buf.read()).decode()

    bounds = [[float(lats.min()), float(lons.min())],
              [float(lats.max()), float(lons.max())]]
    return png_b64, bounds, vabs


def build_timeseries_json(ts_map, lats, lons, epoch_strs):
    """
    Build a downsampled JSON blob of time series data for the JS layer.
    Format: { "lats": [...], "lons": [...], "dates": [...], "ts": [[...], ...] }
    ts[i] = displacement time series (mm) for pixel at (lats[i], lons[i])
    """
    d = DOWNSAMPLE
    ts_ds  = ts_map[:, ::d, ::d]   # (N_epochs, H', W')
    lats_ds = lats[::d]
    lons_ds = lons[::d]

    H, W = ts_ds.shape[1], ts_ds.shape[2]
    # Flatten; only include pixels with valid data
    ts_flat = ts_ds.reshape(ts_ds.shape[0], H * W).T  # (N_pix, N_epochs)
    lat2d, lon2d = np.meshgrid(lats_ds, lons_ds, indexing="ij")
    lat_flat = lat2d.reshape(-1)
    lon_flat = lon2d.reshape(-1)

    valid = np.isfinite(ts_flat).any(axis=1)
    ts_valid   = ts_flat[valid]
    lat_valid  = lat_flat[valid]
    lon_valid  = lon_flat[valid]

    # Round to reduce JSON size
    ts_list = np.round(ts_valid, 1).tolist()
    # Replace NaN with null for JSON
    ts_clean = [[None if (v != v) else v for v in row] for row in ts_list]

    print(f"Time series JSON: {len(ts_clean):,} pixels × {len(epoch_strs)} epochs")
    return {
        "lats":  np.round(lat_valid, 4).tolist(),
        "lons":  np.round(lon_valid, 4).tolist(),
        "dates": list(epoch_strs),
        "ts":    ts_clean,
    }


def make_html(png_b64, bounds, vabs, ts_json_str, epoch_strs):
    m = folium.Map(location=MAP_CENTER, zoom_start=10, tiles="CartoDB dark_matter")
    map_var_name = m.get_name()

    ImageOverlay(
        image=png_b64,
        bounds=bounds,
        opacity=0.85,
        name="Velocity (mm/yr)",
        zindex=1,
    ).add_to(m)

    folium.LayerControl().add_to(m)

    legend = (
        '<div id="legend" style="position:fixed;bottom:30px;left:30px;z-index:1000;'
        'background:rgba(0,0,0,0.8);color:white;padding:14px 18px;border-radius:10px;'
        'font-family:sans-serif;font-size:13px;line-height:1.9">'
        "<b>LOS Velocity (mm/year)</b><br>"
        '<span style="font-size:11px;color:#bbb">ARIA S1 GUNW &bull; Track 035 &bull; 2016&ndash;2019</span><br>'
        '<div style="display:flex;align-items:center;gap:8px;margin-top:5px">'
        '<div style="width:160px;height:14px;'
        'background:linear-gradient(to right,#2166ac,#f7f7f7,#d6604d);border-radius:3px"></div>'
        '</div>'
        f'<div style="display:flex;justify-content:space-between;width:160px;font-size:11px">'
        f'<span>-{vabs:.0f}</span><span>0</span><span>+{vabs:.0f}</span></div>'
        '<div style="font-size:11px;margin-top:3px">'
        '<span style="color:#2166ac">&#9632;</span> Moving away from satellite<br>'
        '<span style="color:#d6604d">&#9632;</span> Moving toward satellite<br>'
        '<span style="color:#888;font-size:10px">(LOS; subsidence is typically blue/negative)</span>'
        '</div>'
        '<div style="font-size:10px;color:#aaa;margin-top:4px">'
        'Click map to see time series</div>'
        '</div>'
    )

    # Time series panel (hidden by default)
    ts_panel = """
<div id="ts-panel" style="display:none;position:fixed;bottom:30px;right:20px;
  z-index:2000;background:rgba(10,10,20,0.92);color:white;padding:16px;
  border-radius:10px;font-family:sans-serif;font-size:12px;width:420px">
  <div style="display:flex;justify-content:space-between;margin-bottom:8px">
    <b id="ts-title">Time Series</b>
    <span onclick="document.getElementById('ts-panel').style.display='none'"
          style="cursor:pointer;color:#aaa;font-size:16px">&times;</span>
  </div>
  <canvas id="ts-chart" width="390" height="200"></canvas>
</div>
"""

    # Inline JS: time series lookup + Chart.js rendering
    js_code = f"""
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns@3.0.0/dist/chartjs-adapter-date-fns.bundle.min.js"></script>
<script>
// Embedded time series data
const TS_DATA = {ts_json_str};
let tsChart = null;

function findNearestPixel(lat, lon) {{
  const lats = TS_DATA.lats;
  const lons = TS_DATA.lons;
  let bestIdx = 0, bestDist = Infinity;
  for (let i = 0; i < lats.length; i++) {{
    const d = (lats[i]-lat)**2 + (lons[i]-lon)**2;
    if (d < bestDist) {{ bestDist = d; bestIdx = i; }}
  }}
  return bestIdx;
}}

function showTimeSeries(lat, lon) {{
  const idx = findNearestPixel(lat, lon);
  const ts  = TS_DATA.ts[idx];
  const dates = TS_DATA.dates;

  const panel = document.getElementById('ts-panel');
  panel.style.display = 'block';
  document.getElementById('ts-title').textContent =
    'Displacement at ' + lat.toFixed(3) + '\u00b0N, ' + lon.toFixed(3) + '\u00b0E';

  const validPairs = dates.map((d,i) => ({{x: d, y: ts[i]}})).filter(p => p.y !== null);
  const ctx = document.getElementById('ts-chart').getContext('2d');
  if (tsChart) tsChart.destroy();
  tsChart = new Chart(ctx, {{
    type: 'line',
    data: {{
      datasets: [{{
        label: 'LOS displacement (mm)',
        data: validPairs,
        borderColor: '#4fc3f7',
        backgroundColor: 'rgba(79,195,247,0.15)',
        pointRadius: 3,
        pointHoverRadius: 5,
        tension: 0.2,
        fill: true,
      }}]
    }},
    options: {{
      responsive: false,
      scales: {{
        x: {{
          type: 'time',
          time: {{ unit: 'month', displayFormats: {{ month: 'MMM yy' }} }},
          ticks: {{ color: '#ccc', maxRotation: 45 }},
          grid: {{ color: 'rgba(255,255,255,0.1)' }}
        }},
        y: {{
          title: {{ display: true, text: 'Displacement (mm)', color: '#ccc' }},
          ticks: {{ color: '#ccc' }},
          grid: {{ color: 'rgba(255,255,255,0.1)' }}
        }}
      }},
      plugins: {{
        legend: {{ labels: {{ color: '#ccc' }} }},
        tooltip: {{ callbacks: {{ label: ctx => ctx.parsed.y.toFixed(1) + ' mm' }} }}
      }}
    }}
  }});
}}

// Hook directly into Folium's named map variable
window.addEventListener('load', function() {{
  {map_var_name}.on('click', function(e) {{
    showTimeSeries(e.latlng.lat, e.latlng.lng);
  }});
}});
</script>
"""

    m.get_root().html.add_child(folium.Element(legend))
    m.get_root().html.add_child(folium.Element(ts_panel))
    m.get_root().html.add_child(folium.Element(js_code))
    m.save(str(OUTPUT_HTML))
    print(f"Map variable: {map_var_name}")
    print(f"Saved: {OUTPUT_HTML.resolve()}")


def main():
    if not INPUT.exists():
        print(f"{INPUT} not found. Run process_insar.py first.")
        sys.exit(1)

    print(f"Loading {INPUT} ...")
    data = np.load(INPUT, allow_pickle=True)
    velocity_map = data["velocity_map"]
    ts_map       = data["ts_map"]
    lats         = data["lats"]
    lons         = data["lons"]
    epoch_strs   = data["epoch_strs"].tolist()

    print(f"Velocity map: {velocity_map.shape}")
    print(f"Time series: {ts_map.shape[0]} epochs, {ts_map.shape[1]}x{ts_map.shape[2]} pixels")

    print("Building velocity PNG overlay ...")
    png_b64, bounds, vabs = build_velocity_png(velocity_map, lats, lons)

    print("Building time series JSON ...")
    ts_json = build_timeseries_json(ts_map, lats, lons, epoch_strs)
    ts_json_str = json.dumps(ts_json, separators=(",", ":"))
    print(f"  JSON size: {len(ts_json_str)/1e6:.1f} MB")

    print("Building Folium map ...")
    make_html(png_b64, bounds, vabs, ts_json_str, epoch_strs)
    print("Done. Open sf_displacement_heatmap.html in your browser.")
    print("Click anywhere on the map to see the displacement time series.")


if __name__ == "__main__":
    main()
