"""Interactive demo: monitors and HMS smoke plumes by day, in one HTML file.

    python -m task1.demo_map --processed data/processed --hms-data data \
        --out output/task1/demo_map.html

The base map is Census state outlines built into the page, downloaded into
<hms-data>/boundaries/ the first time. There are no map tiles because
OpenStreetMap blocks pages opened straight from a file. Leaflet itself still
loads from the internet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import shapely

from . import data, query

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hms_smoke"))
import hms_smoke  # noqa: E402

# Pennsylvania with a margin, in degrees.
CLIP = shapely.box(-84.0, 37.5, -71.5, 44.5)
DENSITIES = ["Light", "Medium", "Heavy"]


def smoke_by_day(days, hms_data) -> dict:
    """{date: [GeoJSON feature per density class]}, clipped around Pennsylvania."""
    polys, status, _ = hms_smoke.load_days(list(days), hms_data, offline=True)
    polys = polys.to_crs("EPSG:4326")
    out = {}
    for day in days:
        features = []
        today = polys[polys["date"] == day]
        for density in DENSITIES:
            shapes = today.loc[today["density"] == density, "geometry"]
            if shapes.empty:
                continue
            area = shapely.union_all(shapes.values).intersection(CLIP).simplify(0.01)
            if not area.is_empty:
                features.append({"type": "Feature", "properties": {"density": density},
                                 "geometry": shapely.geometry.mapping(area)})
        out[f"{day:%Y-%m-%d}"] = {"status": status[day], "features": features}
    return out


def state_outlines(states) -> list:
    """GeoJSON features for the states around Pennsylvania, clipped to the map."""
    states = states.to_crs("EPSG:4326")
    features = []
    for row in states.itertuples():
        area = row.geometry.intersection(CLIP).simplify(0.01)
        if not area.is_empty:
            features.append({"type": "Feature", "properties": {"state": row.STUSPS},
                             "geometry": shapely.geometry.mapping(area)})
    return features


def monitors_by_day(daily: pd.DataFrame, stations: pd.DataFrame, days) -> dict:
    county = stations.set_index("station_id")["county_name"]
    out = {}
    for day in days:
        rows = daily[daily["date"] == day]
        out[f"{day:%Y-%m-%d}"] = [
            {"id": r.station_id, "county": county.get(r.station_id, ""),
             "lat": round(r.lat, 5), "lon": round(r.lon, 5),
             "pm25": round(r.pm25_ugm3, 1), "category": r.aqi_category,
             "density": None if pd.isna(r.density) else r.density}
            for r in rows.itertuples()
        ]
    return out


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smoke Signals: monitors and smoke plumes</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{margin:0;height:100%;font-family:system-ui,"Segoe UI",sans-serif;color:#191919}
 body{display:flex;flex-direction:column}
 header{padding:10px 14px;border-bottom:1px solid #e7e7e7;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
 h1{font-size:15px;margin:0 12px 0 0}
 select,button{font:inherit;padding:3px 8px}
 #slider{flex:1;min-width:180px}
 #date{font-weight:600;min-width:90px;font-variant-numeric:tabular-nums}
 #note{width:100%;font-size:13px;color:#666}
 #map{flex:1;background:#dce8f0}
 .city{font-size:12px;color:#555;white-space:nowrap;pointer-events:none}
 .legend{background:#fff;padding:8px 10px;border:1px solid #ccc;border-radius:4px;font-size:12px;line-height:18px}
 .legend i{display:inline-block;width:12px;height:12px;margin-right:6px;vertical-align:-2px;border:1px solid #444}
 .sensor{border:1px solid #191919;box-sizing:border-box}
 footer{padding:6px 14px;border-top:1px solid #e7e7e7;font-size:11px;color:#666}
</style></head><body>
<header>
 <h1>Smoke Signals</h1>
 <select id="period" aria-label="Period"></select>
 <button id="play">Play</button>
 <input id="slider" type="range" min="0" value="0" aria-label="Day">
 <span id="date"></span>
 <div id="note"></div>
</header>
<div id="map"></div>
<footer id="disclaimer" hidden>Underlying air quality data utilized by Smoke Signals is sourced
 from PurpleAir, a network of consumer sensors. Sensors are owned and managed by consumers,
 therefore PurpleAir does not guarantee data accuracy. All insights and claims are solely made
 by Smoke Signals.</footer>
<script>
const DATA = __DATA__;
const AQI = {"Good":"#00e400","Moderate":"#ffff00","Unhealthy for Sensitive Groups":"#ff7e00",
             "Unhealthy":"#ff0000","Very Unhealthy":"#8f3f97","Hazardous":"#7e0023"};
const SMOKE = {"Light":0.18,"Medium":0.34,"Heavy":0.52};
const map = L.map("map", {minZoom:6, maxZoom:11}).setView([40.9,-77.6],7);
map.attributionControl.addAttribution("Outlines: US Census Bureau | Smoke: NOAA HMS | Monitors: EPA AQS");
// States, then city names, both below the layer holding smoke and monitors.
map.createPane("states").style.zIndex = 250;
map.createPane("cities").style.zIndex = 350;
map.getPane("cities").style.pointerEvents = "none";
L.geoJSON(DATA.states, {pane:"states", interactive:false, style: f => f.properties.state === "PA"
  ? {color:"#555",weight:1.6,fillColor:"#fff",fillOpacity:1}
  : {color:"#aaa",weight:1,fillColor:"#f1f0ec",fillOpacity:1}}).addTo(map);
[["Erie",42.129,-80.085],["Pittsburgh",40.441,-79.996,[34,-48]],["State College",40.793,-77.860],
 ["Williamsport",41.241,-77.001],["Harrisburg",40.273,-76.887],["Scranton",41.409,-75.662],
 ["Allentown",40.602,-75.471],["Philadelphia",39.953,-75.165,[-14,-18]]]
.forEach(([name,lat,lon,anchor]) =>
  L.marker([lat,lon], {pane:"cities", interactive:false, keyboard:false,
    icon:L.divIcon({className:"city", html:name, iconSize:null, iconAnchor:anchor || [-8,-4]})}).addTo(map));
const smokeLayer = L.layerGroup().addTo(map), monitorLayer = L.layerGroup().addTo(map),
      sensorLayer = L.layerGroup().addTo(map);
if (DATA.sensors) {
  map.attributionControl.addAttribution(
    'Sensors: <a href="https://www.purpleair.com">Data from PurpleAir</a>, EPA corrected');
  document.getElementById("disclaimer").hidden = false;
  map.invalidateSize();
}
const legend = L.control({position:"bottomright"});
legend.onAdd = () => {
  const d = L.DomUtil.create("div","legend");
  d.innerHTML = "<b>Monitor: daily PM2.5 category</b><br>" +
    Object.entries(AQI).map(([k,c]) => `<i style="background:${c};border-radius:50%"></i>${k}`).join("<br>") +
    "<br><b>HMS smoke (whole air column)</b><br>" +
    Object.entries(SMOKE).map(([k,o]) => `<i style="background:rgba(60,60,60,${o})"></i>${k}`).join("<br>") +
    "<br><i style='background:#fff;border-width:3px;border-radius:50%'></i>Thick ring: under Medium/Heavy" +
    (DATA.sensors ? "<br><i style='background:#fff'></i>Square: PurpleAir sensor, corrected" : "");
  return d;
};
legend.addTo(map);
const $ = id => document.getElementById(id);
let days = [], timer = null;

function draw() {
  const day = days[+$("slider").value];
  const smoke = DATA.smoke[day], monitors = DATA.monitors[day];
  $("date").textContent = day;
  smokeLayer.clearLayers(); monitorLayer.clearLayers(); sensorLayer.clearLayers();
  const sensors = DATA.sensors ? DATA.sensors[day] : [];
  sensors.forEach(m => {
    const main = m.density === "Medium" || m.density === "Heavy";
    L.marker([m.lat,m.lon], {icon:L.divIcon({className:"", iconSize:[11,11],
        html:`<div class="sensor" style="width:11px;height:11px;background:${AQI[m.category]||"#999"};border-width:${main?3:1}px"></div>`})})
      .bindTooltip(`<b>PurpleAir sensor</b><br>PM2.5 ${m.pm25} \\u00b5g/m\\u00b3 corrected, ${m.category}<br>` +
        `Smoke overhead: ${m.density === null ? "unknown" : m.density}`)
      .addTo(sensorLayer);
  });
  smoke.features.forEach(f => L.geoJSON(f, {interactive:false,
    style:{color:"#3c3c3c",weight:0.5,fillColor:"#3c3c3c",fillOpacity:SMOKE[f.properties.density]/1.4}}).addTo(smokeLayer));
  let under = 0;
  monitors.forEach(m => {
    const main = m.density === "Medium" || m.density === "Heavy";
    if (main) under++;
    L.circleMarker([m.lat,m.lon], {radius:7,color:"#191919",weight:main?3.5:1,
        fillColor:AQI[m.category]||"#999",fillOpacity:0.95})
      .bindTooltip(`<b>${m.county} County</b> (${m.id})<br>PM2.5 ${m.pm25} \\u00b5g/m\\u00b3, ${m.category}<br>` +
        `Smoke overhead: ${m.density === null ? "unknown" : m.density}`)
      .addTo(monitorLayer);
  });
  const values = monitors.map(m => m.pm25).sort((a,b) => a-b), n = values.length;
  const median = n ? ((values[(n-1)>>1] + values[n>>1]) / 2).toFixed(1) : "n/a";
  const usable = smoke.status === "ok" || smoke.status === "no_polygons";
  $("note").textContent = `${n} monitors reporting, median PM2.5 ${median} \\u00b5g/m\\u00b3, ` +
    `${under} under Medium/Heavy smoke.` +
    (DATA.sensors ? ` ${sensors.length} PurpleAir sensors reporting.` : "") +
    (usable ? "" : ` No usable HMS file (${smoke.status}).`);
}
function setPeriod(name) {
  days = DATA.periods[name];
  $("slider").max = days.length - 1;
  const start = DATA.start[name];
  $("slider").value = Math.max(0, days.indexOf(start));
  draw();
}
Object.keys(DATA.periods).forEach(p => $("period").add(new Option(p,p)));
$("period").onchange = e => setPeriod(e.target.value);
$("slider").oninput = draw;
$("play").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "Play"; return; }
  $("play").textContent = "Pause";
  timer = setInterval(() => { $("slider").value = (+$("slider").value + 1) % days.length; draw(); }, 900);
};
setPeriod(Object.keys(DATA.periods)[0]);
</script></body></html>
"""


def sensors_by_day(sensors: pd.DataFrame, days) -> dict:
    """Corrected PurpleAir readings. Sensor names and ids are left off the page."""
    out = {}
    for day in days:
        rows = sensors[(sensors["date"] == day) & sensors["pm25_ugm3"].notna()]
        out[f"{day:%Y-%m-%d}"] = [
            {"lat": round(r.lat, 4), "lon": round(r.lon, 4),
             "pm25": round(r.pm25_ugm3, 1), "category": r.aqi_category,
             "density": None if pd.isna(r.density) else r.density}
            for r in rows.itertuples()
        ]
    return out


def build(processed, hms_data, out, sensors: pd.DataFrame | None = None) -> Path:
    """Pass `sensors` (from data.load_sensor_daily) to draw PurpleAir too. That
    page holds PurpleAir data, so it must not be committed or redistributed.
    """
    daily = data.load_daily(processed)
    stations = data.load_stations(processed)
    payload = {"periods": {}, "start": {}, "smoke": {}, "monitors": {},
               "states": state_outlines(hms_smoke.load_boundary(hms_data))}
    if sensors is not None:
        payload["sensors"] = {}
    for name in query.PERIODS:
        days = list(pd.date_range(*query.PERIODS[name]))
        payload["periods"][name] = [f"{d:%Y-%m-%d}" for d in days]
        # Open each period on its day with the highest median PM2.5.
        medians = query.in_period(daily, name).groupby("date")["pm25_ugm3"].median()
        payload["start"][name] = f"{medians.idxmax():%Y-%m-%d}"
        payload["smoke"].update(smoke_by_day(days, hms_data))
        payload["monitors"].update(monitors_by_day(daily, stations, days))
        if sensors is not None:
            payload["sensors"].update(sensors_by_day(sensors, days))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    out.write_text(PAGE.replace("__DATA__", text), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--hms-data", default="data")
    parser.add_argument("--out", default="output/task1/demo_map.html")
    args = parser.parse_args(argv)
    path = build(args.processed, args.hms_data, args.out)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
