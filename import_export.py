"""Import new activities from a Strava bulk export into activities.csv.

The Strava API now needs a paid subscription (see CLAUDE.md), so new activities
arrive via Strava's bulk export instead (strava.com -> Settings -> My Account ->
Download or Delete Your Account -> Request Your Archive). The export differs from
the API in ways that matter here, so this tool:

  * maps the export's activities.csv onto get_data.py's columns,
  * builds start_latlng + summary_polyline from the GPX/TCX/FIT files in the zip
    (simplified to Strava's own ~350-point density),
  * takes local time from travel_timeline.csv, because the export is UTC-only, and
  * cross-checks that timeline against watch clock offsets (FIT files), GPS start
    longitude and Strava's Morning/Lunch/Afternoon/Evening/Night names.

Only activities whose id isn't already in activities.csv are added. Existing rows
are never modified (checked before writing), and ids missing from the export are
reported, not deleted.

usage:
    python import_export.py path/to/export_123.zip            # dry run, report only
    python import_export.py path/to/export_123.zip --write    # update activities.csv
"""
import argparse
import ast
import gzip
import math
import struct
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / 'activities.csv'
TIMELINE_PATH = HERE / 'travel_timeline.csv'

COLUMNS = ['id', 'type', 'name', 'distance', 'moving_time', 'elapsed_time',
           'total_elevation_gain', 'start_date', 'start_date_local', 'start_latlng',
           'kilojoules', 'average_heartrate', 'max_heartrate', 'elev_high', 'elev_low',
           'average_speed', 'max_speed', 'location_city', 'location_state',
           'location_country', 'timezone', 'summary_polyline']
EXPORT_COLUMNS = ['Activity ID', 'Activity Date', 'Activity Name', 'Activity Type',
                  'Elapsed Time', 'Moving Time', 'Distance.1', 'Elevation Gain',
                  'Elevation High', 'Elevation Low', 'Average Speed', 'Max Speed',
                  'Average Heart Rate', 'Max Heart Rate', 'Filename']
# The export's "Activity Type" is the display name of the API's `type`; most map
# by dropping spaces/hyphens ("Weight Training" -> "WeightTraining").
TYPE_OVERRIDES = {'Rock Climb': 'RockClimbing', 'Canoe': 'Canoeing',
                  'HIIT': 'HighIntensityIntervalTraining'}
# Strava auto-names activities by local start hour.
NAME_HOURS = {'Morning': range(4, 11), 'Lunch': range(11, 13),
              'Afternoon': range(13, 18), 'Evening': range(18, 21),
              'Night': (21, 22, 23, 0, 1, 2, 3)}
POLYLINE_MAX_POINTS = 350


# ---------- timeline ----------

def load_timeline():
    tl = pd.read_csv(TIMELINE_PATH, comment='#')
    tl['from_utc'] = pd.to_datetime(tl['from_utc'], utc=True)
    for tz in tl['timezone']:
        ZoneInfo(tz)  # fail fast on a typo'd zone name
    return tl.sort_values('from_utc').reset_index(drop=True)


def tz_at(timeline, utc):
    hit = timeline[timeline['from_utc'] <= utc]
    return None if hit.empty else hit['timezone'].iloc[-1]


def standard_offset_h(tz):
    """Non-DST offset (the smaller of January/July works for both hemispheres)."""
    z = ZoneInfo(tz)
    return min(datetime(2026, m, 15, tzinfo=z).utcoffset() for m in (1, 7)).total_seconds() / 3600


def tz_label(tz):
    """Strava's API format, e.g. '(GMT-05:00) America/Toronto'."""
    m = int(round(standard_offset_h(tz) * 60))
    return f"(GMT{'+' if m >= 0 else '-'}{abs(m) // 60:02d}:{abs(m) % 60:02d}) {tz}"


# ---------- GPS tracks ----------

def _xml_points(data):
    root = ET.fromstring(data.lstrip())  # Strava TCX can have leading whitespace
    pts = []
    for el in root.iter():
        tag = el.tag.rsplit('}', 1)[-1]
        if tag == 'trkpt':  # GPX
            pts.append((float(el.get('lat')), float(el.get('lon'))))
        elif tag == 'Position':  # TCX
            v = {c.tag.rsplit('}', 1)[-1]: float(c.text) for c in el}
            pts.append((v['LatitudeDegrees'], v['LongitudeDegrees']))
    return pts


def _fit_points(data):
    """Minimal FIT decoder: GPS from `record` messages (20) and the watch's
    local-clock offset from the `activity` message (34). All other fields are
    skipped by their declared size."""
    if data[8:12] != b'.FIT':
        raise ValueError('not a FIT file')
    pos, end = data[0], data[0] + struct.unpack('<I', data[4:8])[0]
    defs, pts, offset = {}, [], None
    while pos < end:
        hdr = data[pos]
        pos += 1
        if hdr & 0x80:  # compressed-timestamp data message
            local = (hdr >> 5) & 0x03
        elif hdr & 0x40:  # definition message
            endian = '<' if data[pos + 1] == 0 else '>'
            gmsg = struct.unpack(endian + 'H', data[pos + 2:pos + 4])[0]
            nf = data[pos + 4]
            pos += 5
            fields = [(data[pos + 3 * i], data[pos + 3 * i + 1]) for i in range(nf)]
            pos += 3 * nf
            dev = 0
            if hdr & 0x20:  # developer fields
                nd = data[pos]
                pos += 1
                dev = sum(data[pos + 3 * i + 1] for i in range(nd))
                pos += 3 * nd
            defs[hdr & 0x0F] = (gmsg, endian, fields, dev)
            continue
        else:
            local = hdr & 0x0F
        gmsg, endian, fields, dev = defs[local]
        vals = {}
        for num, size in fields:
            if gmsg in (20, 34) and size == 4:
                fmt = 'i' if gmsg == 20 and num in (0, 1) else 'I'  # lat/lng are signed
                vals[num] = struct.unpack(endian + fmt, data[pos:pos + 4])[0]
            pos += size
        pos += dev
        if gmsg == 20 and vals.get(0, 0x7FFFFFFF) != 0x7FFFFFFF and vals.get(1, 0x7FFFFFFF) != 0x7FFFFFFF:
            pts.append((vals[0] * 180 / 2 ** 31, vals[1] * 180 / 2 ** 31))
        elif gmsg == 34 and 0xFFFFFFFF not in (vals.get(253, 0xFFFFFFFF), vals.get(5, 0xFFFFFFFF)):
            offset = vals[5] - vals[253]  # local_timestamp - timestamp, in seconds
    return pts, offset


def read_track(zf, member):
    """Return ([(lat, lng), ...], watch UTC offset in seconds or None)."""
    data = zf.read(member)
    if member.endswith('.gz'):
        data = gzip.decompress(data)
    if '.fit' in member:
        return _fit_points(data)
    return _xml_points(data), None


def encode_polyline(coords):
    """Google encoded polyline (1e-5 precision), the format of summary_polyline."""
    out, plat, plng = [], 0, 0
    for lat, lng in coords:
        ilat, ilng = round(lat * 1e5), round(lng * 1e5)
        for d in (ilat - plat, ilng - plng):
            v = ~(d << 1) if d < 0 else d << 1
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        plat, plng = ilat, ilng
    return ''.join(out)


def _rdp(coords, tol_m):
    """Ramer-Douglas-Peucker on a local equirectangular projection (metres)."""
    lat0 = math.radians(coords[0][0])
    xy = [(math.radians(b) * 6371000 * math.cos(lat0), math.radians(a) * 6371000) for a, b in coords]
    keep = [False] * len(xy)
    keep[0] = keep[-1] = True
    stack = [(0, len(xy) - 1)]
    while stack:
        s, e = stack.pop()
        (x1, y1), (x2, y2) = xy[s], xy[e]
        seg = math.hypot(x2 - x1, y2 - y1)
        best, idx = -1.0, -1
        for i in range(s + 1, e):
            px, py = xy[i]
            d = (abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1) / seg
                 if seg else math.hypot(px - x1, py - y1))
            if d > best:
                best, idx = d, i
        if best > tol_m:
            keep[idx] = True
            stack += [(s, idx), (idx, e)]
    return [c for c, k in zip(coords, keep) if k]


def simplify(coords):
    """Loosen the RDP tolerance until the route fits Strava's polyline density."""
    for tol in (1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50):
        s = _rdp(coords, tol)
        if len(s) <= POLYLINE_MAX_POINTS:
            break
    return s


def known_types():
    """SPORT_CATEGORIES keys from app.py, read without importing the dashboard."""
    tree = ast.parse((HERE / 'app.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'SPORT_CATEGORIES'
                                                for t in node.targets):
            return set(ast.literal_eval(node.value))
    return set()


def _num(v, default=None):
    return float(v) if pd.notna(v) else default


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description='Import new activities from a Strava bulk export.')
    ap.add_argument('export_zip')
    ap.add_argument('--write', action='store_true', help='update activities.csv (default: dry run)')
    ap.add_argument('--force', action='store_true', help='write even if timeline checks fail')
    args = ap.parse_args()

    timeline = load_timeline()
    types_ok = known_types()
    existing = pd.read_csv(CSV_PATH, dtype={'id': str})
    zf = zipfile.ZipFile(args.export_zip)
    ex = pd.read_csv(zf.open('activities.csv'))
    missing = [c for c in EXPORT_COLUMNS if c not in ex.columns]
    if missing:
        sys.exit(f"export activities.csv lacks {missing}; Strava may have changed the format")
    ex['id'] = ex['Activity ID'].astype('int64').astype(str)
    new = ex[~ex['id'].isin(set(existing['id']))].copy()
    new['utc'] = (pd.to_datetime(new['Activity Date'], format='%b %d, %Y, %I:%M:%S %p')
                  .dt.tz_localize('UTC'))
    new = new.sort_values('utc')

    errors, warnings, rows, located = [], [], [], []
    for _, r in new.iterrows():
        label = f"{r['id']} {r['utc']:%Y-%m-%d %H:%M}Z {r['Activity Name']!r}"
        tz = tz_at(timeline, r['utc'])
        if tz is None:
            errors.append(f"{label}: earlier than the first travel_timeline.csv row")
            continue
        local = r['utc'].tz_convert(ZoneInfo(tz))
        local_off = local.utcoffset().total_seconds()

        gps, watch_off = [], None
        if isinstance(r['Filename'], str):
            try:
                gps, watch_off = read_track(zf, r['Filename'])
            except Exception as e:
                warnings.append(f"{label}: couldn't read {r['Filename']} ({e}); imported without a route")

        if watch_off is not None and watch_off != local_off:
            errors.append(f"{label}: watch clock was UTC{watch_off / 3600:+g} but the timeline "
                          f"says {tz} (UTC{local_off / 3600:+g})")
        if gps:
            located.append((r['utc'], gps[0], tz))
            if abs(gps[0][1] / 15 - standard_offset_h(tz)) > 2.5:
                errors.append(f"{label}: started at ({gps[0][0]:.3f}, {gps[0][1]:.3f}), far from "
                              f"{tz}; is a trip missing from the timeline?")
        prefix = r['Activity Name'].split(' ', 1)[0]
        if prefix in NAME_HOURS and local.hour not in NAME_HOURS[prefix]:
            warnings.append(f"{label}: starts {local:%H:%M} local in {tz}, odd for {prefix!r}")

        atype = TYPE_OVERRIDES.get(r['Activity Type'],
                                   r['Activity Type'].replace(' ', '').replace('-', ''))
        if atype not in types_ok:
            warnings.append(f"{label}: type {atype!r} isn't in app.py SPORT_CATEGORIES "
                            "(it'll show as Other)")

        elapsed = int(r['Elapsed Time'])
        rows.append({
            'id': r['id'],
            'type': atype,
            'name': r['Activity Name'],
            'distance': _num(r['Distance.1'], 0.0),
            'moving_time': int(r['Moving Time']) if pd.notna(r['Moving Time']) else elapsed,
            'elapsed_time': elapsed,
            'total_elevation_gain': _num(r['Elevation Gain'], 0.0),
            'start_date': r['utc'].strftime('%Y-%m-%d %H:%M:%S+00:00'),
            'start_date_local': local.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'start_latlng': str([round(gps[0][0], 6), round(gps[0][1], 6)]) if gps else '[]',
            # The export's "Total Work" units are unverified and the app doesn't use
            # kilojoules, so it's left empty rather than guessed.
            'kilojoules': None,
            'average_heartrate': _num(r['Average Heart Rate']),
            'max_heartrate': _num(r['Max Heart Rate']),
            'elev_high': _num(r['Elevation High']),
            'elev_low': _num(r['Elevation Low']),
            'average_speed': _num(r['Average Speed'], 0.0),
            'max_speed': _num(r['Max Speed'], 0.0),
            'location_city': None, 'location_state': None, 'location_country': None,
            'timezone': tz_label(tz),
            'summary_polyline': encode_polyline(simplify(gps)) if len(gps) >= 2 else None,
        })

    # ---- report ----
    print(f"export: {len(ex)} activities, {len(ex) - len(new)} already in activities.csv, "
          f"{len(new)} new")
    if rows:
        add = pd.DataFrame(rows, columns=COLUMNS)
        print(f"new: {new['utc'].min():%Y-%m-%d} to {new['utc'].max():%Y-%m-%d}  "
              f"{add['type'].value_counts().to_dict()}")
        print(f"     with route: {int(add['summary_polyline'].notna().sum())}  "
              f"timezones: {add['timezone'].value_counts().to_dict()}")
    if located:
        print("GPS locations (each change of place, for checking the timeline):")
        prev = None
        for utc, (lat, lng), tz in located:
            if (round(lat), round(lng)) != prev:
                print(f"  {utc:%Y-%m-%d}  ({lat:.2f}, {lng:.2f})  timeline: {tz}")
            prev = (round(lat), round(lng))
    gone = sorted(set(existing['id']) - set(ex['id']))
    if gone:
        print(f"note: {len(gone)} ids in activities.csv aren't in the export (deleted on "
              f"Strava?); left in place: {', '.join(gone[:10])}{' ...' if len(gone) > 10 else ''}")
    for title, items in (('warnings', warnings), ('ERRORS', errors)):
        if items:
            print(f"{title} ({len(items)}):")
            for line in items:
                print("  " + line)

    if not args.write:
        print("dry run: rerun with --write to update activities.csv")
        return
    if errors and not args.force:
        sys.exit("not written: fix travel_timeline.csv, or pass --force if the check is wrong")
    if not rows:
        print("nothing to write")
        return

    old_text = CSV_PATH.read_text(encoding='utf-8')
    # Match existing dtypes so all-empty new columns don't change type inference
    add = pd.DataFrame(rows, columns=COLUMNS).astype(existing.dtypes.to_dict())
    combined = pd.concat([existing, add], ignore_index=True)
    combined['start_date'] = pd.to_datetime(combined['start_date'], format='ISO8601')
    combined = combined.sort_values('start_date', ascending=False, kind='stable')
    new_text = combined.to_csv(index=False, lineterminator='\n')
    changed = set(old_text.splitlines()) - set(new_text.splitlines())
    if changed:
        sys.exit(f"refusing to write: {len(changed)} existing rows would change")
    CSV_PATH.write_text(new_text, encoding='utf-8', newline='')
    print(f"wrote activities.csv: +{len(rows)} rows, {len(combined)} total. "
          "Next: python build_static.py")


if __name__ == '__main__':
    main()
