# Copyright 2026 HouHackathon-CHP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Match reports using neural similarity, geographic distance, and time."""

import math
from datetime import datetime

from app.schemas.analysis import Candidate


MIN_DUPLICATE_COSINE = 0.89


def haversine_distance_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two GPS coordinates in meters."""
    r = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return r * c


def parse_iso_time(ts_str: str | None) -> float | None:
    """Parse ISO 8601 timestamp string into epoch seconds."""
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return None


def find_similar_reports(
    candidates: list[Candidate],
    similarities: list[float],
    query_lat: float | None = None,
    query_lon: float | None = None,
    query_time: str | None = None,
    threshold: float = 0.35,
    max_results: int = 3,
) -> list[dict]:
    """Find duplicate / similar civic reports using spatiotemporal fusion."""
    if not candidates:
        return []

    q_time_sec = parse_iso_time(query_time)
    matches = []

    for candidate, cosine in zip(candidates, similarities, strict=True):
        if cosine < MIN_DUPLICATE_COSINE:
            continue
        # E5 similarities typically occupy 0.70–1.00. Rescale before spatial fusion.
        text_score = (min(cosine, 1.0) - 0.70) / 0.30

        # 1. Geographic factor
        has_geo = (
            query_lat is not None
            and query_lon is not None
            and candidate.latitude is not None
            and candidate.longitude is not None
        )
        s_geo = 1.0
        geo_mismatch = False
        if has_geo:
            dist_m = haversine_distance_meters(query_lat, query_lon, candidate.latitude, candidate.longitude)
            if dist_m <= 50.0:
                s_geo = 1.0
            elif dist_m <= 1000.0:
                s_geo = max(0.0, 1.0 - (dist_m - 50.0) / 950.0)
            else:
                s_geo = 0.0

            if dist_m > 2000.0:
                geo_mismatch = True

        # 2. Temporal factor
        cand_time_sec = parse_iso_time(candidate.created_at)
        has_time = q_time_sec is not None and cand_time_sec is not None
        s_time = 1.0
        if has_time:
            delta_hours = abs(q_time_sec - cand_time_sec) / 3600.0
            if delta_hours <= 24.0:
                s_time = 1.0
            elif delta_hours <= 168.0:
                s_time = max(0.0, 1.0 - (delta_hours - 24.0) / 144.0)
            else:
                s_time = 0.0

        # 3. Composite Fusion Score
        if geo_mismatch:
            final_score = text_score * 0.20
        elif has_geo and has_time:
            final_score = 0.50 * text_score + 0.35 * s_geo + 0.15 * s_time
        elif has_geo:
            final_score = 0.60 * text_score + 0.40 * s_geo
        elif has_time:
            final_score = 0.80 * text_score + 0.20 * s_time
        else:
            final_score = text_score

        if final_score >= threshold:
            matches.append({"id": candidate.id, "similarity": round(final_score, 4)})

    return sorted(matches, key=lambda item: (-item["similarity"], item["id"]))[:max_results]
