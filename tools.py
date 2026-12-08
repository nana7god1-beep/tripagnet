import json
import os
import re
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from ssl import SSLError
from time import monotonic, perf_counter
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener, urlopen
from zoneinfo import ZoneInfo

from capacity import ProviderBusy, map_lookup, provider_rate
from cities import CITIES
from models import Evidence, Place, RouteLeg, StayQuote, TraceEvent, TripRequest, VisitRule, WeatherDay

FIXTURES = Path(__file__).with_name("fixtures")
AMAP_POI = "https://lbs.amap.com/api/webservice/guide/api/newpoisearch"
AMAP_ROUTE = "https://lbs.amap.com/api/webservice/guide/api/newroute"
AMAP_WEATHER = "https://lbs.amap.com/api/webservice/guide/api/weatherinfo"
AMAP_LIMIT_CODES = {"10003", "10004", "10014", "10015", "10019", "10020", "10029", "10044"}


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def place_label(value: str) -> str:
    return re.sub(r"[\s·•・]+", "", normalize("NFKC", value)).casefold()


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def money_fen(value):
    if value in (None, "", []):
        return None
    return int(Decimal(str(value)) * 100)


class TravelTools:
    scenario = "online"

    def __init__(self, city="杭州"):
        self.city = city
        self.config = CITIES[city]
        rules = json.loads((FIXTURES / "visit_rules.json").read_text())
        self.rules = {name: VisitRule.model_validate(value) for name, value in rules.items()}
        self.trace: list[TraceEvent] = []
        self.cache = {}
        self._failures: dict[tuple, tuple[str, str]] = {}

    def begin_turn(self):
        self.trace.clear()
        self._failures.clear()

    def _call(self, tool, key, reason, fetch):
        cache_key = (tool, key)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if cache_key in self._failures:
            raise ToolError(*self._failures[cache_key])
        started = perf_counter()
        status = "ok"
        try:
            result = fetch()
            self.cache[cache_key] = result
            return result
        except ToolError as exc:
            status = exc.code
            self._failures[cache_key] = (exc.code, str(exc))
            raise
        finally:
            self.trace.append(TraceEvent(tool=tool, reason=reason, status=status,
                                         elapsed_ms=round((perf_counter() - started) * 1000, 2)))

    def search_places(self, kind: str, query: str, reason="地点匹配") -> list[Place]:
        return self._call("search_places", (kind, query), reason, lambda: self._search(kind, query))

    def get_weather(self, start: date, end: date) -> list[WeatherDay]:
        if end < start:
            raise ToolError("date_range", "天气查询结束日期应在起始日期之后")
        data = self._call("get_weather", self.city, "核对出游天气", self._weather)
        selected = [day for day in data if start <= day.day <= end]
        if not selected:
            raise ToolError("forecast_unavailable", "所选日期不在当前预报范围")
        return selected

    def get_visit_rules(self, place: Place, reason="获取开放规则") -> VisitRule:
        def fetch():
            rule = self.rules.get(place.name)
            if rule is None:
                raise ToolError("unknown_rule", f"{place.name} 缺少可核实的开放规则")
            return rule
        return self._call("get_visit_rules", place.id, reason, fetch)

    def catalogue_rule(self, query):
        label = place_label(query)
        for name, rule in self.rules.items():
            venue = rule.venue
            if venue and venue.city != self.city:
                continue
            aliases = venue.aliases if venue else []
            if label in {place_label(item) for item in (name, *aliases)}:
                return name, rule
        return None

    def get_stay_quote(self, hotel: Place, request: TripRequest, reason="确认住宿费用"):
        total = request.hotel_total_fen if request.hotel_name else None
        key = (hotel.id, request.arrival.date(), request.departure.date(), request.travelers, request.rooms, total)
        return self._call("get_stay_quote", key, reason, lambda: StayQuote(
            hotel_id=hotel.id, check_in=key[1], check_out=key[2], travelers=key[3], rooms=key[4],
            total_fen=total,
            evidence=Evidence(provider="用户", status="user" if total is not None else "unknown",
                              reference="住宿全程总价" if total is not None else "待询价"),
        ))

    def get_route(self, origin: Place, dest: Place, start: datetime, mode: str, reason="核算路程", *, less_walking=False):
        key = (origin.id, dest.id, start, mode, less_walking)
        if origin.id == dest.id:
            return RouteLeg(origin=origin, destination=dest, start=start, duration_min=0, walking_m=0,
                            fare_fen=0, evidence=Evidence(provider="规划器", status="estimated", reference="同一地点"))
        return self._call("get_route", key, reason, lambda: self._route(origin, dest, start, mode, less_walking))


class FixtureTools(TravelTools):
    scenario = "offline"

    def __init__(self, city="杭州"):
        super().__init__(city)
        self.fixture_reference = "fixtures/" + self.config.fixture
        data = json.loads((FIXTURES / self.config.fixture).read_text())
        self.places = {key: Place(id=key, name=name, address=address,
                                  evidence=Evidence(provider="演示样例", status="simulated", reference=self.fixture_reference))
                       for key, (name, address) in data["places"].items()}
        self.routes = data["routes"]
        grouped = {"station": ("east", "west"), "hotel": ("lakeside", "station")}
        self.groups = {kind: [key for key in keys if key in self.places] for kind, keys in grouped.items()}
        self.groups["attraction"] = [key for key in self.places if all(key not in group for group in self.groups.values())]
        for key in self.groups["attraction"]:
            name = self.places[key].name
            if name not in self.rules:
                self.rules[name] = VisitRule.model_validate({
                    "hours": {"opens": "08:00", "last_entry": "18:00", "closes": "19:00"},
                    "duration_min": 40, "admission_fen": 0,
                    "evidence": {"provider": "演示样例", "status": "simulated", "reference": "离线场景设定"},
                })
            elif key == "museum":
                self.rules[name] = self.rules[name].model_copy(update={"admission_fen": 0})

    def _weather(self):
        return [
            WeatherDay(day=date(2026, 12, d), condition=label, day_temp_c=temperature,
                       evidence=Evidence(provider="演示样例", status="simulated", reference="天气演示样例"))
            for d, label, temperature in ((7, "阴", 13), (8, "小雨", 11), (9, "多云", 14))
        ]

    def _search(self, kind, query):
        return [self.places[key] for key in self.groups[kind] if place_label(query.split(" @ ", 1)[0]) in place_label(self.places[key].name)]

    def _route(self, origin, dest, start, mode, less_walking):
        leg = self.routes.get(f"{origin.id}:{dest.id}") or self.routes.get(f"{dest.id}:{origin.id}")
        if leg is None:
            raise ToolError("no_route", f"{origin.name} → {dest.name} 无演示路线")
        duration, walking, fare = leg
        if mode == "walking":
            duration, walking, fare = duration * 2, duration * 140, 0
        return RouteLeg(origin=origin, destination=dest, start=start, duration_min=duration,
                        walking_m=walking, fare_fen=fare, transfer_count=0 if fare == 0 else 1,
                        details=["步行" if mode == "walking" else "公交与步行接驳（演示）"],
                        evidence=Evidence(provider="演示样例", status="simulated", reference=self.fixture_reference))


class AmapTools(TravelTools):
    def __init__(self, key: str, city="杭州", *, lookup=None):
        super().__init__(city)
        self.key = key
        self._account = sha256(key.encode()).digest()
        self._lookup = map_lookup if lookup is None else lookup
        rate = os.getenv("AMAP_QPS")
        self._rate = provider_rate(self._account, float(rate)) if rate else None
        network = os.getenv("AMAP_NETWORK", "system")
        if network not in {"system", "direct"}:
            raise ValueError("AMAP_NETWORK 只接受 system 或 direct")
        self._open = build_opener(ProxyHandler({})).open if network == "direct" else urlopen
        self.begin_turn()

    def begin_turn(self):
        super().begin_turn()
        self.cache.clear()
        self._deadline = None
        self._quota_message = None
        self.http_attempts = 0

    def _request(self, path, *, api_version="v5", background=False, **params):
        if self._quota_message:
            raise ToolError("rate_limited", self._quota_message)
        if self._deadline is None:
            self._deadline = monotonic() + 22
        if monotonic() >= self._deadline:
            raise ToolError("timeout", "地图查询已达到本轮时间上限")
        key = (self._account, api_version, path, tuple(sorted(params.items())))
        ttl = 90 if path.startswith("direction/") else 600
        try:
            return self._lookup.get(key, ttl, lambda: self._fetch(path, api_version, **params),
                                    deadline=self._deadline, background=background)
        except ProviderBusy as exc:
            raise ToolError("busy", str(exc)) from None
        except ToolError as exc:
            if exc.code == "rate_limited":
                self._quota_message = str(exc)
            raise

    def _fetch(self, path, api_version, **params):
        url = f"https://restapi.amap.com/{api_version}/" + path + "?" + urlencode({"key": self.key, **params})
        for attempt in range(2):
            try:
                if self._rate:
                    self._rate.acquire(deadline=min(self._deadline, monotonic() + .25))
                remaining = self._deadline - monotonic()
                if remaining <= 0:
                    raise ToolError("timeout", "地图查询已达到本轮时间上限")
                self.http_attempts += 1
                with self._open(url, timeout=min(remaining, 5)) as response:
                    result = json.load(response)
            except HTTPError as exc:
                if exc.code == 429:
                    raise ToolError("rate_limited", "高德 API 限流，请稍后重试") from None
                if attempt == 0 and exc.code >= 500:
                    continue
                raise ToolError("upstream", f"高德 API HTTP {exc.code}") from None
            except (TimeoutError, SSLError, URLError) as exc:
                reason = exc.reason if isinstance(exc, URLError) else exc
                if isinstance(reason, SSLError):
                    raise ToolError("tls", "与高德的 TLS 连接失败，请检查网络或代理设置") from None
                if attempt == 0:
                    continue
                if isinstance(reason, TimeoutError):
                    raise ToolError("timeout", "高德查询超时") from None
                raise ToolError("connection", "与高德的网络连接失败") from None
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise ToolError("invalid_response", "地图服务返回了无法读取的响应") from None
            if not isinstance(result, dict):
                raise ToolError("invalid_response", "地图服务返回了无法读取的响应")
            if str(result.get("status")) != "1":
                code = str(result.get("infocode", "未知状态"))
                if code in AMAP_LIMIT_CODES:
                    raise ToolError("rate_limited", f"高德 API 限流 ({code})，请稍后重试")
                raise ToolError("upstream", f"高德查询失败 ({code})")
            return result
        raise ToolError("timeout", "高德查询超时")

    def _weather(self):
        response = self._request("weather/weatherInfo", api_version="v3", city=self.config.adcode, extensions="all", background=True)
        days = []
        for forecast in response.get("forecasts") or []:
            reported = forecast.get("reporttime")
            evidence = Evidence(provider="高德天气预报", status="estimated", reference=AMAP_WEATHER,
                                observed_at=datetime.fromisoformat(reported) if reported else None)
            for item in forecast.get("casts") or []:
                if item.get("date") and item.get("dayweather"):
                    days.append(WeatherDay(
                        day=date.fromisoformat(item["date"]), condition=item["dayweather"],
                        day_temp_c=item.get("daytemp") or None, night_temp_c=item.get("nighttemp") or None,
                        evidence=evidence,
                    ))
        return days

    def _search(self, kind, query):
        types = {"station": "150100|150200", "hotel": "100000", "attraction": "110000|140100"}
        keyword = query.split(" @ ", 1)[0].strip()
        params = {"keywords": keyword or f"{self.city}酒店", "region": self.config.adcode,
                  "city_limit": "true", "page_size": 10}
        matched = self.catalogue_rule(keyword) if kind == "attraction" else None
        canonical, venue = (matched[0], matched[1].venue) if matched else (None, None)
        if venue:
            params["keywords"] = venue.aliases[0]
            names = {place_label(alias) for alias in [canonical, *venue.aliases]}
        else:
            params["types"] = types[kind]

        result = self._request("place/text", **params)
        places = {}
        for row in result.get("pois", []):
            if not row.get("location") or not row.get("id"):
                continue
            name, address = str(row.get("name", "")), str(row.get("address") or "地址待确认")
            if venue and (place_label(name) not in names or place_label(venue.address) not in place_label(address)):
                continue
            lon, lat = map(float, row["location"].split(","))
            places[row["id"]] = Place(id=row["id"], name=canonical if venue else name, address=address,
                                      longitude=lon, latitude=lat, evidence=Evidence(
                                          provider="高德 POI（GCJ-02）", status="queried",
                                          reference=AMAP_POI, observed_at=now()))
        if venue and not places:
            raise ToolError("unverified_place", f"未能匹配 {canonical} 的馆体与官方地址，请核对地图结果")
        return list(places.values())

    def _route(self, origin, dest, start, mode, less_walking):
        params = {label: f"{place.longitude:.6f},{place.latitude:.6f}"
                  for label, place in (("origin", origin), ("destination", dest))}
        route = self._request("direction/walking", **params, show_fields="cost") if mode == "walking" else self._request(
            "direction/transit/integrated", **params, city1=self.config.citycode, city2=self.config.citycode, strategy="3" if less_walking else "0",
            date=start.strftime("%Y-%m-%d"), time=start.strftime("%H-%M"), show_fields="cost")
        options = route.get("route", {}).get("paths" if mode == "walking" else "transits", [])
        decoded = []
        for option in options:
            cost = option.get("cost") or {}
            if not isinstance(cost, dict):
                cost = {"transit_fee": cost}
            seconds = cost.get("duration") or option.get("duration")
            if seconds in (None, "", []):
                continue
            meters = option.get("distance" if mode == "walking" else "walking_distance")
            segments = option.get("segments") or []
            lines = [line["name"] for segment in segments for line in
                     (segment.get("bus") or {}).get("buslines", [])[:1] if line.get("name")]
            walking_sections = [seg["walking"] for seg in segments if isinstance(seg.get("walking"), dict)]
            if meters in (None, "", []) and walking_sections and all(section.get("distance") for section in walking_sections):
                meters = sum(int(section["distance"]) for section in walking_sections)
            fare = money_fen(cost.get("transit_fee"))
            if fare is None:
                ride_sections = [seg for seg in segments if seg.get("bus") or seg.get("railway") or seg.get("taxi")]
                section_fares = [money_fen((seg.get("cost") or {}).get("transit_fee")) for seg in ride_sections]
                if section_fares and None not in section_fares:
                    fare = sum(section_fares)
            decoded.append(RouteLeg(
                origin=origin, destination=dest, start=start, duration_min=(int(seconds) + 59) // 60,
                walking_m=int(meters) if meters not in (None, "", []) else None,
                fare_fen=0 if mode == "walking" else fare,
                transfer_count=max(0, len(lines) - 1) if lines else None,
                details=lines or (["步行"] if mode == "walking" else []),
                evidence=Evidence(provider="高德路径规划", status="estimated", reference=AMAP_ROUTE, observed_at=now()),
            ))
        if not decoded:
            raise ToolError("no_route", f"{origin.name} → {dest.name} 没有可用路线")
        if less_walking:
            return min(decoded, key=lambda leg: (leg.walking_m is None, leg.walking_m or 0, leg.duration_min))
        return min(decoded, key=lambda leg: leg.duration_min)
