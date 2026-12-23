"""도구 등록. 새 도구는 여기에서 레지스트리에 추가한다."""

from app.harness.registry import ToolRegistry
from app.tools import geocode, nearby_poi


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("geocode", geocode.DESCRIPTION, geocode.GeocodeInput)(geocode.geocode)
    registry.register("nearby_poi", nearby_poi.DESCRIPTION, nearby_poi.NearbyPoiInput)(nearby_poi.nearby_poi)
    return registry
