from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    adcode: str
    citycode: str
    station: str
    attraction: str
    demo_hotel: str
    fixture: str


CITIES = {
    "杭州": City("330100", "0571", "杭州东站", "杭州西湖博物馆·西博馆区", "西湖湖滨酒店（演示）", "hangzhou.json"),
    "上海": City("310000", "021", "上海虹桥站", "上海博物馆东馆", "浦东世纪大道酒店（演示）", "shanghai.json"),
}
