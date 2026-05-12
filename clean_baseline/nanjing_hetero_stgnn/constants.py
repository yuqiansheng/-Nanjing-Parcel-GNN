from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "地块+地铁+道路" / "地块+地铁+道路"
OUTPUT_ROOT = PROJECT_ROOT / "clean_baseline" / "outputs"

YEARS = list(range(2015, 2025))
HISTORY_YEARS = list(range(2015, 2024))
TARGET_YEAR = 2024

BLOCK_NUMERIC_COLS = [
    "地块面积",
    "容积率",
    "总建筑面积",
    "建筑密度",
    "建筑最大高度",
    "建筑平均高度",
]

BLOCK_CATEGORICAL_COLS = [
    "用地性质",
    "临路类型",
]

BLOCK_ID_COL = "DIKUAI_202"
BLOCK_CODE_COL = "CODE_ID"
POI_GROUP_COL = "type1"
POI_BLOCK_COL = "DIKUAI_202"

COMMON_POI_TYPES = [
    "交通设施服务",
    "住宿服务",
    "体育休闲服务",
    "公司企业",
    "医疗保健服务",
    "商务住宅",
    "政府机构及社会团体",
    "机动车服务",
    "生活服务",
    "科教文化服务",
    "购物服务",
    "金融保险服务",
    "风景名胜",
    "餐饮服务",
]

BLOCK_ADJ_TEMPLATE = DATA_ROOT / "地块" / "十年地块邻接关系" / "{year}地块邻接关系.csv"
BLOCK_PROP_TEMPLATE = DATA_ROOT / "地块" / "十年地块对齐属性信息" / "{year}地块属性信息_对齐.csv"
BLOCK_POI_TEMPLATE = DATA_ROOT / "地块" / "十年POI关联结果" / "{year}地块_POI关联结果.csv"

BLOCK_METRO_EDGE_TEMPLATE = (
    DATA_ROOT / "十年地铁+地铁相关的关系" / "地铁站（半径500m）-地块" / "{year}地铁站（半径500m）-地块.xlsx"
)
BLOCK_ROAD_EDGE_TEMPLATE = (
    DATA_ROOT / "十年路网+道路相关的关系" / "道路-地块" / "{year}道路-地块.xlsx"
)
METRO_FEATURE_TEMPLATE = (
    DATA_ROOT / "十年地铁+地铁相关的关系" / "地铁站点-线路段-线路几何信息" / "{year}地铁站点_几何信息.csv"
)
ROAD_FEATURE_TEMPLATE = (
    DATA_ROOT / "十年路网+道路相关的关系" / "道路-道路段几何信息" / "{year}道路_几何信息.csv"
)

METRO_ID_COL = "地铁ID"
ROAD_ID_COL = "道路ID"
GEOMETRY_LENGTH_COL = "长度（米）"
METRO_POINTS_COL = "经纬度坐标列表"
ROAD_POINTS_COL = "经纬度坐标点列表"
MIN_LON_COL = "最小经度"
MAX_LON_COL = "最大经度"
MIN_LAT_COL = "最小纬度"
MAX_LAT_COL = "最大纬度"
