"""星临图志助手模块化原子任务层（自动进游戏设置切标准分辨率、零卸宠扫描小屋、断点增量扫描图鉴、粗到精原地换队刷技能、半自动模式）。"""
from tasks.ensure_1080p import Ensure1080pWindowedTask, is_strict_1080p_windowed
from tasks.farm_skills import SemiAutoTask, SkillFarmTask
from tasks.scan_boxes import WarehouseScanTask
from tasks.scan_dex import DexScanTask

__all__ = [
    "Ensure1080pWindowedTask",
    "is_strict_1080p_windowed",
    "WarehouseScanTask",
    "DexScanTask",
    "SkillFarmTask",
    "SemiAutoTask",
]
