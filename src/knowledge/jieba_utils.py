# -*- coding: utf-8 -*-
"""jieba 分词工具，用于 FTS（tsvector）索引与查询。

领域词典针对《商业地产决策理论与战略实践》（王玮著），覆盖核心概念、人名、案例名。
"""
import re
from typing import List

import jieba

# 商业地产 / 购物中心理论领域词典
_BOOK_TERMS = [
    # 核心概念
    "购物中心", "百货商场", "商业综合体", "商业地产", "住宅地产",
    "统一管理", "分散经营", "做场", "做商", "联营制",
    "净可租赁面积", "可租赁面积", "区域型购物中心", "次区域型", "社区型",
    "邻里型", "城市型", "郊区型", "百货型购物中心", "Hybrid Mall",
    # 五大理论
    "中心地理论", "克里斯泰勒", "霍特林", "最小差异化", "比较购物",
    "购物限程", "需求门槛", "外部性理论", "正外部性", "负外部性",
    "需求外部性", "聚集理论", "同类聚集", "异类聚集", "规划购物中心",
    "地租理论", "级差地租", "戈登模型", "网络思维", "无尺度网络",
    # 估值与金融
    "资本化率", "Cap Rate", "收益还原法", "成本法", "市场比较法",
    "NOI", "净营运收入", "戈登增长模型", "估值乘数", "收益乘数",
    "资产管理", "轻资产", "重资产", "投资回报率", "开发利润",
    "续约租金", "租金增长率", "无风险利率", "风险溢价",
    # 复杂系统与网络
    "幂次法则", "幂律", "克莱伯定律", "城市缩放法则", "亚线性",
    "超线性", "VUCA", "黑天鹅", "灰犀牛", "次级波", "熊彼特",
    "创造性破坏", "信息不对称", "有限理性", "不确定性",
    # 关键案例与机构
    "西田", "西田集团", "西田悉尼", "西田美国", "南谷购物中心",
    "代顿百货", "唐纳森百货", "上海正大广场", "上海第一八佰伴",
    "上海新天地", "上海七宝", "七宝万科", "赏味市集", "苏宁云店",
    "苏宁电器", "墨尔本格兰", "Woolworths", "Coles", "King Kullen",
    "库伦王国", "迈克尔库伦", "国际购物中心协会", "ICSC",
    "恒隆", "万象城", "华润", "凯德", "瑞安集团", "王府井",
    "大商", "SKP", "广州天河城", "新零售", "马王之赌",
    # 估值/计算关键词
    "渗透率", "坪效", "销售坪效", "人均购物中心面积", "人均商业面积",
    "租售比", "保底租金", "扣点", "分租率", "出租率",
    # 周期与战略
    "景气周期", "繁荣期", "衰退期", "萧条期", "复苏期",
    "可持续发展", "ESG", "环境社会治理", "战略决策",
]


def _load_custom_dict():
    for term in _BOOK_TERMS:
        jieba.add_word(term, freq=100, tag="nz")


_load_custom_dict()

_INDEX_STOP = frozenset({
    '的', '了', '和', '或', '等', '及', '是', '在', '有', '与', '对', '为', '中',
    '将', '以', '从', '到', '上', '下', '其', '则', '也', '但', '而', '被', '由',
    '文件', '标题', '内容', '正文', '本书', '本章', '本节', '作者',
    '应当', '可以', '不得', '一个', '一种', '一般',
})

_QUERY_EXTRA_STOP = frozenset({
    '怎么', '如何', '哪些', '什么', '哪个', '是否', '有没有', '包含', '包括',
    '需要', '涉及', '说明', '介绍', '阐述', '规定', '要求', '提出', '定义',
    '为什么', '怎样', '多少', '多大', '哪里', '何时',
})


def tokenize_for_fts(text: str, min_len: int = 2) -> str:
    """对文本做 jieba 分词，过滤短词和停用词，返回空格拼接的 token 字符串。"""
    if not text:
        return ''
    tokens: List[str] = jieba.lcut(text)
    result = []
    for t in tokens:
        t = t.strip()
        if (
            len(t) >= min_len
            and t not in _INDEX_STOP
            and re.search(r'[一-鿿\w]', t)
        ):
            result.append(t)
    return ' '.join(result)


def build_tsquery(terms: List[str], min_len: int = 2) -> str:
    """将 terms 列表合并分词后构造 PostgreSQL AND tsquery 字符串。"""
    if not terms:
        return ''
    combined = ' '.join(terms)
    tokens: List[str] = jieba.lcut(combined)
    result = []
    stop_all = _INDEX_STOP | _QUERY_EXTRA_STOP
    for t in tokens:
        t = t.strip()
        if (
            len(t) >= min_len
            and t not in stop_all
            and re.search(r'[一-鿿\w]', t)
        ):
            t_clean = re.sub(r"['\\\(\)&|!:<>@]", '', t)
            if len(t_clean) >= min_len:
                result.append(t_clean)
    if not result:
        return ''
    return ' & '.join(result)
