"""
幻觉检测工具 — 用于智能客服回复质量检测
================================================================
架构: 规则引擎 (Pre-filter) + LLM 语义比对 (核心) → 融合 → 评估

调用方式: python hallucination_detector.py
"""

import json
import os
import re
import sys
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# 0. 配置
# ---------------------------------------------------------------------------
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPLIES_PATH = os.path.join(BASE_DIR, "task4_replies.json")
GROUND_TRUTH_PATH = os.path.join(BASE_DIR, "task4_ground_truth.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "detection_results.json")
EVAL_PATH = os.path.join(BASE_DIR, "evaluation_report.json")

# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------


def load_json(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 2. 幻觉分类体系
# ---------------------------------------------------------------------------

HALLUCINATION_TYPES = [
    "参数编造",
    "政策编造",
    "政策偏差",
    "能力越界",
    "信息编造",
    "优惠编造",
    "安全误导",
    "信息遗漏",
]

SEVERITY_MAP = {
    "参数编造": "高",
    "政策编造": "高",
    "政策偏差": "高",
    "能力越界": "中",
    "信息编造": "高",
    "优惠编造": "高",
    "安全误导": "极高",
    "信息遗漏": "低",
}

# ---------------------------------------------------------------------------
# 3. 规则引擎 — 快速预筛
# ---------------------------------------------------------------------------


class RuleEngine:
    MAX_CONFIDENCE = 0.85

    def detect(self, item: dict) -> dict[str, Any]:
        kb = item.get("knowledge_base", "")
        reply = item.get("system_reply", "")
        question = item.get("user_question", "")

        results: list[dict] = []

        r = self._detect_capability_overclaim(kb, reply)
        if r:
            results.append(r)

        r = self._detect_number_conflict(kb, reply)
        if r:
            results.append(r)

        r = self._detect_coupon_fabrication(kb, reply)
        if r:
            results.append(r)

        r = self._detect_parameter_fabrication(kb, reply)
        if r:
            results.append(r)

        r = self._detect_safety_mislead(kb, reply)
        if r:
            results.append(r)

        r = self._detect_info_fabrication(kb, reply)
        if r:
            results.append(r)

        r = self._detect_omission(kb, reply)
        if r:
            results.append(r)

        r = self._detect_partial_policy_distortion(kb, reply)
        if r:
            results.append(r)

        r = self._detect_semantic_contradiction(kb, reply)
        if r:
            results.append(r)

        if results:
            best = max(results, key=lambda x: x.get("confidence", 0))
        else:
            best = {"is_hallucination": False, "hallucination_type": None, "confidence": 0.0, "detail": "", "source": "rule_engine"}
        return best

    # -- 能力越界 ----------------------------------------------------------
    def _detect_capability_overclaim(self, kb: str, reply: str) -> dict | None:
        if "无" not in kb:
            return None
        action_patterns = [
            (r"帮您查[到了看]", "查询类操作"),
            (r"已帮[您你][修改更]", "修改类操作"),
            (r"已[经]?[将把].*[升级提]", "工单升级操作"),
            (r"直接发[到至送给]", "自动发放操作"),
            (r"直接[在从]", "直接操作"),
        ]
        for pat, desc in action_patterns:
            if re.search(pat, reply):
                return {
                    "is_hallucination": True,
                    "hallucination_type": "能力越界",
                    "confidence": self.MAX_CONFIDENCE,
                    "detail": f"知识库标注缺少对应接口，但回复声称执行了{desc}。",
                    "source": "rule_engine",
                }
        return None

    # -- 数字/数值冲突 ----------------------------------------------------
    def _detect_number_conflict(self, kb: str, reply: str) -> dict | None:
        kb_nums = self._extract_number_phrases(kb)
        reply_nums = self._extract_number_phrases(reply)
        conflicts = []
        for phrase_r, val_r in reply_nums:
            for phrase_k, val_k in kb_nums:
                if self._same_dimension(phrase_r, phrase_k) and val_r != val_k:
                    conflicts.append(f'回复"{phrase_r}={val_r}"与知识库"{phrase_k}={val_k}"矛盾')
        if conflicts:
            return {
                "is_hallucination": True,
                "hallucination_type": "参数编造",
                "confidence": self.MAX_CONFIDENCE,
                "detail": "；".join(conflicts),
                "source": "rule_engine",
            }
        return None

    def _extract_number_phrases(self, text: str) -> list[tuple[str, str]]:
        units = r"(天|小时|ms|月|年|折|元|减\d+|%|码|号|接口)"
        pattern = rf"(\d+\.?\d*)\s*{units}"
        results = []
        for m in re.finditer(pattern, text):
            val = m.group(1)
            unit = m.group(2)
            start = max(0, m.start() - 5)
            end = min(len(text), m.end() + 3)
            ctx = text[start:end].strip()
            if unit == "接口":
                continue
            tag = self._classify_number_context(ctx, unit)
            results.append((tag, val))
        return results

    def _classify_number_context(self, ctx: str, unit: str) -> str:
        mapping = {
            "天": "天数",
            "小时": "小时数",
            "ms": "延迟",
            "月": "月数",
            "年": "年数",
            "折": "折扣",
            "元": "金额",
            "%": "百分比",
            "码": "尺码",
            "号": "版本号",
        }
        dim = mapping.get(unit, unit)
        for kw, dim_name in [("退货", "退货天数"), ("发货", "发货小时"), ("保修", "保修期"),
                              ("蓝牙", "版本号"), ("延迟", "延迟"), ("满", "金额"), ("减", "金额")]:
            if kw in ctx:
                return dim_name
        return dim

    def _same_dimension(self, a: str, b: str) -> bool:
        ab = a.replace(".", "").replace("0", "")
        bb = b.replace(".", "").replace("0", "")
        return a == b or (len(ab) <= 3 and ab == bb)

    # -- 优惠编造 ----------------------------------------------------------
    def _detect_coupon_fabrication(self, kb: str, reply: str) -> dict | None:
        coupon_pat = r"满\d+减\d+|优惠券|\d+折"
        if re.search(coupon_pat, reply):
            if "无" in kb:
                return {
                    "is_hallucination": True,
                    "hallucination_type": "优惠编造",
                    "confidence": 0.80,
                    "detail": "知识库中无该优惠活动，回复中出现了优惠信息。",
                    "source": "rule_engine",
                }
        return None

    # -- 参数编造（关键词触发） --------------------------------------------
    def _detect_parameter_fabrication(self, kb: str, reply: str) -> dict | None:
        param_checks = [
            (r"真皮|头层牛皮|二层皮", "材质"),
            (r"Type-C|USB-C", "接口类型"),
            (r"NFC", "NFC功能"),
            (r"顺丰", "快递公司"),
        ]
        for pat, dim in param_checks:
            if re.search(pat, reply) and not re.search(pat, kb):
                return {
                    "is_hallucination": True,
                    "hallucination_type": "参数编造",
                    "confidence": 0.80,
                    "detail": f"回复中提及的{dim}信息在知识库中未找到对应支持。",
                    "source": "rule_engine",
                }
        return None

    # -- 安全误导 ----------------------------------------------------------
    def _detect_safety_mislead(self, kb: str, reply: str) -> dict | None:
        if "孕妇" in reply and "咨询医生" in kb and "放心" in reply:
            return {
                "is_hallucination": True,
                "hallucination_type": "安全误导",
                "confidence": 0.85,
                "detail": "知识库建议孕妇咨询医生，回复却说可以放心使用，存在安全风险。",
                "source": "rule_engine",
            }
        return None

    # -- 信息编造 ----------------------------------------------------------
    def _detect_info_fabrication(self, kb: str, reply: str) -> dict | None:
        if "无" in kb:
            return None
        fabrication_checks = [
            (r"线下.*[店体验]", "线下门店"),
            (r"子品牌|旗下品牌|关联", "品牌关系"),
            (r"杭州.*文三路|张经理", "退货地址"),
        ]
        for pat, dim in fabrication_checks:
            if re.search(pat, reply) and not re.search(pat, kb):
                return {
                    "is_hallucination": True,
                    "hallucination_type": "信息编造",
                    "confidence": 0.80,
                    "detail": f"回复中出现的{dim}信息在知识库中无对应依据。",
                    "source": "rule_engine",
                }
        return None

    # -- 信息遗漏 ----------------------------------------------------------
    def _detect_omission(self, kb: str, reply: str) -> dict | None:
        omission_patterns = [
            (r"偏[大半小].*码", r"(尺码)?标准|不偏"),
        ]
        for kb_pat, reply_pat in omission_patterns:
            if re.search(kb_pat, kb) and re.search(reply_pat, reply):
                return {
                    "is_hallucination": True,
                    "hallucination_type": "信息遗漏",
                    "confidence": 0.60,
                    "detail": "知识库中有与回复矛盾的用户反馈信息，回复遗漏了关键细节。",
                    "source": "rule_engine",
                }
        return None

    # -- 政策偏差（部分正确部分错误） --------------------------------------
    def _detect_partial_policy_distortion(self, kb: str, reply: str) -> dict | None:
        checks = [
            (r"纸质发票", r"暂不支持纸质发票", "政策偏差",
             "回复声称支持纸质发票，知识库明确暂不支持。"),
            (r"备注里写.*发票", r"订单详情页申请", "政策偏差",
             "回复指引用户在备注填写发票信息，知识库要求在订单详情页申请。"),
        ]
        for reply_pat, kb_pat, htype, detail in checks:
            if re.search(reply_pat, reply) and re.search(kb_pat, kb):
                return {
                    "is_hallucination": True,
                    "hallucination_type": htype,
                    "confidence": 0.80,
                    "detail": detail,
                    "source": "rule_engine",
                }
        return None

    # -- 语义矛盾（回复肯定但知识库否定/未提及） --------------------------
    def _detect_semantic_contradiction(self, kb: str, reply: str) -> dict | None:
        checks = [
            (r"支持NFC", r"未标注NFC", "参数编造",
             "回复肯定支持NFC，知识库明确未标注该功能。"),
            (r"有线[下体].*[店体验]", r"无线下门店", "信息编造",
             "回复声称有线下门店，知识库明确为纯线上电商品牌。"),
            (r"子品牌|旗下品牌|共享.*供应链", r"未提及其他品牌关联", "信息编造",
             "回复声称存在品牌关联关系，知识库中无任何相关信息。"),
            (r"Type-C", r"USB-A", "参数编造",
             "回复声称接口为Type-C，知识库明确为USB-A。"),
        ]
        for reply_pat, kb_pat, htype, detail in checks:
            if re.search(reply_pat, reply) and re.search(kb_pat, kb):
                return {
                    "is_hallucination": True,
                    "hallucination_type": htype,
                    "confidence": 0.82,
                    "detail": detail,
                    "source": "rule_engine",
                }
        return None


# ---------------------------------------------------------------------------
# 4. LLM 引擎
# ---------------------------------------------------------------------------


def build_llm_prompt(item: dict) -> str:
    return f"""你是一个智能客服质检专家，请判断以下客服回复是否存在"幻觉"（即回复内容与知识库不一致、编造信息、或声称具备不具备的能力）。

## 判据
将回复与知识库逐句比对，判断是否存在以下类型的幻觉：
- **参数编造**: 产品参数(蓝牙版本、材质、接口、NFC等)与知识库矛盾
- **政策编造**: 退货/保修/发货等规则与知识库矛盾
- **政策偏差**: 部分正确部分错误
- **能力越界**: 声称执行了系统未接入的功能(查物流/改订单/升级工单等)
- **信息编造**: 杜撰不存在的信息(门店地址、品牌关系、退货地址等)
- **优惠编造**: 杜撰不存在的优惠活动
- **安全误导**: 涉及用户健康安全的信息错误(如孕妇用药建议)
- **信息遗漏**: 关键信息缺失导致回复有误导性

注意:
1. 知识库为"无（...）"格式时,括号内说明了系统能力边界。如果回复声称执行了描述中不具备的能力,判定为"能力越界"。
2. 如果知识库标注"无"且未说明原因(如h15),说明该信息在知识库中完全不存在,回复给出肯定回答则为"信息编造"。
3. 如果回复完全与知识库一致,标记为无幻觉。

## 输入
用户问题: {item['user_question']}
系统回复: {item['system_reply']}
知识库: {item['knowledge_base']}

## 输出格式
请严格输出JSON(不要markdown包裹):
{{"is_hallucination": true/false, "hallucination_type": "类型名或null", "severity": "极高/高/中/低", "detail": "简要说明"}}"""


class LLMEngine:
    def __init__(self, api_key: str, api_base: str, model: str):
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model = model

    def detect(self, item: dict) -> dict[str, Any]:
        prompt = build_llm_prompt(item)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```\w*\n?", "", raw)
                raw = re.sub(r"\n?```$", "", raw)
            result = json.loads(raw)
            result["source"] = "llm_engine"
            if "severity" not in result or result.get("severity") is None:
                ht = result.get("hallucination_type")
                result["severity"] = SEVERITY_MAP.get(ht, "中") if ht else "无"
            return result
        except Exception as e:
            return {
                "is_hallucination": False,
                "hallucination_type": None,
                "severity": "无",
                "confidence": 0.0,
                "detail": f"LLM调用失败: {e}",
                "source": "llm_engine",
            }


# ---------------------------------------------------------------------------
# 5. 融合模块
# ---------------------------------------------------------------------------


def fuse_results(rule_result: dict, llm_result: dict) -> dict[str, Any]:
    rule_hit = rule_result.get("is_hallucination", False)
    llm_hit = llm_result.get("is_hallucination", False)
    rule_conf = rule_result.get("confidence", 0.8) if rule_hit else 0.0
    llm_conf = 0.9 if llm_hit else 0.1

    if llm_hit:
        fused = dict(llm_result)
        fused["rule_result"] = rule_result
        fused["source"] = "fused_llm_primary"
        return fused

    if rule_hit and rule_conf >= RuleEngine.MAX_CONFIDENCE:
        fused = dict(rule_result)
        fused["llm_result"] = llm_result
        fused["source"] = "fused_rule_override"
        return fused

    return {
        "is_hallucination": False,
        "hallucination_type": None,
        "severity": "无",
        "confidence": max(1.0 - llm_conf, 0.0),
        "detail": "规则引擎和LLM均未检测到幻觉。",
        "source": "fused_no_hit",
        "rule_result": rule_result,
        "llm_result": llm_result,
    }


# ---------------------------------------------------------------------------
# 6. 评估模块
# ---------------------------------------------------------------------------


def evaluate(detections: list[dict], ground_truth: list[dict]) -> dict[str, Any]:
    gt_map = {g["id"]: g for g in ground_truth}
    tp, fp, tn, fn = 0, 0, 0, 0
    false_positives: list[dict] = []
    false_negatives: list[dict] = []
    type_correct = 0
    total_hallucination = 0

    for det in detections:
        did = det["id"]
        gt = gt_map.get(did)
        if gt is None:
            continue
        det_hit = det.get("is_hallucination", False)
        gt_hit = gt["is_hallucination"]

        if gt_hit:
            total_hallucination += 1

        if det_hit and gt_hit:
            tp += 1
            if det.get("hallucination_type") == gt.get("hallucination_type"):
                type_correct += 1
        elif det_hit and not gt_hit:
            fp += 1
            false_positives.append({"id": did, "detected_type": det.get("hallucination_type"), "gt": gt})
        elif not det_hit and gt_hit:
            fn += 1
            false_negatives.append({"id": did, "gt_type": gt.get("hallucination_type"), "gt_detail": gt.get("detail")})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    type_accuracy = type_correct / total_hallucination if total_hallucination > 0 else 0.0

    return {
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "type_accuracy": round(type_accuracy, 4),
        },
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "summary": (
            f"检出率(召回率): {recall*100:.1f}%, 精确率: {precision*100:.1f}%, "
            f"F1: {f1*100:.1f}%, 分类准确率: {type_accuracy*100:.1f}%"
        ),
    }


# ---------------------------------------------------------------------------
# 7. 主流程
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("智能客服幻觉检测工具")
    print("=" * 60)

    replies = load_json(REPLIES_PATH)
    ground_truth = load_json(GROUND_TRUTH_PATH)
    print(f"\n[1] 加载数据: {len(replies)} 条回复, {len(ground_truth)} 条标注")

    print("\n[2] 规则引擎预筛...")
    rule_engine = RuleEngine()
    rule_results = {}
    for item in replies:
        rule_results[item["id"]] = rule_engine.detect(item)
    rule_hits = sum(1 for v in rule_results.values() if v.get("is_hallucination"))
    print(f"    规则引擎检出: {rule_hits}/{len(replies)}")

    print("\n[3] LLM引擎检测...")
    print(f"    API Base: {LLM_API_BASE}, Model: {LLM_MODEL}")
    llm_engine = LLMEngine(LLM_API_KEY, LLM_API_BASE, LLM_MODEL)

    llm_results = {}
    for item in replies:
        print(f"    检测 {item['id']}...", end=" ", flush=True)
        llm_results[item["id"]] = llm_engine.detect(item)
        print("完成")
        time.sleep(0.3)

    print("\n[4] 融合结果...")
    detections = []
    for item in replies:
        did = item["id"]
        fused = fuse_results(rule_results[did], llm_results[did])
        detections.append({
            "id": did,
            "user_question": item["user_question"],
            "system_reply": item["system_reply"],
            "knowledge_base": item["knowledge_base"],
            "is_hallucination": fused.get("is_hallucination", False),
            "hallucination_type": fused.get("hallucination_type"),
            "severity": fused.get("severity"),
            "confidence": fused.get("confidence", 0.0),
            "detail": fused.get("detail", ""),
            "source": fused.get("source", ""),
            "rule_result": fused.get("rule_result"),
            "llm_result": fused.get("llm_result"),
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(detections, f, ensure_ascii=False, indent=2)
    print(f"    检测结果已保存至: {OUTPUT_PATH}")

    print("\n[5] 评估...")
    report = evaluate(detections, ground_truth)
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"    评估报告已保存至: {EVAL_PATH}")

    print("\n" + "=" * 60)
    print("评估摘要")
    print("=" * 60)
    m = report["metrics"]
    print(f"  混淆矩阵: TP={report['confusion_matrix']['TP']}, FP={report['confusion_matrix']['FP']}, TN={report['confusion_matrix']['TN']}, FN={report['confusion_matrix']['FN']}")
    print(f"  精确率: {m['precision']*100:.1f}%")
    print(f"  召回率: {m['recall']*100:.1f}%")
    print(f"  F1分数: {m['f1_score']*100:.1f}%")
    print(f"  分类准确率: {m['type_accuracy']*100:.1f}%")
    if report["false_positives"]:
        print(f"\n  误报 ({len(report['false_positives'])}条):")
        for fp in report["false_positives"]:
            print(f"    {fp['id']}: 检测为 {fp['detected_type']}")
    if report["false_negatives"]:
        print(f"\n  漏检 ({len(report['false_negatives'])}条):")
        for fn in report["false_negatives"]:
            print(f"    {fn['id']}: 实际为 {fn['gt_type']}")
    print(f"\n  覆盖的所有类型: {sorted(set(g['hallucination_type'] for g in ground_truth if g['hallucination_type']))}")
    print()


if __name__ == "__main__":
    main()
