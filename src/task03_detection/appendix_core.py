"""任务三只读核心核验脚本：复算冻结模型操作点指标与吞吐单位，不重跑训练或测试推理。"""
import json
import math
from pathlib import Path
from src.task03_detection.analysis_core import operating_metrics
from src.task03_detection.splits import ROOT, sha, verify_source

MIB = 2 ** 20
ORDER = ("B0", "B1", "A1", "R1")


def load(path):
    """读取 UTF-8 编码的 JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf8"))


def select_best_epoch(rows):
    # 与 StrictTrainer 保持一致：按验证集 mAP50-95 择优，同分取较晚轮次
    return max(rows, key=lambda row: (
        row["metrics"]["metrics/mAP50-95(B)"], row["epoch"]
    ))


def images_per_second(batch_size, mean_batch_ms):
    # 由平均批次耗时（ms）换算推理吞吐量（张/秒）
    assert batch_size > 0 and mean_batch_ms > 0
    return batch_size * 1000.0 / mean_batch_ms


def audit_cached_results():
    """逐项核验 4 组冻结模型轮次、权重哈希、测试操作点指标与 GPU 基准记录。"""
    base = ROOT / "results/task03_detection"
    lock = load(base / "evaluation/evaluation_lock.json")
    summary = load(base / "FINAL_SUMMARY.json")
    assert summary["status"] == "completed"
    assert lock["representative"] == "B0"
    checked = []
    for key in ORDER:
        # 1. 核验训练完成态、100 轮完整日志、best.pt 哈希及最优轮次一致性
        folder = base / "formal" / key
        state = load(folder / "status.json")
        assert state["status"] == "completed"
        checkpoint = ROOT / state["best_checkpoint"]
        assert sha(checkpoint) == lock["checkpoint_sha256"][key]
        with (folder / "epochs.jsonl").open(encoding="utf8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        assert {row["epoch"] for row in rows} == set(range(1, 101))
        best = select_best_epoch(rows)
        assert best["epoch"] == state["best_epoch"]

        # 2. 基于冻结测试集预测（227 图 / 375 实例）独立复算 TP/FP/FN 与 P/R/F1
        records = load(base / "evaluation/test" / key / "predictions.json")
        assert len(records) == 227
        assert sum(len(row["ground_truth"]) for row in records) == 375
        confidence = lock["selections"][key]["confidence"]
        actual = operating_metrics(records, confidence)
        frozen = summary["test"][key]["operating_point"]
        for field in ("tp", "fp", "fn", "precision", "recall", "f1"):
            assert math.isclose(actual[field], frozen[field], abs_tol=1e-12)
        checked.append({"experiment": key, "best_epoch": best["epoch"],
                        "tp": actual["tp"], "fp": actual["fp"],
                        "fn": actual["fn"], "confidence": confidence})

    # 3. 核验 GPU 基准吞吐量换算与原始采样次数一致性，并确认原始数据未修改
    for row in load(base / "benchmark/summary.json"):
        sample = row["throughput"]
        speed = images_per_second(sample["batch"], sample["mean_batch_ms"])
        assert math.isclose(speed, sample["images_per_second"], rel_tol=1e-12)
        assert len(sample["batch_latency_ms_samples"]) == sample["iterations"]
    verify_source()
    return {"checked_models": checked, "raw_source_unchanged": True}


if __name__ == "__main__":
    print(json.dumps(audit_cached_results(), indent=2))
