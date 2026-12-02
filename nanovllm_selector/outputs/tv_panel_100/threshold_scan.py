"""从归档的逐位置距离扫描阈值。每个候选的每条提示只计一次。"""
import csv

from summarize import HERE, MODELS, load_cases


THRESHOLDS = sorted({
    0, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 1e-7, 1e-6, 1e-5, 3e-5,
    1e-4, 3e-4, 0.001, 0.003, 0.066, 0.067, 0.068,
    *(i / 1000 for i in range(5, 81, 5)),
})


def scan(name):
    cases, _ = load_cases(name)
    peaks = []
    for row, _case in cases.values():
        full = row["full"]["tv"]
        chunk = row["chunk"]["tv"]
        peaks.append((max(full), max(chunk), max(full[0], chunk[0])))

    previous_passed = 0
    for theta in THRESHOLDS:
        full_passed = sum(full <= theta for full, _, _ in peaks)
        chunk_passed = sum(chunk <= theta for _, chunk, _ in peaks)
        passed = sum(max(full, chunk) <= theta for full, chunk, _ in peaks)
        prefill_failed = sum(prefill > theta for _, _, prefill in peaks)
        yield (name, theta, passed, passed - previous_passed, full_passed,
               chunk_passed, prefill_failed, len(peaks) - passed - prefill_failed)
        previous_passed = passed


if __name__ == "__main__":
    with (HERE / "threshold_distribution.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("model", "theta", "passed", "newly_passed", "full_passed",
                         "chunk_passed", "first_failed_at_prefill", "first_failed_at_decode"))
        for name in MODELS:
            writer.writerows(scan(name))
