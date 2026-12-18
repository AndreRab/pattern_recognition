from __future__ import annotations

import pandas as pd

from petseg.config import TABLES_DIR, display_name


def _fmt_time(row: pd.Series, mean_col: str, std_col: str) -> str:
    mean = row.get(mean_col)
    if pd.isna(mean):
        return "—"
    std = row.get(std_col)
    if std is None or pd.isna(std):
        return f"{mean:.1f}"
    return f"{mean:.1f} ± {std:.1f}"


def write_test_metrics_md(summary: pd.DataFrame) -> None:
    has_time = "Czas CPU [ms]" in summary.columns
    headers = ["Metoda", "Średnie IoU", "Średnie Dice"]
    align = ["---", "---:", "---:"]
    if has_time:
        headers += ["CPU [ms]", "GPU [ms]"]
        align += ["---:", "---:"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for _, row in summary.iterrows():
        cells = [
            display_name(str(row["Metoda"])),
            f"{row['Średnie IoU']:.4f}",
            f"{row['Średnie Dice']:.4f}",
        ]
        if has_time:
            cells += [
                _fmt_time(row, "Czas CPU [ms]", "Std CPU [ms]"),
                _fmt_time(row, "Czas CUDA [ms]", "Std CUDA [ms]"),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    if has_time and "Std CPU [ms]" in summary.columns:
        lines += [
            "",
            "Czas: średnia z 50 zdjęć testowych, każde zdjęcie 15 powtórzeń (po 3 wywołaniach rozgrzewki); "
            "± to odchylenie standardowe średnich czasów poszczególnych zdjęć.",
        ]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "test_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
