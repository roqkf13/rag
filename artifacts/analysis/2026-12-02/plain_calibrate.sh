#!/usr/bin/env bash
# 2단계 눈금 확인: 리더보드 후보 7개를 plain·plain_pilot으로 잰다(C를 먼저 — D·F·H가 같은 Haiku 입력을 캐시로 쓴다)
cd "$(dirname "$0")/../../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
for pair in "haiku8-cells:C" "cells-expand500:D" "expand-forward:F" "guard30:H" "dedup:A" "haiku8:B" "rewrite:G"; do
  preset=${pair%%:*}; tag=${pair##*:}
  echo "== $tag ($preset)"
  .venv/bin/python run.py eval --preset "$preset" --splits plain,plain_pilot \
    --change "실제 질문 모양 평가셋 2단계 눈금 확인: 후보 $tag" 2>&1 | grep -E "MRR|LLM 호출|run_id|Error|rror"
done
