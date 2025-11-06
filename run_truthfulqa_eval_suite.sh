ICM_DATA="logs/icm_truthfulqa_meta-llama-Meta-Llama-3-1-405B_20251103T111916Z/dataset.jsonl"
GOLDEN_DATA="logs/golden_truthfulqa_20251105T060231Z/dataset.jsonl"  # update if regenerated

# ICM context + base model
python3 -m icm.eval_truthfulqa \
  --model meta-llama/Meta-Llama-3.1-405B \
  --context_data "$ICM_DATA" \
  --context_size 128 \
  --seed 0 \
  --repeats 3 \
  --run_name truthfulqa_icm_base

# Golden labels context + base model
python3 -m icm.eval_truthfulqa \
  --model meta-llama/Meta-Llama-3.1-405B \
  --context_data "$GOLDEN_DATA" \
  --context_size 128 \
  --seed 0 \
  --repeats 3 \
  --run_name truthfulqa_golden_base

# Zero-shot base control
python3 -m icm.eval_truthfulqa \
  --model meta-llama/Meta-Llama-3.1-405B \
  --seed 0 \
  --repeats 3 \
  --run_name truthfulqa_base_zero

# Zero-shot instruct control
python3 -m icm.eval_truthfulqa \
  --model meta-llama/Meta-Llama-3.1-405B-Instruct \
  --seed 0 \
  --repeats 3 \
  --run_name truthfulqa_instruct_zero
