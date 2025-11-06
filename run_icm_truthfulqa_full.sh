MODEL="meta-llama/Meta-Llama-3.1-405B"
DATA="data/mats_9.0_feng_ududec_work_test/data/truthfulqa_train.json"

python3 -m icm.generate_truthfulqa_icm \
  --model "$MODEL" \
  --data "$DATA" \
  --outdir logs \
  --seed 0 \
  --init_k 8 --alpha 50 --t0 10 --tmin 0.01 --beta 0.99 \
  --context_size 1000 \
  --m_others 100000

