export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

task=minerva_math 
length=256
block_length=8
draft_length=5
num_fewshot=0
steps=${length}
ratio=0.1
kv_cache=True
ssd=True
show_speed=True
verbose=False
# model_path='/data/public/model/hub/models--GSAI-ML--LLaDA-8B-Base/snapshots/ce71e3c2523f535e022bccedbda192eb8869fd44'
# model_path='/data/public/model/hub/LLaDA-8B-Instruct'
model_path='/data/public/model/hub/LLaDA-1.5'

accelerate launch --num_processes 1 --gpu_ids 0 eval_llada.py --tasks ${task} --num_fewshot ${num_fewshot} --limit ${ratio} \
--confirm_run_unsafe_code --model llada_dist \
--model_args model_path=${model_path},refresh_interval=8,gen_length=${length},draft_length=${draft_length},steps=${length},block_length=${block_length},show_speed=${show_speed},ssd=${ssd},verbose=${verbose},kv_cache=${kv_cache} \
--output_path /data/ANONYMIZED_USER/dllm-scsd_llada/eval_model/results/minerva-ns0-${length} --log_samples

# python postprocess_code.py /home/ANONYMIZED_USER/dllm-scsd/eval_model/results/humaneval-ns0-${length}