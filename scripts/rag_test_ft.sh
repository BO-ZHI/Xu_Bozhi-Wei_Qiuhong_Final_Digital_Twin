#!/bin/bash

# pip install -e ".[torch,metrics]"
# pip install llama-index-llms-openai-like

# save the customer dataset ids
dataset_ids=(
  "AEKPLJ745WPQAGQ3GCMPZEB5257Q"
  "AEM3DAINMS53Y6VOQMQMI2IDUAXA"
  "AENVC7VAHAFY5BPSXZJFWVGSJ2RQ"
  "AEOITRWFOR3745VJRRJXXQQUJXCA"
  "AEPBNMDFPMUORSOWEKI2LCAWJL7A"
  "AEPY3WJN3G2XOBDIUN3RXMU7YXAA"
  "AEPZUCUDSE2EAZR4AGEFL4ULPAKA"
  "AEQ2P7WFOZXT2WM3WSFJPDWLXQAQ"
  "AEQIAKGSC3BQPDP4ZHVPP4R4VWWQ"
  "AERRWYU2TFQ3Z2INNXKAXZFZUBTQ"
  "AERX4PQFYR4PB2O6CKTCHK6CNBYQ"
  "AE3HMAARJIZHRMXABXVRSU3KJSPA"
  "AE3LZ5EMSN5BJ5USW4SJRDHI5M4A"
  "AE3P3AS4ZHTTN2O5HCDLHS6ORVHA"
  "AE47LUTO5OVRKZROXKA3ZG4UG6CQ" 
  "AE52IM2PQLICR4YQSBN6EN3VY2QA"
  "AE5ZL5A4P67XI7JTSS43J7B26VHA"
  "AE6543BDEBMDZILJ4VLHBZNNL2NA"
  "AE6CHAOE2U5GBCM34AUGQGEJLYSA"
  "AE6K5GUNE7E6TXDE4XG7R3FU7LQQ"
  "AE7BV6IMNPZ3F266H7PXMH3BZQNQ"
  "AE7L6TFFDGW4ABGV4TQ4ZBOABXTQ"
  "AEABXN5TJT74EPJDB3M6NTE2HUIA"
  "AEAFGI2LQNQMKV2H5ECNXAZE55BQ"
  "AEAVFBJPSKOZTILVRGREQ5E3MBEQ"
  "AEB2AFMBQPSN3CWXA2HMFNJPLQ2Q"
  "AEBMWK6ZSQSG6NNXSCOP7QOVPRRQ"
  "AEBXHUWOVPSOOTAUHYNGSM32GEHQ"
  "AECCEXRYXAFKLBRLXSLG434XB2LQ"
  "AECIAC7LDXUJFLDRNPZIPJC4H3NA"
  "AEDQTJTWAISEO6O7RWFEVJHZ3R5A"
  "AEF5Z6O4SVTAZYO2TMWNABL2JRGQ"
  "AEF66JCRA2IMQRQWWLWNLJRCJKBA"
  "AEFTRCMDX2VGCKEW46X2A35CXKCQ"
  "AEHCPKH32ZPZAFBJPDWOIYAZTFIA"
  "AEHO2AXCJYBOPB5L5334WMUFZQHQ"
  "AEHRGEZY25NF45HKHENEF4PXD4YA"
  "AEHXP4HGGR6EFKYG67LBFVEFGGAQ"
  "AEI2DZJPBLD364ARSRFGVJEAEN6Q"
  "AEI6TE7Y3M6XTPXDTSUOE5PXHBMA"
  "AEIJW3E3ZVFT3LUXPBCZ2KNYMZCA"
  "AEIQ2WRJ3J2EFIN57CKPIJBVHC2A"
  "AEJ5TTR6BMYJKVENHRDG3ENT6N3Q"
  "AEJOR7ZML2STBFQCQK67IT6V3TJQ"
  "AEK327AIT5LVYJFUAU4VVH3MQ5WA"
  "AEK7BFJFZ5ME3JO2PWIG2FQFSIMQ"
  "AEKLKQBQSZD3SD25GGOKF7P7RPMA"
  "AES3P456IBM4Y5WRBLYQEP4C22XQ"
  "AETRHZ342QZPPSKS5JTDCWJ2ISEA"
  "AEUJMAZASZM6KJJMJETVL25LO2UQ"
  "AEURN2UKLXMFGAFLDBDVT6OGGFRQ"
  "AE7BV6IMNPZ3F266H7PXMH3BZQNQ"
)


total_elapsed_time=0

for dataset_id in "${dataset_ids[@]}"
do

  echo "===================================================================================================================================================="
  echo "Starting training for dataset ID: $dataset_id"
  echo "===================================================================================================================================================="


  start_time=$(date +%s)

  echo "training"


  output_dir="/root/autodl-tmp/LLaMA-Factory/saves/Qwen-7B/lora/${dataset_id}"


  llamafactory-cli train \
      --stage sft \
      --do_train True \
      --model_name_or_path ./models/Qwen2.5-7B-Instruct \
      --preprocessing_num_workers 16 \
      --finetuning_type lora \
      --template default \
      --flash_attn auto \
      --dataset_dir data \
      --dataset $dataset_id \
      --cutoff_len 2048 \
      --learning_rate 5e-05 \
      --num_train_epochs 10.0 \
      --max_samples 100000 \
      --per_device_train_batch_size 1 \
      --gradient_accumulation_steps 4 \
      --lr_scheduler_type cosine \
      --max_grad_norm 1.0 \
      --logging_steps 5 \
      --save_steps 100 \
      --warmup_steps 0 \
      --packing False \
      --report_to none \
      --output_dir $output_dir \
      --bf16 True \
      --plot_loss True \
      --trust_remote_code True \
      --ddp_timeout 180000000 \
      --include_num_input_tokens_seen True \
      --optim adamw_torch \
      --lora_rank 8 \
      --lora_alpha 16 \
      --lora_dropout 0 \
      --lora_target all


  end_time=$(date +%s)


  elapsed_time=$((end_time - start_time))


  total_elapsed_time=$((total_elapsed_time + elapsed_time))


  echo "===================================================================================================================================================="
  echo "Training for dataset ID: $dataset_id completed."
  echo "Elapsed time: $elapsed_time seconds"
  echo "Output saved to: $output_dir"
  echo "===================================================================================================================================================="

  echo "===================================================================================================================================================="
  echo "rag for dataset ID: $dataset_id"
  echo "===================================================================================================================================================="


  python src/rag_gen_yaml.py --id_num ${dataset_id}


  API_PORT=8000 llamafactory-cli api examples/inference/qwen_7b_lora_sft.yaml &


  API_PID=$!


  python src/rag_vllm_ft.py --id_num ${dataset_id}

  kill $API_PID

  echo "finished"

done

echo "===================================================================================================================================================="
echo "All training iterations completed."
echo "Total elapsed time: $total_elapsed_time seconds"
echo "===================================================================================================================================================="
