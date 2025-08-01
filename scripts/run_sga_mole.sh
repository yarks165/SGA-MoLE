#!/bin/bash

# ===== Hard coded configuration parameters =====
trainDataset=""          # choose from [mtse, mwtwt, mtwq]
trainData=""        # choose from [in_target, zero_shot]
framework="tmpt"     # choose from [tmpt, tmpt_gpt_cot]
trainModel="sga_roberta_vit"    # choose from [sga_roberta_vit] 
runMode=""             # choose from [sweep, wandb, normal]
cudaIdx="0"                  # GPU idx
# =========================

# Display configuration information
echo "train config："
echo "----------------------------------------"
echo "| dataset：   $trainDataset"
echo "| train setting： $trainData"
echo "| framework： $framework"
echo "| mdoel： $trainModel"
echo "| run mode： $runMode" 
echo "| GPU idx：  $cudaIdx"
echo "----------------------------------------"
echo "start training..."


currTime=$(date +"%Y-%m-%d_%T")
outputDir="/root/autodl-tmp/tmpt_logs/${trainData}"
fileName="run_sga.py"


if [ ! -d ${outputDir} ]; then
    mkdir -p ${outputDir}
fi


outputName="${outputDir}/${trainDataset}_${framework}_${trainModel}_${currTime}.log"


echo "trian log（save to ${outputName}）："
echo "------------------------------------------------------------"
nohup python -u ${fileName} \
  --cuda_idx ${cudaIdx} \
  --dataset_name ${trainDataset} \
  --model_name ${trainModel} \
  --${trainData} \
  --framework_name ${framework} \
  --${runMode} 2>&1 | tee ${outputName}

# Display end status
echo "------------------------------------------------------------"
echo "The training task has started, and the log continues to be written:"
echo "${outputName}"