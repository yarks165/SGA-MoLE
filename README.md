# SGA-MoLE 

This repository open-sources the code and datas in our paper「**SGA-MoLE: Symmetric Gated Attention with Mixture of Low-Rank Experts for Multimodal Stance Detection**」.

## Datasets

Noted: Due to Twitter's [developer agreement and privacy policy](https://developer.x.com/en/more/developer-terms/agreement-and-policy), researchers are only permitted to public Post IDs and User IDs. 

We adopt three multi-domain multimodal stance detection benchmarks with 9 targets across text–image pairs from [MMSD dataset](https://github.com/Leon-Francis/Multi-Modal-Stance-Detection.git). To ensure data quality, we perform cleaning to remove inaccessible or incomplete samples.

## Requirements

Seeing in `requirement.txt`.

You could using `pip install -r requirement.txt` to install the required packages.

## Usage

Download your needed model weights into `model_state` or remove all `model_state/` dir prefix in all config files in `configs` to automatically download the model weights.

```
# baseline
sh scripts/run_baseline.sh

# baseline TMPT
sh scripts/run_tmpt.sh

# SGA_MoLE
sh scripts/run_sga_mole.sh
```

For our SGA_MoLE, after modifying the parameters related to the dataset, training settings, etc. in `scripts/sga_mole_config. yaml`, run the above code. For example:

```
trainDataset="mtse"          		# choose from [mtse, mwtwt, mtwq]
trainData="in_target"        		# choose from [in_target, zero_shot]
framework="tmpt"     				# choose from [tmpt, tmpt_gpt_cot]
trainModel="sga_roberta_vit"    	# choose from [sga_roberta_vit] 
runMode="normal"             		# choose from [sweep, wandb, normal]
cudaIdx="0"                 		# GPU idx
```

