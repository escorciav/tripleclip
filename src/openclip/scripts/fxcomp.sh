SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
if [[ ":$PYTHONPATH:" != *":$SCRIPT_DIR/..:"* ]]; then
    export PYTHONPATH="$SCRIPT_DIR/..:$PYTHONPATH"
fi

cd "$SCRIPT_DIR/.."
EXP_NAME=vitb32-synthclip-mix3m0-fxcomp-0
export CUDA_VISIBLE_DEVICES=0
python src/main.py \
    --model_name 'ViT-B-32_synthclip' \
    --pretrained /scratch1/users/v.castillo/slip_logs/vitb32-synthclip-scratch-mix3m-0/checkpoint.pt \
    --train --lr 0.00005 --epochs 40 --batch_size 512 \
    --synth --data_dir /scratch1/users/v.castillo/cache \
    --val_data_dir /scratch1/datasets/coco \
    --log_dir /scratch1/users/v.castillo/tclip_logs/$EXP_NAME \
    --wandb_id $EXP_NAME