<div align="center">
    <h1>Learning from the Self-future: On-policy Self-distillation for dLLMs</h1>
    <p>We introduce <strong>d-OPSD</strong>, the first OPSD framework tailored for dLLMs</p>
</div>


<div align="center">
  <hr width="100%">
</div>

**Updates:**

* 25-09-2026: **Our paper is accepted to NeurIPS 2026!**
* 17-08-2026: **Very important**, fix the trl bug and the warning format bug.
* 17-06-2026: We released [our paper](https://arxiv.org/abs/2606.18195)
* 15-06-2026: We released d-OPSD code.
<!-- * 04-11-2025: We released [our paper](https://dllm-reasoning.github.io/media/preprint.pdf) and [project page](https://dllm-reasoning.github.io). Additionally, the SFT code was open-sourced. -->

<div align="center">
  <hr width="100%">
</div>


## d-OPSD Environment

The environment configuration of d-OPSD is almost the same as the RLVR baseline [diffu-GRPO](https://github.com/dllm-reasoning/d1). However, there are some minor but important differences.

To set up the environment, first run (pay attention to the **trl version**):
```
cd d-opsd-code
conda env create -f env.yml
conda activate dOPSD
```

**Second, very important**, please go to your environment `/path/to/env/trl/trainer/grpo_trainer.py`, and modify line 424 to the followings:
```
# modify
# possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
possible_values = [n_gen for n_gen in range(1, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
```

Or you can choose to simply replace the original `/path/to/env/trl/trainer/grpo_trainer.py` with what we offered in this repo.

**Third, very important**, please replace the original `/path/to/env/trl/trainer/utils.py` with what we offered in this repo. This aligns the teacher-prompt-output via rewriting the function `print_prompt_completions_sample`. Alternatively, you can copy and paste from Line 1694-1757.

Finally, we give the real environment configuration we used for all experiments in `used-env.txt`, for debugging convenience. This configuration works like an alarm for Python 3.10 and CUDA 12.9, with A100 / H100 / B200 GPUs.


## d-OPSD Training

All training code is inside the `d-opsd` directory. To reproduce the training, run:
```
cd d-opsd-code
bash d-opsd/run/gsm/opsd.sh
bash d-opsd/run/math/opsd.sh
bash d-opsd/run/countdown/opsd.sh
bash d-opsd/run/sudoku/opsd.sh
```

Note: **Very important**, for A100 / H100 GPUs, the `BATCH_DIVIDE` in the script should be set to 8 to prevent OOM. For B200, the existing setting `BATCH_DIVIDE=4` works well.


## d-OPSD Evaluation

All evaluation code is inside the `eval` directory. First replace the checkpoint path in the scripts with your own, and run:
```
cd d-opsd-code
bash eval/run/gsm/opsd.sh
bash eval/run/math/opsd.sh
bash eval/run/countdown/opsd.sh
bash eval/run/sudoku/opsd.sh
```

This evaluation saves the generations. Second, replace the generation directory in `eval/parse_and_get_acc.py` with your owns, and run the following to obtain the accuracy:
```
cd d-opsd-code/eval
python parse_and_get_acc.py
```

## Citation

If you use FlashLoop in research, please cite it:

```bibtex
@article{luo2026learning,
  title={Learning from the Self-future: On-policy Self-distillation for dLLMs},
  author={Luo, Yifu and Chen, Zeyu and Wang, Haoyu and Hu, Xinhao and Zhang, Yuxuan and Sha, Zhizhou and Liu, Shiwei},
  journal={arXiv preprint arXiv:2606.18195},
  year={2026}
}
```

