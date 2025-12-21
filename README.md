# MARC
Memory-Augmented RL Token Compression for Efficient Video Understanding


To achive VMR, we need to reconstruct the benchmark videos. 
run inference_script/eval_bench_VMR.py for each benchmark once, and the corresponding video will be alongside the original video in the benchmark folder


In archive/, you can find some useful scripts for evaluating other compression method on qwen2.5vl
Byte is the Dynamic compress method in our paper.
Also, when the compression rate changed from 1/64 to 8/64, the original structure has a little defect, typically in modeling_qwen and processing_qwen, when doing the long short term memory compression, so modeling_ratio9 update on this problem.

Configure as in https://github.com/tulerfeng/Video-R1 to setup.

after installing transformers-main, change the two script according to qwen2_5_vl/ to enable compression.

To try training, use training_script/

To try inference, use inference_script/
To achive VMR, we need to reconstruct the benchmark videos. 
run inference_script/eval_bench_VMR.py for each benchmark once, and the corresponding video will be alongside the original video in the benchmark folder