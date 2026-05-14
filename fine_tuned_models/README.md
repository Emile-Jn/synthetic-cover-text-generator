# Fine-tuned models
Model weights are not saved in Github, because they are too large.

On the slurm cluster, this folder contained these fine-tuned models, obtained by 
running train_lora.py with different configurations:  

20260219_1137_quiet-grass-3  
20260316_1352_denim-valley-9  
20260316_1955_giddy-feather-11  
20260316_2106_wandering-lake-12  
20260316_2119_dauntless-bee-13  
20260317_1614_fresh-capybara-14  
20260317_1619_hardy-music-15  
20260317_1629_sweet-spaceship-16  
20260317_1717_decent-darkness-17  
20260317_1737_royal-fire-18  
checkpoint-2  
checkpoint-500  
checkpoint-626  
imdb_qwen3_mimic  

The following models were deleted from the cluster because they only served as training speed tests:
20260316_1955_giddy-feather-11
20260316_2106_wandering-lake-12
20260317_1614_fresh-capybara-14
20260317_1619_hardy-music-15
20260317_1629_sweet-spaceship-16
20260317_1717_decent-darkness-17

The following models were deleted from the cluster because they were trained on obsolete data splits:
20260316_2119_dauntless-bee-13

The following models were deleted from the cluster because they only served as checkpoints 
for imdb_qwen_mimic and are no longer needed:
checkpoint-2
checkpoint-500
checkpoint-626
20260219_1137_quiet-grass-3

The following model was deleted from the cluster because it crashed during training 
(Timeout because Qwen 3.5 on long sequences is very slow):
20260316_1352_denim-valley-9