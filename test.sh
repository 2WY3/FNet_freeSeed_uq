dataset_shape=256
res_dir='/gemini/output/logs'
dataset_path='datasets/aapm16/test_img'
network='CvG-Diff'
save_dir='/gemini/output/logs'
lowpass_cutoff=0.25

# UQ settings
uq_num_samples=4
uq_noise_sigma=0.003
uq_noise_decay=1.0
uq_noise_mode='freq'
uq_freq_center=0.18
uq_freq_width=0.65
uq_reset_threshold=0.05


# 18-view
CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 18 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/CvG-Diff/CvG-Diff-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_18v_uq_guided' \
--tester_save_image \
--budget_ratio 2 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--uq_enable \
--uq_num_samples $uq_num_samples \
--uq_noise_sigma $uq_noise_sigma \
--uq_noise_decay $uq_noise_decay \
--uq_noise_mode $uq_noise_mode \
--uq_freq_center $uq_freq_center \
--uq_freq_width $uq_freq_width \
--uq_alpha_img 1.0 \
--uq_beta_freq 1.0 \
--uq_gamma_flow 1.0 \
--uq_guided_spdps \
--uq_reset_threshold $uq_reset_threshold \
--uq_save_maps


# 36-view
CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 36 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/CvG-Diff/CvG-Diff-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_36v_uq_guided' \
--tester_save_image \
--budget_ratio 2 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--uq_enable \
--uq_num_samples $uq_num_samples \
--uq_noise_sigma $uq_noise_sigma \
--uq_noise_decay $uq_noise_decay \
--uq_noise_mode $uq_noise_mode \
--uq_freq_center $uq_freq_center \
--uq_freq_width $uq_freq_width \
--uq_alpha_img 1.0 \
--uq_beta_freq 1.0 \
--uq_gamma_flow 1.0 \
--uq_guided_spdps \
--uq_reset_threshold $uq_reset_threshold \
--uq_save_maps


# 72-view
CUDA_VISIBLE_DEVICES="0" python colddiff_main.py \
--num_views 72 \
--dataset_name 'aapm' --dataset_shape $dataset_shape \
--network $network \
--trainer_mode 'test' \
--split 'test' \
--dataset_path $dataset_path \
--net_checkpath $res_dir'/cvgdiff/ckpt/CvG-Diff/CvG-Diff-net-colddiff_best_epoch.pkl' \
--tester_save_path $save_dir \
--tester_save_name $network'/test_72v_uq_guided' \
--tester_save_image \
--budget_ratio 1 --time_back_ssim_threshold 0.97 --refine_budget 4 \
--use_lowpass_fnet \
--lowpass_cutoff $lowpass_cutoff \
--uq_enable \
--uq_num_samples $uq_num_samples \
--uq_noise_sigma $uq_noise_sigma \
--uq_noise_decay $uq_noise_decay \
--uq_noise_mode $uq_noise_mode \
--uq_freq_center $uq_freq_center \
--uq_freq_width $uq_freq_width \
--uq_alpha_img 1.0 \
--uq_beta_freq 1.0 \
--uq_gamma_flow 1.0 \
--uq_guided_spdps \
--uq_reset_threshold $uq_reset_threshold \
--uq_save_maps