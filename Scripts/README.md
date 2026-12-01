**Semester thesis scripts**  
This folder documents the scripts and settings used for my postmortem cardiac CT semester thesis. It keeps the original implementations in a flat structure. Each numbered file contains the actual code for that step. There is no launcher layer or hidden pipeline folder.  
Scripts are grouped into nine families, numbered 01 to 09. Letters identify related versions or tasks within a family, such as 05a, 05b and 05c for diffusion training. They are not 26 separate mandatory steps. Baseline, anatomical-mask and effusion experiments are alternative branches.  
**Families**  
| | |  
|-|-|  
| **Family** | **Content** |   
| 01 | Pericardium measurements and crop size |   
| 02a to 02c | CT preprocessing and segmentation masks |   
| 03 | Autoencoder training |   
| 04a to 04g | Latent export, augmentation and diffusion input preparation |   
| 05a to 05c | Diffusion training variants |   
| 06a to 06d | Sampling checks, reconstruction and experimental inpainting |   
| 07a to 07b | HU histograms and individual scan analysis |   
| 08a to 08b | Healthy reconstruction statistics and autoencoder comparison |   
| 09a to 09c | Pathological case comparison and selected-slice figures |   
   
**Scripts**  
| | |  
|-|-|  
| **Script** | **Purpose** |   
| 01_measure_pericardium_size.py | Measure pericardium coverage and required crop size. |   
| 02a_prepare_heart.py | Resample, crop, mask and normalize the CT scans. |   
| 02b_prepare_heart_structure_masks.py | Generate the seven anatomical heart structure masks. |   
| 02c_prepare_effusion_masks_experimental.py | Generate pericardial effusion masks. Experimental. |   
| 03_train_autoencoder.py | Train the combined-cohort AutoencoderKL with augmentation. |   
| 04a_export_latents.py | Export original CT latents with the frozen autoencoder. |   
| 04b_augment_training_cts.py | Create augmented training CTs. |   
| 04c_encode_augmented_cts.py | Encode the augmented training CTs. |   
| 04d_prepare_baseline_diffusion_inputs.py | Run the baseline input preparation stages, including scripts 04a to 04c. |   
| 04e_prepare_mask_conditioned_inputs.py | Prepare original-cohort latents with seven anatomical masks. |   
| 04f_prepare_expanded_mask_conditioned_inputs.py | Prepare expanded-cohort latents while preserving earlier splits. |   
| 04g_prepare_effusion_inputs_experimental.py | Prepare inputs including the effusion channel. Experimental. |   
| 05a_train_latent_diffusion.py | Train the baseline diffusion model without anatomical masks. |   
| 05b_train_mask_conditioned_diffusion.py | Train the anatomically conditioned diffusion model, including v1 or v2. |   
| 05c_train_effusion_diffusion_experimental.py | Train the effusion-conditioned diffusion model. Experimental. |   
| 06a_check_latents_and_sampling.py | Inspect latent round trips and diffusion sampling. |   
| 06b_reconstruct_patient_ct.py | Reconstruct validation cases with the baseline diffusion model. |   
| 06c_reconstruct_mask_conditioned.py | Reconstruct validation cases with the anatomically conditioned model. |   
| 06d_inpaint_effusion_experimental.py | Run the supplied effusion inpainting experiment. |   
| 07a_plot_combined_hu_histogram.py | Plot the combined prepared CT HU histogram. |   
| 07b_analyze_per_scan_hu.py | Analyse HU measurements and potential outliers for each scan. |   
| 08a_analyze_healthy_results.py | Calculate statistics and figures from completed healthy evaluation results. |   
| 08b_evaluate_autoencoder_reference.py | Evaluate the frozen autoencoder and compare with diffusion results. |   
| 09a_compare_pathological_reconstructions.py | Compare AE, baseline, v1 and v2 on the three pathological cases. |   
| 09b_plot_selected_pathology_overlays.py | Plot matched pathological slices with error overlays. |   
| 09c_plot_selected_pathology_reconstructions.py | Plot matched pathological slices with reconstructed CTs. |   
   
**Shared helper files**  
Five unnumbered Python files remain beside the scripts: mask_conditioning_common.py, mask_effusion_conditioning_common.py, anomaly_inference.py, mask_conditioning.py and model_profiles.py. They contain shared mask handling and inference code used by the numbered scripts. Keep them in this folder. They are not separate processing steps.  
**Using the code**  
Run the scripts directly in the existing environment, as before:  
python -u Scripts/03_train_autoencoder.py --help  
 python -u Scripts/05a_train_latent_diffusion.py --help  
 python -u Scripts/09a_compare_pathological_reconstructions.py --check-inputs  
   
The original project paths, data assumptions and numerical settings are retained. This is a record of the personal research setup, not a new general-purpose package. Edit the paths and settings inside the actual script when needed, or use its existing command-line options. Check each script before running it.  
