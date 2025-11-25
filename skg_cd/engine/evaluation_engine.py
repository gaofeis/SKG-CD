# -*- coding: utf-8 -*-
"""
Post-hoc evaluation script for comparing generated flow data against ground truth.

This script evaluates the quality of generated samples (from .npz files) by
calculating several key metrics:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- SMAPE (Symmetric Mean Absolute Percentage Error)
- MMD (Maximum Mean Discrepancy)

It processes all .npz files in a specified results directory, ranks them by RMSE,
and presents a consolidated report.
"""
import os
import json
import numpy as np
import datetime
import argparse
import logging
import pandas as pd
from sklearn import metrics

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class MaximumMeanDiscrepancy(object):
    """
    Computes the Maximum Mean Discrepancy (MMD) between two sets of samples.
    MMD is a non-parametric distance metric between distributions.
    """
    def _gaussian_kernel(self, source: np.ndarray, target: np.ndarray, kernel_mul: float, kernel_num: int, fix_sigma: float) -> np.ndarray:
        """
        Computes a multi-scale Gaussian kernel matrix.
        """
        n_samples = source.shape[0] + target.shape[0]
        total = np.concatenate([source, target], axis=0)
        
        total0 = np.expand_dims(total, axis=0)
        total1 = np.expand_dims(total, axis=1)
        
        # More efficient L2 distance calculation
        l2_distance_sq = np.sum((total0 - total1) ** 2, axis=2)

        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = np.sum(l2_distance_sq) / (n_samples ** 2 - n_samples)
        
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

        kernel_val = sum(np.exp(-l2_distance_sq / bw) for bw in bandwidth_list)
        return kernel_val

    def __call__(self, source: np.ndarray, target: np.ndarray, kernel_mul: float = 2.0, kernel_num: int = 5, fix_sigma: float = None) -> float:
        """
        Calculates the MMD value.
        
        Args:
            source: Samples from the first distribution. Shape: (n_samples_1, n_features).
            target: Samples from the second distribution. Shape: (n_samples_2, n_features).
        
        Returns:
            The MMD loss value.
        """
        n = source.shape[0]
        m = target.shape[0]

        kernels = self._gaussian_kernel(source, target, kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
        
        XX = np.sum(kernels[:n, :n]) / (n * n)
        YY = np.sum(kernels[n:, n:]) / (m * m)
        XY = np.sum(kernels[:n, n:]) / (n * m)
        
        return XX + YY - 2 * XY


class EvaluationEngine:
    """
    Orchestrates the evaluation of generated flow data samples.
    """
    def __init__(self, dataset_name: str, result_path: str):
        self.dataset_name = dataset_name
        self.base_data_path = f'./data/processed/{dataset_name}/'
        self.result_path = result_path
        
        if not os.path.exists(self.result_path):
            raise FileNotFoundError(f"Result path '{self.result_path}' does not exist. Please check the path.")

        self.ground_truth_flow_daily: np.ndarray = None
        self.ground_truth_flow_mean: np.ndarray = None
        self.min_flow: float = 0
        self.max_flow: float = 0
        self.mmd_calculator = MaximumMeanDiscrepancy()

    def _load_ground_truth(self):
        """Loads and preprocesses the ground truth flow data."""
        logging.info(f"Loading ground truth data for dataset: '{self.dataset_name}'")
        
        with open(os.path.join(self.base_data_path, "alldayflow.json"), 'r') as f:
            alldayflow = json.load(f)

        weekday_flow = [v for k, v in alldayflow.items() if datetime.datetime.strptime(k, "%Y%m%d").weekday() < 5]
        self.ground_truth_flow_daily = np.array(weekday_flow)
        
        self.max_flow = np.max(self.ground_truth_flow_daily)
        self.min_flow = np.min(self.ground_truth_flow_daily)
        
        with open(os.path.join(self.base_data_path, 'testing_region_ids.json'), 'r') as f:
            test_region_ids = json.load(f)
        
        # Assuming the region IDs are indices
        self.ground_truth_flow_mean = np.mean(self.ground_truth_flow_daily[:, test_region_ids, :, :], axis=0)
        self.ground_truth_flow_daily = self.ground_truth_flow_daily[:, test_region_ids, :, :]

    def _rescale_samples(self, samples: np.ndarray) -> np.ndarray:
        """Rescales generated samples from normalized range back to original flow values."""
        return (samples * (self.max_flow - self.min_flow) + self.min_flow + self.max_flow) / 2

    def _calculate_metrics(self, generated_samples: np.ndarray) -> dict:
        """
        Calculates all evaluation metrics for a set of generated samples.
        
        Args:
            generated_samples: A numpy array of generated flow data.
        
        Returns:
            A dictionary containing MAE, RMSE, SMAPE, and MMD.
        """
        rescaled_samples = self._rescale_samples(generated_samples)
        mean_generated_flow = np.mean(rescaled_samples, axis=0)

        if mean_generated_flow.shape != self.ground_truth_flow_mean.shape:
            logging.warning(f"Shape mismatch: Generated flow {mean_generated_flow.shape} vs "
                            f"Ground truth {self.ground_truth_flow_mean.shape}. Skipping.")
            return None

        # Flatten for standard metrics
        flat_pred = mean_generated_flow.flatten()
        flat_real = self.ground_truth_flow_mean.flatten()

        # Calculate metrics
        rmse = np.sqrt(metrics.mean_squared_error(flat_pred, flat_real))
        mae = metrics.mean_absolute_error(flat_pred, flat_real)
        smape = np.mean(np.abs(flat_real - flat_pred) / ((np.abs(flat_real) + np.abs(flat_pred)) / 2 + 1e-8))

        # Calculate MMD per region
        mmd_scores = []
        for i in range(rescaled_samples.shape[1]):
            real_region_flow = self.ground_truth_flow_daily[:, i, :, :].reshape(self.ground_truth_flow_daily.shape[0], -1)
            gen_region_flow = rescaled_samples[:, i, :, :].reshape(rescaled_samples.shape[0], -1)
            mmd_scores.append(self.mmd_calculator(real_region_flow, gen_region_flow))
        
        mmd = np.mean(mmd_scores)

        return {'MAE': mae, 'RMSE': rmse, 'SMAPE': smape, 'MMD': mmd}

    def run(self):
        """
        Main evaluation loop. Finds all .npz sample files, evaluates them,
        and prints a summary report.
        """
        self._load_ground_truth()
        
        try:
            npz_files = sorted([f for f in os.listdir(self.result_path) if f.endswith('.npz')])
            if not npz_files:
                logging.warning(f"No .npz files found in directory '{self.result_path}'.")
                return
            logging.info(f"Found {len(npz_files)} sample files in '{self.result_path}'. Starting evaluation...")
        except FileNotFoundError:
            logging.error(f"Directory not found: '{self.result_path}'")
            return

        all_results = []
        for npz_file in npz_files:
            file_path = os.path.join(self.result_path, npz_file)
            try:
                # Assumes the key in the .npz file is 'samples'
                generated_samples = np.load(file_path)['samples']
                
                logging.info(f"Evaluating file: {npz_file}...")
                metrics = self._calculate_metrics(generated_samples)
                
                if metrics:
                    metrics['file'] = npz_file
                    all_results.append(metrics)
                    logging.info(f"  -> Metrics: " + ", ".join([f"{k}={v:.4f}" for k, v in metrics.items() if k != 'file']))

            except Exception as e:
                logging.error(f"Could not process file {npz_file}. Reason: {e}")

        if not all_results:
            logging.info("No valid results were generated.")
            return

        # --- Generate and print summary report ---
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values(by='RMSE', ascending=True)

        logging.info("\n" + "="*25 + " Evaluation Summary (sorted by RMSE) " + "="*25)
        
        # Define format for clean printing
        pd.set_option('display.float_format', '{:.4f}'.format)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 1000)

        print("\n" + results_df.to_string(index=False))

        logging.info("-" * (54 + len(" Evaluation Summary ")))
        
        best_model_metrics = results_df.iloc[0]
        logging.info("--- Best Model ---")
        logging.info(f"File: {best_model_metrics['file']}")
        logging.info(f"Metrics -> MAE: {best_model_metrics['MAE']:.4f}, RMSE: {best_model_metrics['RMSE']:.4f}, "
                     f"SMAPE: {best_model_metrics['SMAPE']:.4f}, MMD: {best_model_metrics['MMD']:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate generated crowd flow data.")
    parser.add_argument('--dataset', type=str, required=True, help="Name of the dataset (e.g., 'beijing', 'nyc').")
    parser.add_argument('--result_path', type=str, required=True, help="Path to the directory containing the .npz sample files.")
    
    args = parser.parse_args()
    
    try:
        engine = EvaluationEngine(dataset_name=args.dataset, result_path=args.result_path)
        engine.run()
    except FileNotFoundError as e:
        logging.error(e)
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")