# -*- coding: utf-8 -*-
"""
Defines the main dataset class for the crowd flow diffusion model training.

This module aggregates all necessary data sources, including traffic flow,
knowledge graphs, regional attributes, and pre-trained embeddings, and prepares
them for the training and evaluation engines.
"""
import numpy as np
import json
import datetime
import os
import logging
from typing import List, Dict, Any

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class FlowDataset:
    """
    Loads, processes, and splits all data for the main training and evaluation phases.

    This class acts as a central data hub. It performs the following key steps:
    1. Loads region attributes and splits regions into training, validation, and testing sets.
    2. Loads the knowledge graph and creates tailored subgraphs for each data split.
    3. Loads and normalizes crowd flow data.
    4. Loads auxiliary data like pre-trained embeddings and computes derived features.
    """
    def __init__(self, data_dir: str, val_split_ratio: float = 0.15):
        """
        Initializes the FlowDataset.

        Args:
            data_dir (str): The directory containing all processed dataset files.
            val_split_ratio (float): The proportion of the original training set
                                     to use for the new validation set.
        """
        self.data_dir = data_dir
        self.val_split_ratio = val_split_ratio
        
        logging.info("Initializing FlowDataset...")
        self._load_region_data()
        self._load_knowledge_graph_data()
        self._load_flow_data()
        self._load_auxiliary_data()

        logging.info("Flow dataset loaded and processed successfully.")
        logging.info(f"  - Total Regions: {self.num_regions}")
        logging.info(f"  - Split | Train: {len(self.training_region_ids)}, Validation: {len(self.validation_region_ids)}, Test: {len(self.testing_region_ids)}")
        logging.info(f"  - KG Entities: {len(self.ent2id)}, Relations: {len(self.rel2id)}, Triples: {len(self.kg_triples)}")

    @staticmethod
    def _is_weekday(date_str: str) -> bool:
        """Checks if a date string in 'YYYYMMDD' format is a weekday."""
        date = datetime.datetime.strptime(date_str, "%Y%m%d")
        return date.weekday() < 5  # Monday=0, Sunday=6

    def _load_region_data(self):
        """
        Loads region attributes and creates training, validation, and testing splits.
        A validation set is created by splitting the original training set.
        """
        logging.info("Loading region attributes and creating data splits...")
        with open(os.path.join(self.data_dir, 'region_attributes.json'), 'r') as f:
            region_attributes = json.load(f)

        sorted_region_names = sorted(region_attributes.keys())
        self.region_to_id = {name: i for i, name in enumerate(sorted_region_names)}
        self.id_to_region = {i: name for name, i in self.region_to_id.items()}
        self.num_regions = len(self.region_to_id)

        # Load original training and testing region names
        with open(os.path.join(self.data_dir, 'training_region_ids.json'), 'r') as f:
            original_training_names = json.load(f)
        with open(os.path.join(self.data_dir, 'testing_region_ids.json'), 'r') as f:
            self.testing_region_names = json.load(f)
        
        # Create validation set from the original training set
        np.random.shuffle(original_training_names)
        val_size = int(len(original_training_names) * self.val_split_ratio)
        self.validation_region_names = original_training_names[:val_size]
        self.training_region_names = original_training_names[val_size:]
        
        # The sampling set for generation is the same as the test set
        self.sampling_region_names = self.testing_region_names

        # Convert region names to integer IDs
        self.training_region_ids = [self.region_to_id[name] for name in self.training_region_names]
        self.validation_region_ids = [self.region_to_id[name] for name in self.validation_region_names]
        self.testing_region_ids = [self.region_to_id[name] for name in self.testing_region_names]
        self.sampling_region_ids = [self.region_to_id[name] for name in self.sampling_region_names]

        self.region_features = np.array([region_attributes[r]['feature'] for r in sorted_region_names], dtype=np.float32)

    def _load_knowledge_graph_data(self):
        """
        Loads the full knowledge graph and creates specific subgraphs for each data split.
        """
        logging.info("Loading knowledge graph and building subgraphs...")
        # Regions form the initial set of entities
        self.ent2id = self.region_to_id.copy()
        
        # Note: This path is hardcoded relative to the project root.
        # For better portability, this could be made configurable.
        kg_path = 'data/raw/kg_build_artifacts/kg.txt'
        logging.warning(f"Knowledge graph is loaded from a hardcoded path: '{kg_path}'")
        if not os.path.exists(kg_path):
            raise FileNotFoundError(f"Knowledge graph file not found at '{kg_path}'.")

        with open(kg_path, 'r') as f:
            all_kg_triples_str = [line.strip().split('\t') for line in f]
        
        # Discover all unique entities and relations to create global mappings
        all_entities = sorted(list(set(h for h, r, t in all_kg_triples_str) | set(t for h, r, t in all_kg_triples_str)))
        all_relations = sorted(list(set(r for h, r, t in all_kg_triples_str)))
        
        for ent in all_entities:
            if ent not in self.ent2id:
                self.ent2id[ent] = len(self.ent2id)
        self.rel2id = {rel: i for i, rel in enumerate(all_relations)}
        self.id2ent = {i: ent for ent, i in self.ent2id.items()}
        self.id2rel = {i: rel for rel, i in self.rel2id.items()}

        self.kg_triples = [[self.ent2id[h], self.rel2id[r], self.ent2id[t]] for h, r, t in all_kg_triples_str]

        # --- Create Subgraphs ---
        # Subgraphs are created to isolate the KG structures relevant to each data split.
        self.training_subgraph_triples = self._create_subgraph_triples(self.training_region_names, all_kg_triples_str)
        self.validation_subgraph_triples = self._create_subgraph_triples(self.validation_region_names, all_kg_triples_str)
        self.sampling_subgraph_triples = self._create_subgraph_triples(self.sampling_region_names, all_kg_triples_str)
    
    def _create_subgraph_triples(self, region_names: List[str], all_triples_str: List[List[str]]) -> List[List[int]]:
        """Helper to create a subgraph for a given set of region names."""
        subgraph_ent2id = {name: i for i, name in enumerate(region_names)}
        subgraph_triples_str = [
            (h, r, t) for h, r, t in all_triples_str 
            if h in subgraph_ent2id and t in subgraph_ent2id
        ]
        return [
            [subgraph_ent2id[h], self.rel2id[r], subgraph_ent2id[t]] 
            for h, r, t in subgraph_triples_str
        ]

    def _load_flow_data(self):
        """Loads and normalizes the crowd flow data, filtering for weekdays."""
        logging.info("Loading and normalizing crowd flow data...")
        with open(os.path.join(self.data_dir, 'alldayflow.json'), 'r') as f:
            flow_by_date = json.load(f)
            
        weekday_flow_data = [v for k, v in flow_by_date.items() if self._is_weekday(k)]
        
        raw_flow_data = np.array(weekday_flow_data, dtype=np.float32)
        self.min_flow = np.min(raw_flow_data)
        self.max_flow = np.max(raw_flow_data)
        
        # Normalize data to the range [-1, 1] for hyperbolic tangent activation stability
        normalized_flow = (2 * raw_flow_data - self.min_flow - self.max_flow) / (self.max_flow - self.min_flow)
        self.flow_data = normalized_flow

    def _load_auxiliary_data(self):
        """
        Loads pre-trained embeddings and prepares features for the guidance model.
        """
        logging.info("Loading auxiliary data (embeddings, guidance features)...")
        
        # Load pre-trained knowledge graph embeddings
        embeddings_path = os.path.join(self.data_dir, 'pretrained_entity_embeddings.npz')
        embeddings_data = np.load(embeddings_path)
        self.pretrained_entity_embeddings = embeddings_data['entity_embeddings']

        # The guidance model (GuidanceMLP) learns to predict a characteristic flow scale
        # for each region based on its static features. This scale is then used as a
        # conditional signal in the main diffusion model.
        mean_flow_per_timeslot = np.mean(self.flow_data, axis=0)
        mean_flow_per_region = np.mean(mean_flow_per_timeslot.reshape(self.num_regions, -1), axis=1, keepdims=True)
        self.mean_region_flow_scale = mean_flow_per_region

        self.flow_scale_prediction_features = self.region_features
        # Assemble feature-target pairs for training the guidance model
        self.flow_scale_prediction_dataset = [
            (self.region_features[i], self.mean_region_flow_scale[i]) for i in range(self.num_regions)
        ]
