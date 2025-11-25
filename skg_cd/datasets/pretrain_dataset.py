# -*- coding: utf-8 -*-
"""
Defines the dataset class for the knowledge graph embedding pre-training phase.

This module loads and pre-processes the knowledge graph, creates entity and
relation mappings, and splits the graph triples into training and testing sets.
"""
import os
import json
import logging
import numpy as np
from typing import List, Dict, Tuple

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class PretrainDataset:
    """
    Loads, processes, and splits knowledge graph data for the pre-training task.

    This class creates mappings from string identifiers to integer IDs for all
    entities and relations and provides training and testing sets of KG triples.
    """
    def __init__(self, data_dir: str, test_split_ratio: float = 0.1):
        """
        Initializes and loads the PretrainDataset.

        Args:
            data_dir (str): The directory containing the dataset files.
            test_split_ratio (float): The proportion of KG triples to use for the test set.
        """
        self.data_dir = data_dir
        self.test_split_ratio = test_split_ratio
        
        logging.info("Initializing PretrainDataset...")
        self.region_to_id = self._load_regions()
        self.ent2id, self.rel2id, all_triples = self._load_knowledge_graph()
        
        self.num_regions = len(self.region_to_id)
        self.num_entities = len(self.ent2id)
        self.num_relations = len(self.rel2id)

        # Split data into training and testing sets
        np.random.shuffle(all_triples)
        test_size = int(len(all_triples) * self.test_split_ratio)
        self.test_data = all_triples[:test_size]
        self.kg_data = all_triples[test_size:]

        logging.info("Pre-training dataset loaded successfully.")
        logging.info(f"  - Entities: {self.num_entities}, Relations: {self.num_relations}")
        logging.info(f"  - KG Triples | Train: {len(self.kg_data)}, Test: {len(self.test_data)}")

    def _load_regions(self) -> Dict[str, int]:
        """
        Loads region attributes and creates a mapping from region name to a sequential integer ID.
        """
        region_attributes_path = os.path.join(self.data_dir, 'region_attributes.json')
        with open(region_attributes_path, 'r', encoding='utf-8') as f:
            region_attributes = json.load(f)

        regions = sorted(region_attributes.keys())
        return {region_id: i for i, region_id in enumerate(regions)}

    def _load_knowledge_graph(self) -> Tuple[Dict[str, int], Dict[str, int], List[List[int]]]:
        """
        Loads all knowledge graph triples from the source file.

        This method reads (head, relation, tail) triples, discovers all unique
        entities and relations, creates comprehensive mappings to integer IDs, and
        converts the string triples to their integer representations.
        """
        ent2id = self.region_to_id.copy()
        
        # Note: This path is hardcoded relative to the project root.
        # For better portability, this could be made configurable.
        kg_path = 'data/raw/kg_build_artifacts/kg.txt'
        logging.warning(f"Knowledge graph is loaded from a hardcoded path: '{kg_path}'")
        if not os.path.exists(kg_path):
            raise FileNotFoundError(f"Knowledge graph file not found at '{kg_path}'. Please check the path.")

        with open(kg_path, 'r', encoding='utf-8') as f:
            kg_triples_str = [line.strip().split('\t') for line in f]
        
        # Discover all unique entities and relations for deterministic mapping
        all_entities = set(h for h, r, t in kg_triples_str) | set(t for h, r, t in kg_triples_str)
        all_relations = set(r for h, r, t in kg_triples_str)
        
        sorted_entities = sorted(list(all_entities))
        sorted_relations = sorted(list(all_relations))

        # Populate entity and relation mappings, extending the initial region entities
        for ent in sorted_entities:
            if ent not in ent2id:
                ent2id[ent] = len(ent2id)
        
        rel2id = {rel: i for i, rel in enumerate(sorted_relations)}
        
        # Convert string triples to integer ID triples
        kg_data = [[ent2id[h], rel2id[r], ent2id[t]] for h, r, t in kg_triples_str]
        
        return ent2id, rel2id, kg_data