#!/usr/bin/env python3
"""
Concept Field Network (CFN) - single-file reference implementation.

This file implements a symbolic, graph-centered AI architecture. It is not a
transformer, neural network, embedding model, attention model, diffusion model,
vector database, retrieval system, or LLM wrapper. CFN reasons over concepts and
relationships, then constructs language from semantic meaning.

The implementation intentionally uses only the Python standard library so it can
run immediately in constrained environments and remain extractable into a
modular package later.
"""

# ====================================================
# CONFIG
# ====================================================

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime as _dt
import gzip
import hashlib
import json
import math
import mmap
import os
import pickle
import random
import re
import statistics
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

CFML_MAGIC = b"CFML"
CFML_VERSION = 1
DEFAULT_RELATIONSHIP = "RELATED_TO"
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "but", "by", "for",
    "from", "has", "have", "i", "if", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "then", "there", "these", "this", "to", "was", "were",
    "what", "when", "where", "who", "why", "with", "you", "your", "does", "do",
    "did", "can", "could", "should", "would", "will", "shall", "about", "tell",
    "explain", "describe", "define", "me", "please",
}
RELATION_WORDS = {
    "is": "IS_A",
    "are": "IS_A",
    "was": "WAS_A",
    "were": "WERE_A",
    "has": "HAS_PROPERTY",
    "have": "HAS_PROPERTY",
    "causes": "CAUSES",
    "cause": "CAUSES",
    "creates": "CREATES",
    "created": "CREATED",
    "contains": "CONTAINS",
    "include": "INCLUDES",
    "includes": "INCLUDES",
    "part": "PART_OF",
    "before": "BEFORE",
    "after": "AFTER",
    "greater": "GREATER_THAN",
    "less": "LESS_THAN",
    "larger": "GREATER_THAN",
    "smaller": "LESS_THAN",
    "uses": "USES",
    "use": "USES",
    "needs": "NEEDS",
    "requires": "REQUIRES",
}


# ====================================================
# DATA STRUCTURES
# ====================================================

def now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_\- ]+", " ", text.strip())
    text = re.sub(r"\s+", "_", text)
    return text.upper() if text else "UNKNOWN"


def stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


@dataclasses.dataclass
class ConceptNode:
    """A symbolic concept stored in the graph."""

    id: str
    name: str
    type: str = "concept"
    properties: Dict[str, Any] = dataclasses.field(default_factory=dict)
    confidence: float = 1.0
    activation: float = 0.0
    created_at: str = dataclasses.field(default_factory=now_iso)
    updated_at: str = dataclasses.field(default_factory=now_iso)
    evidence_count: int = 1
    provenance: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    def touch(self, confidence_delta: float = 0.02, evidence: Optional[Dict[str, Any]] = None) -> None:
        self.updated_at = now_iso()
        self.evidence_count += 1
        self.confidence = max(0.0, min(1.0, self.confidence + confidence_delta))
        if evidence:
            self.provenance.append(evidence)


@dataclasses.dataclass
class RelationshipEdge:
    """A weighted relationship between two concepts."""

    source: str
    destination: str
    relationship: str = DEFAULT_RELATIONSHIP
    strength: float = 1.0
    confidence: float = 1.0
    evidence_count: int = 1
    created_at: str = dataclasses.field(default_factory=now_iso)
    updated_at: str = dataclasses.field(default_factory=now_iso)
    provenance: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.source, self.destination, self.relationship)

    def reinforce(self, amount: float = 0.1, evidence: Optional[Dict[str, Any]] = None) -> None:
        self.updated_at = now_iso()
        self.evidence_count += 1
        self.strength = max(0.0, min(10.0, self.strength + amount))
        self.confidence = max(0.0, min(1.0, self.confidence + amount / 20.0))
        if evidence:
            self.provenance.append(evidence)


@dataclasses.dataclass
class Rule:
    """Reusable symbolic reasoning object discovered from graph structure."""

    id: str
    category: str
    premise: Tuple[str, ...]
    conclusion: Tuple[str, ...]
    confidence: float = 0.8
    evidence_count: int = 1
    created_at: str = dataclasses.field(default_factory=now_iso)
    updated_at: str = dataclasses.field(default_factory=now_iso)


@dataclasses.dataclass
class ReasoningStep:
    description: str
    concepts: List[str]
    evidence: List[str]
    confidence: float


@dataclasses.dataclass
class ReasoningResult:
    prompt: str
    answer: str
    concepts: List[str]
    field: Dict[str, float]
    reasoning_chain: List[ReasoningStep]
    semantic_plan: Dict[str, Any]
    confidence: float


@dataclasses.dataclass
class SceneObject:
    id: str
    label: str
    attributes: Dict[str, Any]
    bbox: Tuple[int, int, int, int]


# ====================================================
# CONCEPT GRAPH ENGINE
# ====================================================

class ConceptGraph:
    """Primary intelligence structure for concepts and relationships."""

    def __init__(self) -> None:
        self.nodes: Dict[str, ConceptNode] = {}
        self.name_to_id: Dict[str, str] = {}
        self.edges: Dict[Tuple[str, str, str], RelationshipEdge] = {}
        self.out_edges: DefaultDict[str, Set[Tuple[str, str, str]]] = collections.defaultdict(set)
        self.in_edges: DefaultDict[str, Set[Tuple[str, str, str]]] = collections.defaultdict(set)
        self.rules: Dict[str, Rule] = {}
        self.patterns: Dict[str, Any] = {}
        self.memories: List[Dict[str, Any]] = []
        self.language_structures: Dict[str, str] = {
            "CAUSES": "because",
            "CONTRASTS": "however",
            "EXPLAINS": "this occurs because",
            "IS_A": "is a kind of",
            "HAS_PROPERTY": "has",
            "PART_OF": "is part of",
            "RELATED_TO": "is related to",
        }

    def add_concept(
        self,
        name: str,
        type: str = "concept",
        properties: Optional[Dict[str, Any]] = None,
        confidence: float = 1.0,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> ConceptNode:
        cname = canonical_name(name)
        if cname in self.name_to_id:
            node = self.nodes[self.name_to_id[cname]]
            node.touch(evidence=evidence)
            node.properties.update(properties or {})
            node.confidence = max(node.confidence, confidence)
            return node
        node_id = stable_id("C", cname)
        node = ConceptNode(
            id=node_id,
            name=cname,
            type=type,
            properties=properties or {},
            confidence=max(0.0, min(1.0, confidence)),
            provenance=[evidence] if evidence else [],
        )
        self.nodes[node_id] = node
        self.name_to_id[cname] = node_id
        return node

    def get_concept(self, name_or_id: str) -> Optional[ConceptNode]:
        if name_or_id in self.nodes:
            return self.nodes[name_or_id]
        return self.nodes.get(self.name_to_id.get(canonical_name(name_or_id), ""))

    def delete_concept(self, name_or_id: str) -> bool:
        node = self.get_concept(name_or_id)
        if not node:
            return False
        for key in list(self.out_edges.get(node.id, set())) + list(self.in_edges.get(node.id, set())):
            self.delete_relationship(*key)
        self.name_to_id.pop(node.name, None)
        self.nodes.pop(node.id, None)
        return True

    def update_concept(self, name_or_id: str, **updates: Any) -> ConceptNode:
        node = self.get_concept(name_or_id)
        if not node:
            raise KeyError(f"Unknown concept: {name_or_id}")
        for key, value in updates.items():
            if key == "properties" and isinstance(value, dict):
                node.properties.update(value)
            elif hasattr(node, key):
                setattr(node, key, value)
        node.updated_at = now_iso()
        return node

    def add_relationship(
        self,
        source: str,
        destination: str,
        relationship: str = DEFAULT_RELATIONSHIP,
        strength: float = 1.0,
        confidence: float = 1.0,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> RelationshipEdge:
        src = self.add_concept(source, evidence=evidence)
        dst = self.add_concept(destination, evidence=evidence)
        rel = canonical_name(relationship)
        key = (src.id, dst.id, rel)
        if key in self.edges:
            edge = self.edges[key]
            edge.reinforce(amount=max(0.02, strength * 0.1), evidence=evidence)
            return edge
        edge = RelationshipEdge(
            source=src.id,
            destination=dst.id,
            relationship=rel,
            strength=max(0.0, float(strength)),
            confidence=max(0.0, min(1.0, float(confidence))),
            provenance=[evidence] if evidence else [],
        )
        self.edges[key] = edge
        self.out_edges[src.id].add(key)
        self.in_edges[dst.id].add(key)
        return edge

    def delete_relationship(self, source: str, destination: str, relationship: str = DEFAULT_RELATIONSHIP) -> bool:
        src = self.get_concept(source)
        dst = self.get_concept(destination)
        if not src or not dst:
            return False
        key = (src.id, dst.id, canonical_name(relationship))
        edge = self.edges.pop(key, None)
        if not edge:
            return False
        self.out_edges[src.id].discard(key)
        self.in_edges[dst.id].discard(key)
        return True

    def neighbors(self, node_id: str, include_incoming: bool = True) -> Iterator[RelationshipEdge]:
        for key in self.out_edges.get(node_id, set()):
            edge = self.edges.get(key)
            if edge:
                yield edge
        if include_incoming:
            for key in self.in_edges.get(node_id, set()):
                edge = self.edges.get(key)
                if edge:
                    yield edge

    def weighted_traversal(self, starts: Sequence[str], depth: int = 2, min_score: float = 0.01) -> Dict[str, float]:
        frontier: Dict[str, float] = {}
        for start in starts:
            node = self.get_concept(start)
            if node:
                frontier[node.id] = max(frontier.get(node.id, 0.0), 1.0)
        scores = dict(frontier)
        for hop in range(depth):
            new_frontier: Dict[str, float] = {}
            for node_id, score in frontier.items():
                for edge in self.neighbors(node_id):
                    other = edge.destination if edge.source == node_id else edge.source
                    propagated = score * (edge.strength / (edge.strength + 1.0)) * edge.confidence * (0.72 ** (hop + 1))
                    if propagated >= min_score:
                        new_frontier[other] = max(new_frontier.get(other, 0.0), propagated)
            for node_id, score in new_frontier.items():
                scores[node_id] = max(scores.get(node_id, 0.0), score)
            frontier = new_frontier
            if not frontier:
                break
        return scores

    def find_paths(self, source: str, target: str, max_depth: int = 4, limit: int = 25) -> List[List[RelationshipEdge]]:
        src = self.get_concept(source)
        dst = self.get_concept(target)
        if not src or not dst:
            return []
        paths: List[List[RelationshipEdge]] = []
        queue: collections.deque[Tuple[str, List[RelationshipEdge], Set[str]]] = collections.deque()
        queue.append((src.id, [], {src.id}))
        while queue and len(paths) < limit:
            current, path, seen = queue.popleft()
            if len(path) >= max_depth:
                continue
            for edge in self.neighbors(current):
                nxt = edge.destination if edge.source == current else edge.source
                if nxt in seen:
                    continue
                new_path = path + [edge]
                if nxt == dst.id:
                    paths.append(new_path)
                else:
                    queue.append((nxt, new_path, seen | {nxt}))
        return paths

    def discover_abstractions(self, min_members: int = 3) -> List[ConceptNode]:
        """Create abstraction concepts for repeated outgoing hierarchical destinations."""
        groups: DefaultDict[str, Set[str]] = collections.defaultdict(set)
        for edge in self.edges.values():
            if edge.relationship in {"IS_A", "TYPE_OF", "INSTANCE_OF"}:
                groups[edge.destination].add(edge.source)
        created: List[ConceptNode] = []
        for parent_id, children in groups.items():
            if len(children) >= min_members:
                parent = self.nodes[parent_id]
                abstraction = self.add_concept(
                    f"ABSTRACTION_{parent.name}",
                    type="abstraction",
                    properties={"members": sorted(children), "basis": parent.name},
                    confidence=min(1.0, 0.5 + len(children) / 10.0),
                    evidence={"source": "abstraction_discovery", "children": len(children)},
                )
                self.add_relationship(abstraction.name, parent.name, "ABSTRACTS", strength=len(children), confidence=0.8)
                created.append(abstraction)
        return created

    def detect_contradictions(self) -> List[Tuple[RelationshipEdge, RelationshipEdge, str]]:
        contradictions: List[Tuple[RelationshipEdge, RelationshipEdge, str]] = []
        opposites = {
            "IS_A": "IS_NOT_A",
            "HAS_PROPERTY": "LACKS_PROPERTY",
            "CAUSES": "PREVENTS",
            "GREATER_THAN": "LESS_THAN",
            "BEFORE": "AFTER",
        }
        for edge in self.edges.values():
            opposite = opposites.get(edge.relationship)
            if opposite:
                other = self.edges.get((edge.source, edge.destination, opposite))
                if other:
                    contradictions.append((edge, other, f"{edge.relationship} conflicts with {opposite}"))
        return contradictions

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": {k: dataclasses.asdict(v) for k, v in self.nodes.items()},
            "edges": {"|".join(k): dataclasses.asdict(v) for k, v in self.edges.items()},
            "rules": {k: dataclasses.asdict(v) for k, v in self.rules.items()},
            "patterns": self.patterns,
            "memories": self.memories,
            "language_structures": self.language_structures,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConceptGraph":
        graph = cls()
        graph.nodes = {k: ConceptNode(**v) for k, v in data.get("nodes", {}).items()}
        graph.name_to_id = {node.name: node.id for node in graph.nodes.values()}
        graph.edges = {}
        graph.out_edges = collections.defaultdict(set)
        graph.in_edges = collections.defaultdict(set)
        for k, v in data.get("edges", {}).items():
            edge = RelationshipEdge(**v)
            key = edge.key
            graph.edges[key] = edge
            graph.out_edges[edge.source].add(key)
            graph.in_edges[edge.destination].add(key)
        graph.rules = {k: Rule(**v) for k, v in data.get("rules", {}).items()}
        graph.patterns = data.get("patterns", {})
        graph.memories = data.get("memories", [])
        graph.language_structures = data.get("language_structures", graph.language_structures)
        return graph


# ====================================================
# CONCEPT FIELD ENGINE
# ====================================================

class ConceptField:
    """Transient reasoning space rebuilt for every query."""

    def __init__(
        self,
        graph: ConceptGraph,
        decay: float = 0.72,
        inhibition: float = 0.08,
        reinforcement: float = 0.12,
        cycles: int = 3,
    ) -> None:
        self.graph = graph
        self.decay = decay
        self.inhibition = inhibition
        self.reinforcement = reinforcement
        self.cycles = cycles
        self.activation: Dict[str, float] = {}
        self.history: List[Dict[str, float]] = []

    def seed(self, concepts: Iterable[str]) -> None:
        for concept in concepts:
            node = self.graph.get_concept(concept)
            if node:
                self.activation[node.id] = max(self.activation.get(node.id, 0.0), node.confidence)

    def propagate(self) -> Dict[str, float]:
        for _ in range(self.cycles):
            next_activation: Dict[str, float] = {node_id: score * self.decay for node_id, score in self.activation.items()}
            for node_id, score in self.activation.items():
                for edge in self.graph.neighbors(node_id):
                    target = edge.destination if edge.source == node_id else edge.source
                    target_node = self.graph.nodes[target]
                    transfer = score * edge.confidence * min(1.0, edge.strength / 5.0) * target_node.confidence
                    next_activation[target] = next_activation.get(target, 0.0) + transfer
            if next_activation:
                mean_score = sum(next_activation.values()) / len(next_activation)
                for node_id in list(next_activation):
                    if next_activation[node_id] < mean_score * self.inhibition:
                        next_activation[node_id] *= 0.5
                    if node_id in self.activation:
                        next_activation[node_id] += self.reinforcement * self.activation[node_id]
                max_score = max(next_activation.values()) or 1.0
                next_activation = {k: min(1.0, v / max_score) for k, v in next_activation.items() if v > 0.001}
            self.activation = next_activation
            self.history.append(dict(self.activation))
        return dict(self.activation)

    def top(self, n: int = 10) -> List[Tuple[ConceptNode, float]]:
        ranked = sorted(self.activation.items(), key=lambda kv: kv[1], reverse=True)[:n]
        return [(self.graph.nodes[node_id], score) for node_id, score in ranked]


# ====================================================
# SYMBOLIC LEARNING ENGINE
# ====================================================

class SymbolicLearner:
    """Learns by creating concepts, strengthening relationships, and discovering abstractions."""

    sentence_splitter = re.compile(r"(?<=[.!?])\s+")
    token_re = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*|\d+(?:\.\d+)?")

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph

    def extract_concepts(self, text: str) -> List[str]:
        tokens = [t for t in self.token_re.findall(text)]
        concepts = []
        for token in tokens:
            low = token.lower()
            if low not in STOPWORDS and len(token) > 1:
                concepts.append(canonical_name(token))
        # simple compound terms: adjacent meaningful tokens become phrase concepts
        compounds = []
        for a, b in zip(concepts, concepts[1:]):
            if not a.isdigit() and not b.isdigit():
                compounds.append(f"{a}_{b}")
        return list(dict.fromkeys(concepts + compounds))

    def parse_relationships(self, sentence: str) -> List[Tuple[str, str, str]]:
        words = self.token_re.findall(sentence)
        triples: List[Tuple[str, str, str]] = []
        lowered = [w.lower() for w in words]
        for i, word in enumerate(lowered):
            if word in RELATION_WORDS and i > 0 and i < len(words) - 1:
                left = self._nearest_concept(words[:i], reverse=True)
                right = self._nearest_concept(words[i + 1 :])
                if left and right:
                    triples.append((left, RELATION_WORDS[word], right))
        concepts = self.extract_concepts(sentence)
        for a, b in zip(concepts, concepts[1:]):
            triples.append((a, DEFAULT_RELATIONSHIP, b))
        return triples

    def _nearest_concept(self, words: Sequence[str], reverse: bool = False) -> Optional[str]:
        iterable = reversed(words) if reverse else iter(words)
        for word in iterable:
            if word.lower() not in STOPWORDS:
                return canonical_name(word)
        return None

    def learn_text(self, text: str, source: str = "text") -> Dict[str, int]:
        created_before = len(self.graph.nodes)
        edges_before = len(self.graph.edges)
        sentences = [s.strip() for s in self.sentence_splitter.split(text.replace("\n", " ")) if s.strip()]
        if not sentences and text.strip():
            sentences = [text.strip()]
        for sentence in sentences:
            evidence = {"source": source, "text": sentence, "time": now_iso()}
            for concept in self.extract_concepts(sentence):
                self.graph.add_concept(concept, evidence=evidence)
            for src, rel, dst in self.parse_relationships(sentence):
                self.graph.add_relationship(src, dst, rel, strength=1.0, confidence=0.75, evidence=evidence)
        abstractions = self.graph.discover_abstractions()
        return {
            "concepts_created": len(self.graph.nodes) - created_before,
            "relationships_created": len(self.graph.edges) - edges_before,
            "abstractions_created": len(abstractions),
            "sentences": len(sentences),
        }


# ====================================================
# RULE DISCOVERY ENGINE
# ====================================================

class RuleDiscoveryEngine:
    """Discovers reusable reasoning rules from symbolic graph topology."""

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph

    def discover(self) -> List[Rule]:
        discovered: List[Rule] = []
        discovered.extend(self._discover_transitive("GREATER_THAN", "comparative"))
        discovered.extend(self._discover_transitive("LESS_THAN", "comparative"))
        discovered.extend(self._discover_transitive("BEFORE", "temporal"))
        discovered.extend(self._discover_transitive("AFTER", "temporal"))
        discovered.extend(self._discover_transitive("IS_A", "hierarchical"))
        discovered.extend(self._discover_causal_chains())
        for rule in discovered:
            existing = self.graph.rules.get(rule.id)
            if existing:
                existing.evidence_count += 1
                existing.confidence = min(1.0, existing.confidence + 0.02)
                existing.updated_at = now_iso()
            else:
                self.graph.rules[rule.id] = rule
        return discovered

    def _discover_transitive(self, relation: str, category: str) -> List[Rule]:
        rules: List[Rule] = []
        relation = canonical_name(relation)
        edges = [e for e in self.graph.edges.values() if e.relationship == relation]
        by_source: DefaultDict[str, List[RelationshipEdge]] = collections.defaultdict(list)
        for edge in edges:
            by_source[edge.source].append(edge)
        for a_b in edges:
            for b_c in by_source.get(a_b.destination, []):
                a, b, c = a_b.source, a_b.destination, b_c.destination
                if a == c:
                    continue
                premise = (a, relation, b, b, relation, c)
                conclusion = (a, relation, c)
                rid = stable_id("R", "|".join(premise + conclusion))
                confidence = min(a_b.confidence, b_c.confidence) * 0.9
                rules.append(Rule(rid, category, premise, conclusion, confidence))
        return rules

    def _discover_causal_chains(self) -> List[Rule]:
        return self._discover_transitive("CAUSES", "causal")


# ====================================================
# MEMORY ENGINE
# ====================================================

class MemoryEngine:
    """Maintains permanent knowledge, provenance, forgetting, and confidence decay."""

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph

    def remember(self, content: str, kind: str = "observation", provenance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        memory = {
            "id": stable_id("M", content + now_iso() + str(random.random())),
            "kind": kind,
            "content": content,
            "created_at": now_iso(),
            "provenance": provenance or {},
        }
        self.graph.memories.append(memory)
        SymbolicLearner(self.graph).learn_text(content, source=f"memory:{kind}")
        return memory

    def merge_duplicates(self) -> int:
        seen: Dict[str, str] = {}
        merged = 0
        for node in list(self.graph.nodes.values()):
            key = canonical_name(node.name)
            if key in seen and seen[key] != node.id:
                target_id = seen[key]
                self._merge_nodes(target_id, node.id)
                merged += 1
            else:
                seen[key] = node.id
        return merged

    def _merge_nodes(self, keep_id: str, drop_id: str) -> None:
        keep = self.graph.nodes[keep_id]
        drop = self.graph.nodes[drop_id]
        keep.evidence_count += drop.evidence_count
        keep.confidence = max(keep.confidence, drop.confidence)
        keep.provenance.extend(drop.provenance)
        for key in list(self.graph.out_edges.get(drop_id, set())):
            edge = self.graph.edges[key]
            self.graph.add_relationship(keep.name, self.graph.nodes[edge.destination].name, edge.relationship, edge.strength, edge.confidence)
            self.graph.delete_relationship(drop.name, self.graph.nodes[edge.destination].name, edge.relationship)
        for key in list(self.graph.in_edges.get(drop_id, set())):
            edge = self.graph.edges[key]
            self.graph.add_relationship(self.graph.nodes[edge.source].name, keep.name, edge.relationship, edge.strength, edge.confidence)
            self.graph.delete_relationship(self.graph.nodes[edge.source].name, drop.name, edge.relationship)
        self.graph.delete_concept(drop_id)

    def decay_confidence(self, factor: float = 0.995) -> None:
        for node in self.graph.nodes.values():
            node.confidence = max(0.01, node.confidence * factor)
        for edge in self.graph.edges.values():
            edge.confidence = max(0.01, edge.confidence * factor)

    def forget(self, concept: str, soft: bool = True) -> bool:
        node = self.graph.get_concept(concept)
        if not node:
            return False
        if soft:
            node.confidence *= 0.5
            node.properties["forgotten_at"] = now_iso()
            return True
        return self.graph.delete_concept(node.id)

    def resolve_conflicts(self) -> List[str]:
        notes = []
        for a, b, reason in self.graph.detect_contradictions():
            if a.confidence >= b.confidence:
                b.confidence *= 0.75
                notes.append(f"Reduced confidence of {b.relationship} because {reason}.")
            else:
                a.confidence *= 0.75
                notes.append(f"Reduced confidence of {a.relationship} because {reason}.")
        return notes


# ====================================================
# REASONING ENGINE
# ====================================================

class ReasoningEngine:
    """Operates on concept fields to perform graph-based reasoning."""

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph
        self.learner = SymbolicLearner(graph)
        self.rules = RuleDiscoveryEngine(graph)

    def reason(self, prompt: str, cycles: int = 3, expose_internal: bool = True) -> ReasoningResult:
        extracted = self.learner.extract_concepts(prompt)
        # If the prompt contains new terms, create low-confidence ephemeral graph anchors.
        for concept in extracted:
            self.graph.add_concept(concept, confidence=0.35, evidence={"source": "query", "text": prompt})
        field = ConceptField(self.graph, cycles=cycles)
        field.seed(extracted)
        activation = field.propagate()
        top_nodes = field.top(12)
        discovered_rules = self.rules.discover()
        steps = self._build_reasoning_chain(prompt, extracted, top_nodes, discovered_rules)
        semantic_plan = self._semantic_plan(prompt, extracted, top_nodes, steps)
        answer = LanguageEngine(self.graph).construct(semantic_plan)
        confidence = statistics.mean([s.confidence for s in steps]) if steps else 0.35
        return ReasoningResult(
            prompt=prompt,
            answer=answer,
            concepts=[node.name for node, _ in top_nodes],
            field={self.graph.nodes[node_id].name: score for node_id, score in activation.items()},
            reasoning_chain=steps if expose_internal else [],
            semantic_plan=semantic_plan,
            confidence=max(0.0, min(1.0, confidence)),
        )

    def _build_reasoning_chain(
        self,
        prompt: str,
        extracted: List[str],
        top_nodes: List[Tuple[ConceptNode, float]],
        rules: List[Rule],
    ) -> List[ReasoningStep]:
        steps: List[ReasoningStep] = []
        if extracted:
            steps.append(ReasoningStep(
                description="Extracted explicit concepts from the prompt.",
                concepts=extracted,
                evidence=[prompt],
                confidence=0.8,
            ))
        if top_nodes:
            names = [n.name for n, _ in top_nodes]
            evidence = [f"{n.name}:{score:.2f}" for n, score in top_nodes]
            steps.append(ReasoningStep(
                description="Activated a transient concept field and ranked nearby concepts.",
                concepts=names,
                evidence=evidence,
                confidence=statistics.mean([score for _, score in top_nodes]),
            ))
        edges = self._rank_edges([n.id for n, _ in top_nodes], limit=8)
        if edges:
            evidence = [self._edge_text(e) for e in edges]
            steps.append(ReasoningStep(
                description="Selected high-confidence relationship evidence from the graph.",
                concepts=list({self.graph.nodes[e.source].name for e in edges} | {self.graph.nodes[e.destination].name for e in edges}),
                evidence=evidence,
                confidence=statistics.mean([e.confidence for e in edges]),
            ))
        if rules:
            sample = rules[:5]
            steps.append(ReasoningStep(
                description="Applied reusable symbolic rules discovered from graph topology.",
                concepts=[],
                evidence=[f"{r.category}:{r.id}" for r in sample],
                confidence=statistics.mean([r.confidence for r in sample]),
            ))
        contradictions = self.graph.detect_contradictions()
        if contradictions:
            steps.append(ReasoningStep(
                description="Checked contradiction candidates and marked conflicts for memory resolution.",
                concepts=[],
                evidence=[reason for _, _, reason in contradictions[:5]],
                confidence=0.6,
            ))
        return steps

    def _rank_edges(self, node_ids: List[str], limit: int = 8) -> List[RelationshipEdge]:
        candidates: Dict[Tuple[str, str, str], RelationshipEdge] = {}
        for node_id in node_ids:
            for edge in self.graph.neighbors(node_id):
                candidates[edge.key] = edge
        return sorted(candidates.values(), key=lambda e: (e.confidence * e.strength, e.evidence_count), reverse=True)[:limit]

    def _semantic_plan(
        self,
        prompt: str,
        extracted: List[str],
        top_nodes: List[Tuple[ConceptNode, float]],
        steps: List[ReasoningStep],
    ) -> Dict[str, Any]:
        edge_facts = [self._edge_text(e) for e in self._rank_edges([n.id for n, _ in top_nodes], limit=10)]
        intent = "explanation"
        low = prompt.lower()
        if any(w in low for w in ["how", "steps", "instruct", "solve"]):
            intent = "instruction"
        elif any(w in low for w in ["story", "tell a story", "narrative"]):
            intent = "story"
        elif any(w in low for w in ["summary", "summarize"]):
            intent = "summary"
        elif any(w in low for w in ["code", "python", "program", "implement"]):
            intent = "coding"
        elif any(w in low for w in ["math", "calculate", "equation", "proof", "equals"]):
            intent = "math"
        elif any(w in low for w in ["why", "reason", "logic", "because"]):
            intent = "reasoning"
        elif any(w in low for w in ["data", "trend", "analyze", "correlation"]):
            intent = "data"
            
        return {
            "intent": intent,
            "focus": extracted[:3],
            "activated": [(n.name, score) for n, score in top_nodes],
            "facts": edge_facts,
            "steps": [dataclasses.asdict(s) for s in steps],
        }


    def _edge_text(self, edge: RelationshipEdge) -> str:
        return f"{self.graph.nodes[edge.source].name} {edge.relationship} {self.graph.nodes[edge.destination].name}"


# ====================================================
# LANGUAGE ENGINE
# ====================================================

class LanguageEngine:
    """Builds language from concepts and semantic plans, without token prediction."""

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph
        # Initialize Fluidity Engine components
        self.fluidity = None
        self.generators = {}
        self.polisher = None
        try:
            from src.language.fluidity_engine import FluidityEngine
            from src.language.rhetorical_generators import (
                CreativeWritingGenerator, MathGenerator, ReasoningGenerator,
                DataAnalysisGenerator, CodingGenerator
            )
            from src.language.neural_polisher import TinyPolisher
            self.fluidity = FluidityEngine()
            self.polisher = TinyPolisher()
            self.generators = {
                "explanation": CreativeWritingGenerator(self.fluidity),
                "story": CreativeWritingGenerator(self.fluidity),
                "instruction": ReasoningGenerator(self.fluidity),
                "math": MathGenerator(self.fluidity),
                "reasoning": ReasoningGenerator(self.fluidity),
                "data": DataAnalysisGenerator(self.fluidity),
                "coding": CodingGenerator(self.fluidity)
            }
        except ImportError:
            pass

    def construct(self, semantic_plan: Dict[str, Any]) -> str:
        intent = semantic_plan.get("intent", "explanation")
        focus = semantic_plan.get("focus", [])
        activated = semantic_plan.get("activated", [])
        facts = semantic_plan.get("facts", [])
        
        # Parse facts into (a, rel, b) tuples
        parsed_facts = []
        for f in facts:
            parts = f.split()
            if len(parts) >= 3:
                parsed_facts.append((parts[0], parts[1], " ".join(parts[2:])))

        # Use domain-specific generator if available
        generator = self.generators.get(intent)
        if generator:
            raw_text = generator.generate(focus, parsed_facts)
            # Apply linguistic polishing if enabled
            if self.polisher:
                return self.polisher.polish(raw_text)
            return raw_text

        # Fallback to legacy methods if generators are not loaded
        if intent == "instruction":
            return self._instruction(focus, facts)
        if intent == "story":
            return self._story(focus, activated, facts)
        if intent == "summary":
            return self._summary(focus, facts)
        if intent == "coding":
            return self._coding(focus, facts)
        return self._explanation(focus, activated, facts)



    def _human(self, name: str) -> str:
        return name.replace("_", " ").lower()

    def _render_fact(self, fact: str) -> str:
        parts = fact.split()
        if len(parts) >= 3:
            src = self._human(parts[0])
            rel = parts[1]
            dst = self._human(" ".join(parts[2:]))
            phrase = self.graph.language_structures.get(rel, rel.replace("_", " ").lower())
            return f"{src} {phrase} {dst}"
        return self._human(fact)

    def _explanation(self, focus: List[str], activated: List[Tuple[str, float]], facts: List[str]) -> str:
        subject = self._human(focus[0]) if focus else "the requested idea"
        lines = [f"{subject.capitalize()} can be understood as a concept within a network of related meanings."]
        if facts:
            rendered = [self._render_fact(f) for f in facts[:5]]
            lines.append("Key relationships are: " + "; ".join(rendered) + ".")
        if activated:
            names = ", ".join(self._human(n) for n, _ in activated[:6])
            lines.append(f"The active concept field also includes {names}, which provides contextual support for the answer.")
        lines.append("This response was constructed from concept relationships and a semantic plan rather than next-token prediction.")
        return " ".join(lines)

    def _instruction(self, focus: List[str], facts: List[str]) -> str:
        subject = self._human(focus[0]) if focus else "the task"
        steps = [f"Start by identifying the main concepts involved in {subject}."]
        steps.extend(f"Use the relationship that {self._render_fact(f)}." for f in facts[:4])
        steps.append("Resolve contradictions by preferring higher-confidence, better-evidenced relationships.")
        return " ".join(f"Step {i + 1}: {s}" for i, s in enumerate(steps))

    def _story(self, focus: List[str], activated: List[Tuple[str, float]], facts: List[str]) -> str:
        subject = self._human(focus[0]) if focus else "a concept"
        context = ", ".join(self._human(n) for n, _ in activated[:4]) or "a field of related ideas"
        return f"In a field of meaning, {subject} encountered {context}. Each relationship changed the path of reasoning, and the strongest evidence guided the field toward a coherent conclusion."

    def _summary(self, focus: List[str], facts: List[str]) -> str:
        subject = ", ".join(self._human(x) for x in focus) if focus else "the prompt"
        if facts:
            return f"Summary of {subject}: " + "; ".join(self._render_fact(f) for f in facts[:6]) + "."
        return f"Summary of {subject}: the concept field found limited stored evidence, so the system can only describe the available concepts at a high level."

    def _coding(self, focus: List[str], facts: List[str]) -> str:
        subject = self._human(focus[0]) if focus else "the requested program"
        facts_text = "; ".join(self._render_fact(f) for f in facts[:4]) if facts else "no stored implementation facts"
        return f"For code related to {subject}, model the core objects explicitly, encode relationships as typed edges, and validate behavior with tests. Relevant stored facts: {facts_text}."


# ====================================================
# CFVISION ENGINE
# ====================================================

class CFVision:
    """Hybrid vision subsystem using symbolic parsing and light neural backbone."""

    def __init__(self, graph: ConceptGraph) -> None:
        self.graph = graph
        self.neural_backbone = None
        try:
            from src.vision.neural_vision import NeuralVision
            self.neural_backbone = NeuralVision()
        except ImportError:
            pass

    def analyze_image(self, path: str) -> Dict[str, Any]:
        pixels, width, height = self._read_portable_image(path)
        gray = self._to_gray(pixels)
        edges = self._edge_map(gray, width, height)
        regions = self._regions(edges, width, height)
        objects: List[SceneObject] = []
        
        # 1. Symbolic Feature Extraction
        for i, bbox in enumerate(regions[:20]):
            x1, y1, x2, y2 = bbox
            area = max(1, (x2 - x1 + 1) * (y2 - y1 + 1))
            aspect = (x2 - x1 + 1) / max(1, (y2 - y1 + 1))
            label = "SHAPE_REGION"
            if aspect > 1.8:
                label = "HORIZONTAL_OBJECT"
            elif aspect < 0.55:
                label = "VERTICAL_OBJECT"
            elif area > (width * height) * 0.25:
                label = "LARGE_OBJECT"
            obj = SceneObject(
                id=stable_id("O", f"{path}:{i}:{bbox}"),
                label=label,
                attributes={"area": area, "aspect_ratio": round(aspect, 3), "edge_based": True},
                bbox=bbox,
            )
            objects.append(obj)
            self.graph.add_concept(obj.label, type="vision_object", properties=obj.attributes, evidence={"source": "vision", "path": path})
        
        # 2. Neural Backbone Perception
        neural_concepts = []
        if self.neural_backbone:
            neural_features = self.neural_backbone.perceive(path)
            for nf in neural_features:
                concept_name = f"VISUAL_CONCEPT_{nf['feature_id']}"
                neural_concepts.append({"name": concept_name, "confidence": nf['confidence']})
                self.graph.add_concept(concept_name, type="neural_feature", properties={"confidence": nf['confidence']})
        
        scene_name = f"SCENE_{Path(path).stem}"
        self.graph.add_concept(scene_name, type="scene", properties={"width": width, "height": height})
        
        for obj in objects:
            self.graph.add_relationship(scene_name, obj.label, "CONTAINS", strength=1.0, confidence=0.6)
        for nc in neural_concepts:
            self.graph.add_relationship(scene_name, nc['name'], "REPRESENTS", strength=nc['confidence']/100.0, confidence=0.8)
            
        return {
            "path": path,
            "width": width,
            "height": height,
            "objects": [dataclasses.asdict(o) for o in objects],
            "neural_concepts": neural_concepts,
            "relationships": [{"source": scene_name, "relationship": "CONTAINS", "destination": o.label} for o in objects],
        }


    def _read_portable_image(self, path: str) -> Tuple[List[Tuple[int, int, int]], int, int]:
        with open(path, "rb") as f:
            magic = f.readline().strip()
            if magic not in {b"P2", b"P3", b"P5", b"P6"}:
                raise ValueError("CFVision standard-library reader supports PGM/PPM files: P2, P3, P5, P6.")
            def next_token() -> bytes:
                token = b""
                while not token:
                    c = f.read(1)
                    if not c:
                        return b""
                    if c == b"#":
                        f.readline()
                        continue
                    if c.isspace():
                        continue
                    token = c
                    while True:
                        c = f.read(1)
                        if not c or c.isspace():
                            break
                        token += c
                return token
            width = int(next_token())
            height = int(next_token())
            maxval = int(next_token())
            if maxval <= 0 or maxval > 255:
                raise ValueError("Only 8-bit PGM/PPM files are supported.")
            pixels: List[Tuple[int, int, int]] = []
            if magic == b"P2":
                values = [int(next_token()) for _ in range(width * height)]
                pixels = [(v, v, v) for v in values]
            elif magic == b"P3":
                values = [int(next_token()) for _ in range(width * height * 3)]
                pixels = [(values[i], values[i + 1], values[i + 2]) for i in range(0, len(values), 3)]
            elif magic == b"P5":
                data = f.read(width * height)
                pixels = [(v, v, v) for v in data]
            else:
                data = f.read(width * height * 3)
                pixels = [(data[i], data[i + 1], data[i + 2]) for i in range(0, len(data), 3)]
            return pixels, width, height

    def _to_gray(self, pixels: List[Tuple[int, int, int]]) -> List[int]:
        return [int(0.299 * r + 0.587 * g + 0.114 * b) for r, g, b in pixels]

    def _edge_map(self, gray: List[int], width: int, height: int) -> List[int]:
        edges = [0] * (width * height)
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                idx = y * width + x
                gx = gray[idx + 1] - gray[idx - 1]
                gy = gray[idx + width] - gray[idx - width]
                mag = abs(gx) + abs(gy)
                edges[idx] = 1 if mag > 40 else 0
        return edges

    def _regions(self, edges: List[int], width: int, height: int) -> List[Tuple[int, int, int, int]]:
        seen: Set[int] = set()
        boxes: List[Tuple[int, int, int, int]] = []
        for idx, value in enumerate(edges):
            if not value or idx in seen:
                continue
            stack = [idx]
            seen.add(idx)
            xs: List[int] = []
            ys: List[int] = []
            while stack:
                cur = stack.pop()
                x, y = cur % width, cur // width
                xs.append(x)
                ys.append(y)
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= nx < width and 0 <= ny < height:
                        ni = ny * width + nx
                        if edges[ni] and ni not in seen:
                            seen.add(ni)
                            stack.append(ni)
            if len(xs) >= 4:
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
        boxes.sort(key=lambda b: (b[2] - b[0] + 1) * (b[3] - b[1] + 1), reverse=True)
        return boxes


# ====================================================
# CFML FORMAT
# ====================================================

class CFML:
    """Binary, compressed, versioned, append-friendly model format."""

    HEADER = struct.Struct("!4sIIQ")  # magic, version, flags, payload_size

    @classmethod
    def save(cls, graph: ConceptGraph, path: str) -> None:
        payload = pickle.dumps(graph.to_dict(), protocol=pickle.HIGHEST_PROTOCOL)
        compressed = gzip.compress(payload, compresslevel=6)
        header = cls.HEADER.pack(CFML_MAGIC, CFML_VERSION, 1, len(compressed))
        with open(path, "wb") as f:
            f.write(header)
            f.write(compressed)
            # Append-friendly audit trailer; future versions can append chunks.
            trailer = json.dumps({"saved_at": now_iso(), "nodes": len(graph.nodes), "edges": len(graph.edges)}).encode("utf-8")
            f.write(struct.pack("!I", len(trailer)))
            f.write(trailer)

    @classmethod
    def load(cls, path: str) -> ConceptGraph:
        with open(path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                magic, version, flags, payload_size = cls.HEADER.unpack(mm[: cls.HEADER.size])
                if magic != CFML_MAGIC:
                    raise ValueError("Not a CFML file.")
                if version > CFML_VERSION:
                    raise ValueError(f"Unsupported CFML version: {version}")
                start = cls.HEADER.size
                end = start + payload_size
                compressed = bytes(mm[start:end])
        data = pickle.loads(gzip.decompress(compressed))
        return ConceptGraph.from_dict(data)


# ====================================================
# TRAINER
# ====================================================

class Trainer:
    """Dataset trainer that maps common LLM dataset formats into CFN-native learning."""

    def __init__(self, graph: ConceptGraph, language_engine: Optional[Any] = None) -> None:
        self.graph = graph
        self.learner = SymbolicLearner(graph)
        self.memory = MemoryEngine(graph)
        self.language_engine = language_engine

    def train_text(self, text: str, epochs: int = 1, source: str = "text") -> Dict[str, Any]:
        totals = collections.Counter()
        for epoch in range(epochs):
            # Self-learning: The language layer also learns from the text to improve its Markov and PCFG models
            if hasattr(self, 'language_engine') and self.language_engine.fluidity:
                self.language_engine.fluidity.train_markov(text)
            
            stats = self.learner.learn_text(text, source=f"{source}:epoch{epoch + 1}")
            totals.update(stats)
        RuleDiscoveryEngine(self.graph).discover()
        self.memory.resolve_conflicts()
        return dict(totals)


    def train_file(
        self,
        path: str,
        epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 1.0,
        workers: int = 1,
    ) -> Dict[str, Any]:
        del learning_rate, workers  # mapped to symbolic reinforcement in future scalable backends
        records = list(self._load_records(path))
        totals = collections.Counter({"records": len(records)})
        for epoch in range(epochs):
            for i in range(0, len(records), max(1, batch_size)):
                for record in records[i : i + batch_size]:
                    text = self._record_to_text(record)
                    if text.strip():
                        totals.update(self.learner.learn_text(text, source=f"dataset:{Path(path).name}:epoch{epoch + 1}"))
        RuleDiscoveryEngine(self.graph).discover()
        return dict(totals)

    def _load_records(self, path: str) -> Iterator[Any]:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    yield json.loads(line)
        elif p.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, list):
                yield from data
            else:
                yield data
        else:
            for paragraph in re.split(r"\n\s*\n", text):
                if paragraph.strip():
                    yield paragraph

    def _record_to_text(self, record: Any) -> str:
        if isinstance(record, str):
            return record
        if not isinstance(record, dict):
            return json.dumps(record, ensure_ascii=False)
        
        # Enhanced dataset compatibility
        # 1. Alpaca
        if {"instruction", "output"} & set(record):
            return f"Instruction: {record.get('instruction', '')} Input: {record.get('input', '')} Output: {record.get('output', '')}"
        
        # 2. ShareGPT / ChatML
        if "messages" in record and isinstance(record["messages"], list):
            return " ".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in record["messages"] if isinstance(m, dict))
        
        if "conversations" in record and isinstance(record["conversations"], list):
            return " ".join(f"{m.get('from', 'human')}: {m.get('value', '')}" for m in record["conversations"] if isinstance(m, dict))
            
        # 3. OpenAssistant / LLaMA-style
        if "text" in record:
            return str(record["text"])
            
        # 4. GSM8K / Math datasets
        if "question" in record and "answer" in record:
            return f"Question: {record['question']} Answer: {record['answer']}"
            
        # Fallback for generic dicts
        return " ".join(str(v) for v in record.values() if isinstance(v, (str, int, float)))



# ====================================================
# PYTHON API
# ====================================================

class CFN:
    """High-level Python SDK for Concept Field Network."""

    def __init__(self, graph: Optional[ConceptGraph] = None) -> None:
        self.graph = graph or ConceptGraph()
        self.reasoner = ReasoningEngine(self.graph)
        self.language_engine = LanguageEngine(self.graph)
        self.trainer = Trainer(self.graph, language_engine=self.language_engine)
        self.memory = MemoryEngine(self.graph)
        self.vision = CFVision(self.graph)


    def train_text(self, text: str, epochs: int = 1, source: str = "api") -> Dict[str, Any]:
        return self.trainer.train_text(text, epochs=epochs, source=source)

    def train_dataset(self, path: str, epochs: int = 1, batch_size: int = 32, learning_rate: float = 1.0, workers: int = 1) -> Dict[str, Any]:
        return self.trainer.train_file(path, epochs, batch_size, learning_rate, workers)

    def ask(self, prompt: str, cycles: int = 3, include_thinking: bool = False) -> str:
        # 1. Internal Thinking
        thinking_output = ""
        if include_thinking and self.tool_engine:
            context = ", ".join(list(self.graph.nodes.keys())[:10])
            thinking_output = self.tool_engine.think(prompt, context) + "\n"
            
        # 2. Reasoning
        result = self.reasoner.reason(prompt, cycles=cycles, expose_internal=False)
        
        # 3. Language Construction (via internal reasoning engine's answer)
        return f"{thinking_output}{result.answer}"


    def reason(self, prompt: str, cycles: int = 3) -> ReasoningResult:
        return self.reasoner.reason(prompt, cycles=cycles, expose_internal=True)

    def remember(self, content: str, kind: str = "observation") -> Dict[str, Any]:
        return self.memory.remember(content, kind=kind)

    def save(self, path: str) -> None:
        CFML.save(self.graph, path)

    @classmethod
    def load(cls, path: str) -> "CFN":
        return cls(CFML.load(path))

    def analyze_image(self, path: str) -> Dict[str, Any]:
        return self.vision.analyze_image(path)

    def inspect(self) -> Dict[str, Any]:
        return {
            "concepts": len(self.graph.nodes),
            "relationships": len(self.graph.edges),
            "rules": len(self.graph.rules),
            "memories": len(self.graph.memories),
            "contradictions": len(self.graph.detect_contradictions()),
        }


# ====================================================
# CLI
# ====================================================

def _load_or_new(path: Optional[str]) -> CFN:
    if path and Path(path).exists():
        return CFN.load(path)
    return CFN()


def cmd_demo(args: argparse.Namespace) -> int:
    cfn = CFN()
    cfn.train_text(
        "Dog is animal. Dog is pet. Dog is mammal. Cat is animal. Cat is mammal. "
        "Horse is animal. Horse is mammal. Mammal has warm blood. Animal needs energy. "
        "Fire causes heat. Heat causes expansion. A greater B. B greater C.",
        epochs=1,
        source="demo",
    )
    result = cfn.reason(args.prompt or "What is a dog?")
    print(result.answer)
    print("\nReasoning chain:")
    for step in result.reasoning_chain:
        print(f"- {step.description} confidence={step.confidence:.2f}")
        for evidence in step.evidence[:5]:
            print(f"  * {evidence}")
    if args.save:
        cfn.save(args.save)
        print(f"Saved demo model to {args.save}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfn = _load_or_new(args.model)
    if args.text:
        stats = cfn.train_text(args.text, epochs=args.epochs, source="cli-text")
    elif args.dataset:
        stats = cfn.train_dataset(args.dataset, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate, workers=args.workers)
    else:
        raise SystemExit("Provide --text or --dataset.")
    out = args.output or args.model or "model.cfml"
    cfn.save(out)
    print(json.dumps({"saved": out, "stats": stats, "inspect": cfn.inspect()}, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    cfn = _load_or_new(args.model)
    result = cfn.reason(args.prompt, cycles=args.cycles)
    print(result.answer)
    if args.reasoning:
        print("\nReasoning chain:")
        for step in result.reasoning_chain:
            print(f"- {step.description} ({step.confidence:.2f})")
            for evidence in step.evidence[:8]:
                print(f"  * {evidence}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    cfn = _load_or_new(args.model)
    data = cfn.inspect()
    if args.top:
        top = sorted(cfn.graph.nodes.values(), key=lambda n: (n.evidence_count, n.confidence), reverse=True)[: args.top]
        data["top_concepts"] = [{"name": n.name, "type": n.type, "evidence": n.evidence_count, "confidence": n.confidence} for n in top]
    print(json.dumps(data, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfn = CFN()
    start = time.perf_counter()
    for i in range(args.items):
        cfn.train_text(f"Concept{i} is Type{i % 10}. Concept{i} causes Effect{i % 7}. Type{i % 10} has property{i % 5}.", source="benchmark")
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(args.queries):
        cfn.reason("What is Concept1?", cycles=2)
    query_time = time.perf_counter() - start
    print(json.dumps({
        "items": args.items,
        "queries": args.queries,
        "concepts": len(cfn.graph.nodes),
        "relationships": len(cfn.graph.edges),
        "train_seconds": round(train_time, 4),
        "query_seconds": round(query_time, 4),
        "concepts_per_second": round(len(cfn.graph.nodes) / max(train_time, 1e-9), 2),
    }, indent=2))
    return 0


def cmd_vision(args: argparse.Namespace) -> int:
    cfn = _load_or_new(args.model)
    result = cfn.analyze_image(args.image)
    if args.output_model:
        cfn.save(args.output_model)
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Concept Field Network (CFN) single-file reference implementation")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("demo", help="Run a small demonstration model")
    p.add_argument("--prompt", default="What is a dog?")
    p.add_argument("--save")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("train", help="Train a CFN model from text or dataset")
    p.add_argument("--model", help="Existing model to continue training")
    p.add_argument("--output", help="Output .cfml path")
    p.add_argument("--text", help="Training text")
    p.add_argument("--dataset", help="Text, JSON, or JSONL dataset path")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("ask", help="Ask a trained CFN model")
    p.add_argument("prompt")
    p.add_argument("--model", help="Model path")
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--reasoning", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("inspect", help="Inspect a model")
    p.add_argument("--model", help="Model path")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("benchmark", help="Run a synthetic benchmark")
    p.add_argument("--items", type=int, default=1000)
    p.add_argument("--queries", type=int, default=100)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("vision", help="Analyze a portable PGM/PPM image without neural networks")
    p.add_argument("image")
    p.add_argument("--model")
    p.add_argument("--output-model")
    p.set_defaults(func=cmd_vision)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        args = parser.parse_args(["demo"])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
