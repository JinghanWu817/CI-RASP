# Synthetic concept inclusion data

This repository regenerates the synthetic banks locally. It needs no past run, weights or archive. The ten-seed release retains the RQ2 bank sizes. The RQ3 counts remain provisional. Both are listed in [study.json](../configs/study.json). Dry runs use small synthetic fixtures only. Use the repository's guarded entry point for actual data creation. The pure functions in [data](../src/ci_rasp/data/) do no I/O and assume that their caller handles permissions.

## Task and serialization

An ordered tree encodes one inclusion axiom per edge, from each child to its parent. A query asks whether the source concept is included in the target concept. Endpoints are distinct, so a positive answer requires the target to be a strict ancestor of the source. The root has depth 1. All trees have 40 nodes and exact maximum depth 4, 5, 6, 7 or 8. Each bank contains equally many views at each height.

A JSONL row is a view. The same row can be rendered in all eight formats. Only the two KB columns enter the renderer.

| Column | Meaning |
| --- | --- |
| `levels` | 40 depths in preorder. The parent is the nearest earlier node one level shallower. |
| `names` | 40 distinct concept IDs from `v00` through `v127`, in the same order. |
| `s`, `t` | Zero-based source and target indices, one index per question. |
| `y` | Binary ground truth from the parent chain. |
| `group` | Counterfactual group ID. Keep rows in a group together. |
| `kind` | Construction family, for audit and stratification only. |

For example, a preorder prefix with depths `1 2 3 2` and names `v17 v03 v42 v28` gives a positive answer for `(v42,v03)` and a negative answer for `(v42,v28)`. The KB is identical in both cases. Each forward pass and each LLM prompt receives **one question**, with no access to its slot, group, label, other questions or construction family.

## Bank sizes

| Bank | Views | Unique unordered shapes | Questions per view | Role |
| --- | ---: | ---: | ---: | --- |
| `train` | 8,000 | 7,000 | 8 | Intact matched blocks for learning |
| `alternate` | 8,000 | Same 7,000 | 8 | Second pass, aligned row by row with train |
| `dev` | 2,000 | 1,500 | 8 | Held-out matched blocks for development and binding checks |
| `dev4` | 320 | 320 | 4 | Learning curves |
| `fresh` | 320 | 320 | 4 | Additional development diagnostics |
| `test` | 640 | 640 | 4 | Separate RQ2 evaluation |
| `llm` | 250 | 250 | 4 | RQ3 tree panel |
| `llm_pairs` | 100 | 100 | 8 stored | RQ3 selects four questions per two-tree block, 50 blocks |

These counts precede rendering. For example, `train` gives 64,000 distinct view/question slots or 512,000 presentations when every slot is rendered in all eight formats. The paired RQ3 panel evaluates 200 questions per format. Repeated formats and questions on a tree are dependent observations.

## How the blocks are made

- **Cross** draws candidate plane trees by exact integer unranking. A dynamic program counts allowable preorder suffixes at fixed node count and height. Two distinct shapes are greedily paired on the focal source and target positions, depths, source leaf status, prefix internal-node counts and total internal-node count. Identical literal questions invert truth across the pair. A table of two sources and four targets gives two depth-matched checkerboards. The training bank has 3,000 Cross pairs and development has 500.
- **Boundary** constructs two trees by exchanging subtrees under sibling targets and compensating elsewhere to hold the focal opening cues constant. It includes both trees and their recursive sibling-order mirrors. The four-source, two-target table inverts across twins and preserves truth across mirrors. Training has 500 quartets and development has 250. Only these within-group mirrors reuse an unordered shape.
- **Alternating pass** stratifies groups by height and family. Half the groups receive reversible root and non-root pairs plus four original questions. The other half attempt a harder comparison between a farther true ancestor and a closer off-path distractor, using a balanced three-source or four-source construction. A row with no legal supplement retains its intact questions. The manifest records the realized counts. Odd joint epochs use the whole original bank and even epochs use its aligned alternate. Every view has two sources before the target, four inside its scope and two after it, counting question occurrences.
- **Four-question panels** draw a new tree and a uniform assignment of distinct names, reject proposals without a legal tuple and choose uniformly from legal tuples on each accepted tree. One source is matched against two non-leaf targets at depth `d` and two at `d+1`. At each depth a preceding off-path target and a true ancestor give answers `0,1`. These panels target distractor resolution. All targets precede the source, so success alone cannot establish correct left-boundary reasoning.
- **Paired LLM panel** uses the Cross construction with held-out name pairs. Each block presents one anchor and three label flips, changing the source, the depth-matched target or the tree. The ten pairs at each height use five positive and five negative anchors in shuffled order. This gives equal counts of both answers within each height, even though each individual block has a 1∶3 or 3∶1 split.

Within each intact matched view, every individual source and every individual target sees equally many positives and negatives. A rule ignoring either endpoint is limited to 50% on that view. The directional supplement intentionally changes that balance because a root target always yields a positive. Exact unranking is uniform only before matching and rejection. The resulting panels are controlled diagnostics, with no claim of representativeness for arbitrary DAGs or of immunity to every shortcut.

## Leakage and replay checks

1. `shape_key` sorts child encodings recursively and packs a balanced 80-bit tree encoding as 20 hexadecimal digits. Names and sibling permutations cannot hide a repeated shape. The caller passes the accumulated exclusion set to each new bank and carries forward the shape registry across stages.
2. A fixed SHA-256 ordering of the 128 IDs gives each ID an integer index. A second fixed ordering selects 64 of the 127 nonzero XOR differences. Training and development queries use these 8,192 ordered pairs. The 8,064 complementary ordered pairs are reserved for evaluation. Reverse pairs have the same membership. IDs themselves can appear in either KB. RQ2 and RQ3 evaluation share the held-out partition and use separate tree shapes. The optional `rename` helper applies one nonzero XOR offset to all indices, preserving the partition and matching across a group.
3. Validation independently walks the ancestor path, checks distinct queries, split membership, balance, paired inversion, mirror consistency, height counts and shape collisions. The second pass preserves the KB by construction. Bank manifests contain file checksums and class counts. Reproduce with the same code revision, Python and NumPy versions, integer seeds from study.json, split order and prior shape registry.
4. For a local CPU-only data check, run `python -m unittest discover -s tests -p 'test_data*.py'` after installation. The tests use only miniature training and development fixtures.

### Capacity before generation

A size-only check is available in [test_data_capacity.py](../tests/test_data_capacity.py). For the four-question task at height `D`, reserve a root, a two-node branch and a second branch containing a path to depth `D` plus an earlier two-node off-path branch starting at depth 3. This uses `D + 4` nodes. Any unordered forest of the remaining nodes, of height at most `D − 1`, can be attached after these branches. Subtracting the two reserved root subtrees from the resulting multiset recovers the forest. This gives at least 29,692,431 eligible shapes at height 4 and 2,035,083,599 at height 5, before assigning names.

For any two distinct source IDs, exhaustive counting of the 127 possible XOR differences gives at least 20 common target IDs in each partition. Cross needs four. These bounds check the design's capacity. Greedy matching and rejection still have finite retry budgets. If a quota cannot be filled, the generator raises an error and does not commit partial shapes to the exclusion set.
